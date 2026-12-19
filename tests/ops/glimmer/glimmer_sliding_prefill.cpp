// Glimmer local layers: ragged causal sliding-window prefill with commit, D128, (32,2), W=2048.
//
// 1. FP64 oracle over the represented inputs (BF16 Q/K, FP16 cached V, FP16_RNE(BF16) new V) for
//    ragged batches of segments with empty, partial, full and wrapped committed windows and new
//    chunks shorter and longer than the window. Unpopulated cache slots hold NaN, so a read of a
//    key outside the committed interval poisons the output.
// 2. Commit: the last min(len,2048) new columns land bit-exactly (V as FP16_RNE) at p mod 2048;
//    every other slot is unchanged.
// 3. Chunk invariance: one sequence prefilled in one call, in several chunks, and packed at
//    different offsets with other segments produces bit-identical outputs and caches.
#include "ninfer/ops/glimmer_sliding_prefill.h"
#include "ops/float_codec.h"
#include "ops/op_tester.h"
#include "ops/state_fixture.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr int kD = 128, kHq = 32, kHkv = 2, kW = 2048, kPadded = kW + 8;
constexpr float kScale         = 0.34209f; // 3.87/sqrt(128), the Glimmer folded scale
constexpr std::uint16_t kNaN16 = 0x7e00u;  // FP16 NaN
constexpr std::uint16_t kNaNbf = 0x7fc0u;  // BF16 NaN

std::uint16_t bf16_to_f16(std::uint16_t b) { return float_codec::f32_to_f16_bits(bf16_to_f32(b)); }

// Host model of one sequence: its token stream (K, V, Q per position) and record state.
struct Sequence {
    std::vector<std::uint16_t> k, v, q; // [pos][head][d] BF16
    Sequence(int total, std::uint32_t seed) {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> kd(-0.5f, 0.5f), vd(-1.f, 1.f), qd(-0.5f, 0.5f);
        k.resize(std::size_t(total) * kHkv * kD);
        v.resize(k.size());
        q.resize(std::size_t(total) * kHq * kD);
        for (auto& x : k) x = f32_to_bf16(kd(rng));
        for (auto& x : v) x = f32_to_bf16(vd(rng));
        for (auto& x : q) x = f32_to_bf16(qd(rng));
    }
};

std::size_t slot_index(int head, int position, int d) {
    return d + std::size_t(kD) * ((position & (kW - 1)) + std::size_t(kPadded) * head);
}

constexpr std::size_t kRecordElements = std::size_t(kD) * kPadded * kHkv;

// A record holding the committed interval [max(0,L-W),L) of a sequence; NaN elsewhere.
void fill_record(const Sequence& s, int length, std::uint16_t* k, std::uint16_t* v) {
    std::fill(k, k + kRecordElements, kNaNbf);
    std::fill(v, v + kRecordElements, kNaN16);
    for (int p = std::max(0, length - kW); p < length; ++p)
        for (int h = 0; h < kHkv; ++h)
            for (int d = 0; d < kD; ++d) {
                const auto src         = (std::size_t(p) * kHkv + h) * kD + d;
                k[slot_index(h, p, d)] = s.k[src];
                v[slot_index(h, p, d)] = bf16_to_f16(s.v[src]);
            }
}

struct Segment {
    const Sequence* seq;
    int origin, length; // new positions [origin, origin+length)
};

struct Run {
    std::vector<std::uint16_t> out;          // [N][Hq][D]
    std::vector<std::uint16_t> cache_k, cache_v; // [S] records
};

Run run(const std::vector<Segment>& segments, const std::vector<std::uint16_t>* initial_k = nullptr,
        const std::vector<std::uint16_t>* initial_v = nullptr) {
    const auto dev  = cuda_environment().context.device();
    const auto exec = cuda_environment().default_execution;
    const int S     = static_cast<int>(segments.size());
    std::vector<std::int32_t> cu{0};
    for (const auto& s : segments) cu.push_back(cu.back() + s.length);
    const int N = cu.back();
    std::vector<std::uint16_t> q(std::size_t(N) * kHq * kD), k(std::size_t(N) * kHkv * kD), v(k.size());
    std::vector<std::int32_t> positions(N);
    std::vector<std::uint16_t> ck(kRecordElements * S), cv(ck.size());
    for (int s = 0; s < S; ++s) {
        const auto& seg = segments[s];
        for (int i = 0; i < seg.length; ++i) {
            const int p = seg.origin + i, t = cu[s] + i;
            positions[t] = p;
            std::memcpy(&q[std::size_t(t) * kHq * kD], &seg.seq->q[std::size_t(p) * kHq * kD], kHq * kD * 2);
            std::memcpy(&k[std::size_t(t) * kHkv * kD], &seg.seq->k[std::size_t(p) * kHkv * kD], kHkv * kD * 2);
            std::memcpy(&v[std::size_t(t) * kHkv * kD], &seg.seq->v[std::size_t(p) * kHkv * kD], kHkv * kD * 2);
        }
        if (initial_k) {
            std::memcpy(&ck[kRecordElements * s], &(*initial_k)[kRecordElements * s], kRecordElements * 2);
            std::memcpy(&cv[kRecordElements * s], &(*initial_v)[kRecordElements * s], kRecordElements * 2);
        } else {
            fill_record(*seg.seq, seg.origin, &ck[kRecordElements * s], &cv[kRecordElements * s]);
        }
    }
    DeviceBuffer dq(dev, q.size() * 2), dk(dev, k.size() * 2), dv(dev, v.size() * 2),
        dout(dev, q.size() * 2), dpos(dev, std::size_t(N) * 4), dcu(dev, cu.size() * 4),
        dck(dev, ck.size() * 2), dcv(dev, cv.size() * 2), doff(dev, std::size_t(S) * 8),
        dws(dev, ops::ragged_sliding_window_prefill_workspace_bytes(N));
    dq.copy_from_host(q.data(), q.size() * 2);
    dk.copy_from_host(k.data(), k.size() * 2);
    dv.copy_from_host(v.data(), v.size() * 2);
    dpos.copy_from_host(positions.data(), positions.size() * 4);
    dcu.copy_from_host(cu.data(), cu.size() * 4);
    dck.copy_from_host(ck.data(), ck.size() * 2);
    dcv.copy_from_host(cv.data(), cv.size() * 2);
    std::vector<std::int64_t> offsets(S);
    for (int s = 0; s < S; ++s) offsets[s] = std::int64_t(s) * kRecordElements * 2;
    doff.copy_from_host(offsets.data(), offsets.size() * 8);
    std::vector<std::uint16_t> sentinel(q.size(), 0x7fc1u);
    dout.copy_from_host(sentinel.data(), sentinel.size() * 2);

    Tensor tq(dq.span(), DType::BF16, {kD, kHq, N}), tk(dk.span(), DType::BF16, {kD, kHkv, N}),
        tv(dv.span(), DType::BF16, {kD, kHkv, N}), to(dout.span(), DType::BF16, {kD, kHq, N}),
        tpos(dpos.span(), DType::I32, {N}), tcu(dcu.span(), DType::I32, {S + 1}),
        toff(doff.span(), DType::I64, {S});
    Tensor dense_k(dck.span(), DType::BF16, {kD, kPadded, kHkv, S});
    Tensor dense_v(dcv.span(), DType::FP16, {kD, kPadded, kHkv, S});
    CyclicKVCacheLayerView cache{.k               = dense_record_field(dense_k, 3, toff),
                                 .v               = dense_record_field(dense_v, 3, toff),
                                 .capacity        = kW,
                                 .padded_capacity = kPadded,
                                 .num_kv_heads    = kHkv,
                                 .head_dim        = kD};
    MemoryArena arena(dws.span());
    ops::ragged_sliding_window_prefill_hkv2(tq, tk, tv, tpos, tcu, cu, kScale, cache, arena, to, exec);
    cuda_synchronize();
    Run r;
    r.out.resize(q.size());
    dout.copy_to_host(r.out.data(), r.out.size() * 2);
    r.cache_k.resize(ck.size());
    r.cache_v.resize(cv.size());
    dck.copy_to_host(r.cache_k.data(), r.cache_k.size() * 2);
    dcv.copy_to_host(r.cache_v.data(), r.cache_v.size() * 2);
    return r;
}

// FP64 reference for one query (sequence s, position p, head h).
void reference(const Sequence& s, int p, int h, double* out) {
    const int kvh = h / (kHq / kHkv);
    const int lo  = std::max(0, p - (kW - 1));
    std::vector<double> score(p - lo + 1);
    double maxv = -INFINITY;
    for (int j = lo; j <= p; ++j) {
        double dot = 0;
        for (int d = 0; d < kD; ++d)
            dot += double(bf16_to_f32(s.q[(std::size_t(p) * kHq + h) * kD + d])) *
                   double(bf16_to_f32(s.k[(std::size_t(j) * kHkv + kvh) * kD + d]));
        score[j - lo] = dot * double(kScale);
        maxv          = std::max(maxv, score[j - lo]);
    }
    double sum = 0;
    for (auto& x : score) sum += (x = std::exp(x - maxv));
    for (int d = 0; d < kD; ++d) out[d] = 0;
    for (int j = lo; j <= p; ++j) {
        const double w = score[j - lo] / sum;
        for (int d = 0; d < kD; ++d)
            out[d] += w * double(float_codec::f16_bits_to_f32(
                              bf16_to_f16(s.v[(std::size_t(j) * kHkv + kvh) * kD + d])));
    }
}

int check_oracle(const std::string& label, const std::vector<Segment>& segments, const Run& r) {
    int failures = 0, cu = 0;
    double worst = 0;
    std::mt19937 rng(7);
    for (const auto& seg : segments) {
        // Every query of short segments; a spread sample of long ones (edges always included).
        std::vector<int> picks;
        for (int i = 0; i < seg.length; ++i)
            if (seg.length <= 64 || i < 20 || i >= seg.length - 20 || rng() % 64 == 0) picks.push_back(i);
        for (int i : picks) {
            const int p = seg.origin + i, t = cu + i;
            for (int h = 0; h < kHq; h += (seg.length <= 64 ? 1 : 5)) {
                double ref[kD];
                reference(*seg.seq, p, h, ref);
                for (int d = 0; d < kD; ++d) {
                    const float got = bf16_to_f32(r.out[(std::size_t(t) * kHq + h) * kD + d]);
                    const double err = std::abs(double(got) - ref[d]);
                    const double tol = 6e-3 * std::abs(ref[d]) + 2.5e-3;
                    worst            = std::max(worst, err / tol);
                    if (!(err <= tol)) {
                        if (failures < 5)
                            std::cerr << label << ": p=" << p << " h=" << h << " d=" << d << " got "
                                      << got << " ref " << ref[d] << '\n';
                        ++failures;
                    }
                }
            }
        }
        cu += seg.length;
    }
    std::cout << (failures ? "FAIL " : "PASS ") << label << " oracle (worst err/tol " << worst << ")\n";
    return failures;
}

int check_commit(const std::string& label, const std::vector<Segment>& segments, const Run& r) {
    int failures = 0;
    for (std::size_t s = 0; s < segments.size(); ++s) {
        const auto& seg = segments[s];
        std::vector<std::uint16_t> k(kRecordElements), v(kRecordElements);
        fill_record(*seg.seq, seg.origin + seg.length, k.data(), v.data());
        // Slots that were never populated keep the NaN sentinel in both.
        if (std::memcmp(k.data(), &r.cache_k[kRecordElements * s], kRecordElements * 2) ||
            std::memcmp(v.data(), &r.cache_v[kRecordElements * s], kRecordElements * 2)) {
            std::cerr << label << ": record " << s << " differs from the expected committed window\n";
            ++failures;
        }
    }
    std::cout << (failures ? "FAIL " : "PASS ") << label << " commit\n";
    return failures;
}

} // namespace

int main() {
    int failures = 0;
    // Oracle + commit over a ragged batch.
    std::vector<Sequence> seqs;
    const std::vector<std::pair<int, int>> shapes = {{0, 1},     {0, 37},    {0, 2048}, {0, 3000},
                                                     {100, 16},  {2047, 5},  {2048, 1000},
                                                     {5000, 2100}, {1, 4097}, {700, 1}, {3333, 64}};
    seqs.reserve(shapes.size());
    for (std::size_t i = 0; i < shapes.size(); ++i)
        seqs.emplace_back(shapes[i].first + shapes[i].second, 900 + std::uint32_t(i));
    std::vector<Segment> batch;
    for (std::size_t i = 0; i < shapes.size(); ++i) batch.push_back({&seqs[i], shapes[i].first, shapes[i].second});
    const auto r = run(batch);
    failures += check_oracle("ragged11", batch, r);
    failures += check_commit("ragged11", batch, r);
    for (std::size_t i = 0; i < shapes.size(); ++i) {
        const auto single = run({batch[i]});
        const std::string label = "single L=" + std::to_string(shapes[i].first) + " n=" + std::to_string(shapes[i].second);
        int cu = 0;
        for (std::size_t j = 0; j < i; ++j) cu += shapes[j].second;
        const bool same = std::memcmp(single.out.data(), &r.out[std::size_t(cu) * kHq * kD],
                                      std::size_t(shapes[i].second) * kHq * kD * 2) == 0;
        std::cout << (same ? "PASS " : "FAIL ") << label << " packed == alone (bit-exact)\n";
        failures += !same;
    }

    // Chunk invariance: positions [300, 6300) of one sequence in different chunkings.
    Sequence big(6300, 4242);
    Sequence other(9000, 77);
    const auto whole = run({{&big, 300, 6000}});
    failures += check_oracle("whole6000", {{&big, 300, 6000}}, whole);
    const std::vector<std::vector<int>> chunkings = {{1000, 5000}, {1, 16, 2047, 2048, 1888}, {4096, 1904},
                                                     {1024, 1024, 1024, 1024, 1024, 880}};
    for (const auto& chunks : chunkings) {
        std::vector<std::uint16_t> out(whole.out.size());
        std::vector<std::uint16_t> ck, cv;
        int at = 300, written = 0, round = 0;
        for (int n : chunks) {
            // Pack the chunk behind a varying unrelated segment so its offset in the batch changes.
            std::vector<Segment> segs;
            const int lead = (round * 37) % 300 + 1;
            segs.push_back({&other, 3000 + round * 400, lead});
            segs.push_back({&big, at, n});
            std::vector<std::uint16_t> ik(2 * kRecordElements), iv(2 * kRecordElements);
            fill_record(other, 3000 + round * 400, ik.data(), iv.data());
            if (round == 0)
                fill_record(big, at, &ik[kRecordElements], &iv[kRecordElements]);
            else {
                std::memcpy(&ik[kRecordElements], ck.data(), kRecordElements * 2);
                std::memcpy(&iv[kRecordElements], cv.data(), kRecordElements * 2);
            }
            const auto part = run(segs, &ik, &iv);
            std::memcpy(&out[std::size_t(written) * kHq * kD], &part.out[std::size_t(lead) * kHq * kD],
                        std::size_t(n) * kHq * kD * 2);
            ck.assign(part.cache_k.begin() + kRecordElements, part.cache_k.end());
            cv.assign(part.cache_v.begin() + kRecordElements, part.cache_v.end());
            at += n;
            written += n;
            ++round;
        }
        std::string label = "chunks";
        for (int n : chunks) label += "_" + std::to_string(n);
        const bool same_out   = out == whole.out;
        const bool same_cache = ck == whole.cache_k && cv == whole.cache_v;
        std::cout << (same_out && same_cache ? "PASS " : "FAIL ") << label
                  << " == one call (outputs " << (same_out ? "bit-exact" : "DIFFER") << ", cache "
                  << (same_cache ? "bit-exact" : "DIFFERS") << ")\n";
        failures += !(same_out && same_cache);
    }
    std::cout << (failures ? "FAILED: " : "ALL PASSED: ") << failures << " failures\n";
    return failures ? 1 : 0;
}
