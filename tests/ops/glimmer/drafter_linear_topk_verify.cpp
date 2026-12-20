// DFlash-2 proposal head (Glimmer 1.5) at the token-tile-sized drafting extents (65..128 columns):
// linear_topk over the shared NVFP4 output head
// [202112, 6656] = 202048 vocabulary rows padded to a multiple of 128; valid_rows = 202048.
//
//  planted : 20 planted rows (distinct, strictly ordered scores) at tile/window/row-group boundaries
//            plus 64 poisoned padding rows (score 12x larger than any planted row, so a mask failure
//            is fatal). Expected top-16 is known exactly; scores are checked with an FP64 dot.
//  random  : hash-random NVFP4 codes/scales over all rows (no planted rows), poisoned padding rows,
//            and a full FP64 oracle over all 202048 valid rows (ties and near-ties accepted inside
//            a margin; see check_column).
#include "ops/suite.h"
#include "core/weight.h"
#include "cuda_fixture.h"
#include "core/buffer.h"
#include "ninfer/ops/linear_topk.h"
#include "core/device.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {
constexpr std::int32_t kRows = 202112, kValid = 202048, kK = 6656, kTopK = 16;
constexpr float kWeightScale = 4.0F; // power of two: stored values are represented exactly
constexpr ReductionCriterion kA16ScoreCriterion{1.0 / 256.0, 1.0 / 256.0, 2.0 / 256.0};

std::uint64_t mix64(std::uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

std::size_t scale_offset(const quantized_weight::PackedWeight& p, int row, int group) {
    const int row_tile = row / 128, row_inner = row % 128, tile = group / 4, lane = group % 4;
    return p.scale_plane_offset + std::size_t(row_tile * (kK / 64) + tile) * 512U +
           std::size_t(row_inner % 32) * 16U + std::size_t(row_inner / 32) * 4U + std::size_t(lane);
}

constexpr std::array<int, 20> kPlanted{3,      127,    128,    4095,   8191,   32767,  32768,
                                       32769,  65535,  65536,  98304,  100000, 131071, 163840,
                                       196607, 196608, 201983, 202046, 202047, 12345};
constexpr std::uint8_t kPlantedScaleBase = 0x38; // row i uses E4M3 0x38 - i: 1.0, 0.9375, ...
constexpr std::uint8_t kPoisonScale      = 0x44; // 3.0

struct Head {
    quantized_weight::PackedWeight packed;
    std::unique_ptr<DeviceBuffer> storage;
    Weight weight;
};

Head make_head(std::uint32_t seed, bool planted) {
    Head h;
    h.packed = quantized_weight::make_patterned_weight(
        QType::NVFP4, kRows, kK, seed, {.weight_scale = kWeightScale, .input_scale = 1.0F});
    auto& p = h.packed;
    parallel_rows(kRows, std::uint64_t(kRows) * kK, [&](int first, int last) {
        for (int row = first; row < last; ++row) {
            auto* codes = p.payload.data() + std::size_t(row) * (kK / 2);
            const bool poisoned = row >= kValid;
            for (int i = 0; i < kK / 2; i += 8) {
                const auto r = mix64((std::uint64_t(row) << 20) ^ std::uint64_t(i) ^ (std::uint64_t(seed) << 40));
                for (int b = 0; b < 8; ++b) codes[i + b] = std::uint8_t(r >> (8 * b));
            }
            int planted_index = -1;
            if (planted)
                for (int i = 0; i < int(kPlanted.size()); ++i)
                    if (kPlanted[i] == row) planted_index = i;
            if (poisoned) std::fill(codes, codes + kK / 2, std::uint8_t(0x77)); // +6.0
            if (planted_index >= 0) std::fill(codes, codes + kK / 2, std::uint8_t(0x22)); // +1.0
            for (int g = 0; g < kK / 16; ++g) {
                std::uint8_t scale = std::uint8_t(0x30 + (mix64(std::uint64_t(row) * 977 + g + seed) % 9)); // 0.5..1.0+
                if (poisoned) scale = kPoisonScale;
                if (planted_index >= 0) scale = std::uint8_t(kPlantedScaleBase - planted_index);
                p.payload[scale_offset(p, row, g)] = scale;
            }
        }
    });
    h.storage = std::make_unique<DeviceBuffer>(cuda_environment().context.device(), p.payload.size());
    h.storage->copy_from_host(p.payload.data(), p.payload.size());
    h.weight = p.device_weight(h.storage->span());
    return h;
}

// Decode a row of the represented weight into FP32 using the fixture layout (exact: scale 4 = 2^2).
void decode_row(const quantized_weight::PackedWeight& p, int row, float* out) {
    for (int g = 0; g < kK / 16; ++g) {
        const double scale = quantized_weight::detail::decode_e4m3fn(p.payload[scale_offset(p, row, g)]);
        for (int j = 0; j < 16; j += 2) {
            const std::uint8_t byte = p.payload[std::size_t(row) * (kK / 2) + (g * 16 + j) / 2];
            out[g * 16 + j]     = float(quantized_weight::detail::decode_e2m1(byte & 0xf) * scale / kWeightScale);
            out[g * 16 + j + 1] = float(quantized_weight::detail::decode_e2m1(byte >> 4) * scale / kWeightScale);
        }
    }
}

std::vector<float> make_hidden(int columns, std::uint32_t seed) {
    std::vector<float> x(std::size_t(kK) * columns);
    for (std::size_t i = 0; i < x.size(); ++i)
        x[i] = 0.25F + float(mix64(i * 7 + seed) % 1000) / 1000.0F; // positive, [0.25,1.25)
    round_to_bf16(x);
    return x;
}

template <class T>
std::vector<T> read_back(const GuardedDeviceBuffer& buffer, std::size_t count) {
    std::vector<T> out(count);
    buffer.copy_to_host(out.data(), count * sizeof(T));
    return out;
}

struct Entry { double score; int id; };
bool better(const Entry& a, const Entry& b) { return a.score > b.score || (a.score == b.score && a.id < b.id); }

int run(const char* name, Head& head, int columns, bool planted, std::uint32_t seed) {
    const std::vector<float> x = make_hidden(columns, seed);
    std::vector<std::uint16_t> bits(x.size());
    std::transform(x.begin(), x.end(), bits.begin(), f32_to_bf16);
    DeviceBuffer device_x = to_device(bits);
    GuardedDeviceBuffer ids(std::size_t(kTopK) * columns * 4), scores(std::size_t(kTopK) * columns * 4);
    ids.fill(0xff);
    scores.fill(0xff);
    const auto capacity = ops::linear_topk_workspace_capacity_bytes(QType::NVFP4, kRows, kK, columns, columns);
    GuardedDeviceBuffer scratch(capacity);
    MemoryArena arena(scratch.span());
    Tensor hidden(device_x.span(), DType::BF16, {kK, columns});
    Tensor out_ids(ids.span(), DType::I32, {kTopK, columns});
    Tensor out_scores(scores.span(), DType::FP32, {kTopK, columns});
    ops::linear_topk(hidden, head.weight, kValid, out_ids, out_scores, arena,
                     cuda_environment().default_execution);
    cuda_synchronize();
    int failures = ids.verify_guards(std::string(name) + " ids guards") +
                   scores.verify_guards(std::string(name) + " score guards") +
                   scratch.verify_guards(std::string(name) + " workspace guards");
    if (arena.peak_used() > capacity) {
        std::cerr << name << ": workspace peak exceeds capacity query\n";
        ++failures;
    }
    const auto got_ids    = read_back<std::int32_t>(ids, std::size_t(kTopK) * columns);
    const auto got_scores = read_back<float>(scores, std::size_t(kTopK) * columns);

    // Reference candidates per column: (FP64 score, id) for either the 20 planted rows or all valid rows.
    std::vector<std::vector<Entry>> ref(columns);
    std::vector<int> candidate_rows;
    if (planted) candidate_rows.assign(kPlanted.begin(), kPlanted.end());
    else { candidate_rows.resize(kValid); std::iota(candidate_rows.begin(), candidate_rows.end(), 0); }
    const int n = int(candidate_rows.size());
    std::vector<std::vector<std::vector<Entry>>> partial; // [chunk][column] top-64
    const int chunks = planted ? 1 : 64;
    partial.assign(chunks, std::vector<std::vector<Entry>>(columns));
    parallel_rows(chunks, std::uint64_t(n) * kK * columns, [&](int c0, int c1) {
        std::vector<float> w(kK);
        for (int chunk = c0; chunk < c1; ++chunk) {
            const int r0 = std::int64_t(n) * chunk / chunks, r1 = std::int64_t(n) * (chunk + 1) / chunks;
            for (int i = r0; i < r1; ++i) {
                decode_row(head.packed, candidate_rows[i], w.data());
                for (int col = 0; col < columns; ++col) {
                    const float* xc = x.data() + std::size_t(col) * kK;
                    double a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                    for (int k = 0; k < kK; k += 4) {
                        a0 += double(w[k]) * xc[k];
                        a1 += double(w[k + 1]) * xc[k + 1];
                        a2 += double(w[k + 2]) * xc[k + 2];
                        a3 += double(w[k + 3]) * xc[k + 3];
                    }
                    auto& list = partial[chunk][col];
                    list.push_back({a0 + a1 + a2 + a3, candidate_rows[i]});
                    if (list.size() >= 256) {
                        std::partial_sort(list.begin(), list.begin() + 64, list.end(), better);
                        list.resize(64);
                    }
                }
            }
        }
    });
    for (int col = 0; col < columns; ++col) {
        auto& merged = ref[col];
        for (int chunk = 0; chunk < chunks; ++chunk)
            merged.insert(merged.end(), partial[chunk][col].begin(), partial[chunk][col].end());
        std::sort(merged.begin(), merged.end(), better);
        merged.resize(std::min<std::size_t>(merged.size(), 64));
    }

    std::vector<double> dev_scores, ref_scores;
    for (int col = 0; col < columns; ++col) {
        const auto& list = ref[col];
        const double max_abs = std::fabs(list[0].score);
        const double margin = 1e-3 * max_abs;
        std::vector<int> seen;
        for (int rank = 0; rank < kTopK; ++rank) {
            const int id = got_ids[std::size_t(col) * kTopK + rank];
            const double s = got_scores[std::size_t(col) * kTopK + rank];
            if (id < 0 || id >= kValid) {
                std::cerr << name << " col " << col << " rank " << rank << ": id " << id
                          << " outside [0," << kValid << ") (padding row leaked or unwritten)\n";
                ++failures;
                continue;
            }
            if (std::find(seen.begin(), seen.end(), id) != seen.end()) {
                std::cerr << name << " col " << col << ": duplicate id " << id << n;
                ++failures;
            }
            seen.push_back(id);
            if (rank > 0) {
                const double prev = got_scores[std::size_t(col) * kTopK + rank - 1];
                const int prev_id = got_ids[std::size_t(col) * kTopK + rank - 1];
                if (s > prev || (s == prev && id < prev_id)) {
                    std::cerr << name << " col " << col << ": candidates not in (score desc, id asc) order at rank "
                              << rank << n;
                    ++failures;
                }
            }
            auto it = std::find_if(list.begin(), list.end(), [&](const Entry& e) { return e.id == id; });
            double ref_score;
            if (it != list.end()) ref_score = it->score;
            else if (!planted) { // not in the oracle top-64: recompute directly (must still be within margin of the 16th)
                std::vector<float> w(kK);
                decode_row(head.packed, id, w.data());
                ref_score = 0;
                for (int k = 0; k < kK; ++k) ref_score += double(w[k]) * x[std::size_t(col) * kK + k];
            } else {
                std::cerr << name << " col " << col << ": id " << id << " is not a planted row\n";
                ++failures;
                continue;
            }
            dev_scores.push_back(s);
            ref_scores.push_back(ref_score);
            if (ref_score < list[kTopK - 1].score - margin) {
                std::cerr << name << " col " << col << ": id " << id << " score " << ref_score
                          << " is below the oracle 16th " << list[kTopK - 1].score << " by more than the margin\n";
                ++failures;
            }
        }
        for (int i = 0; i < kTopK; ++i) { // completeness: clear winners must be present
            if (list[i].score > list[kTopK - 1].score + margin &&
                std::find(seen.begin(), seen.end(), list[i].id) == seen.end()) {
                std::cerr << name << " col " << col << ": clear winner id " << list[i].id << " (oracle rank " << i
                          << ") missing\n";
                ++failures;
            }
            if (planted && (got_ids[std::size_t(col) * kTopK + i] != list[i].id)) {
                std::cerr << name << " col " << col << ": planted order mismatch at rank " << i << ": got "
                          << got_ids[std::size_t(col) * kTopK + i] << " want " << list[i].id << n;
                ++failures;
            }
        }
    }
    failures += verify_reduction(std::string(name) + " scores", dev_scores, ref_scores, kA16ScoreCriterion);
    failures += verify_exact((std::string(name) + " preserves hidden").c_str(), from_device<std::uint16_t>(device_x, bits.size()), bits);
    return failures;
}
} // namespace

int main(int argc, char** argv) {
    OpSuite suite;
    static Head* planted_head = nullptr;
    static Head* random_head  = nullptr;
    for (int t : {65, 72, 80, 81, 96, 97, 104, 112, 113})
        suite.add("glimmer/linear_topk/nvfp4/N202112/K6656/planted/T" + std::to_string(t), [=] {
            if (!planted_head) planted_head = new Head(make_head(9901U, true));
            return run("topk planted", *planted_head, t, true, 9910U + t);
        }, {{"format", "nvfp4"}});
    for (int t : {80, 96, 112})
        suite.add("glimmer/linear_topk/nvfp4/N202112/K6656/random/T" + std::to_string(t), [=] {
            if (!random_head) random_head = new Head(make_head(9903U, false));
            return run("topk random", *random_head, t, false, 9930U + t);
        }, {{"format", "nvfp4"}});
    return suite.main(argc, argv);
}
