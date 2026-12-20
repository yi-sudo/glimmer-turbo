// Glimmer global-layer attention: D128, (Hq,Hkv)=(32,2), BF16 paged cache.
// FP64 oracle (tests/ops/softmax_attention/oracle.h) over the represented public values:
// BF16 K and FP16_RNE(BF16) V, as the causal_softmax_attention contract defines them.
#include "../../../tools/support/paged_kv_fixture.h"
#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/paged_kv_cache.h"
#include "cuda_fixture.h"
#include "ninfer/ops/kv_cache_append.h"
#include "ninfer/ops/softmax_attention.h"
#include "ops/float_codec.h"
#include "ops/graph_patch_check.h"
#include "ops/op_tester.h"
#include "ops/ragged_fixture.h"
#include "ops/softmax_attention/oracle.h"
#include "ops/suite.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr int kD   = 128;
constexpr int kHq  = 32;
constexpr int kHkv = 2;
constexpr int kPage = kPagedKVPageSize;
constexpr ops::AttentionHeadGeometry kGeometry{kD, kHq, kHkv};
// Unchanged BF16-cache criterion of the repo's causal attention suite.
constexpr ReductionCriterion kCriterion{2.8e-3, 1.0e-3, 2.7e-3};
constexpr std::uint16_t kSentinel = 0x7fc1u; // NaN in both BF16 and FP16 planes.

struct Inputs {
    float qk_amplitude = 0.5f;
    float scale        = float(1.0 / std::sqrt(128.0));
};

std::vector<std::uint16_t> random_bf16(std::size_t n, std::uint32_t seed, float lo, float hi) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<std::uint16_t> out(n);
    for (auto& x : out) x = f32_to_bf16(dist(rng));
    return out;
}

std::uint16_t bf16_to_f16_bits(std::uint16_t bf16) {
    return float_codec::f32_to_f16_bits(bf16_to_f32(bf16));
}

// Logical history of one cache row: [pos][head][d]. K is BF16 bits, V is FP16 bits.
struct HostRow {
    int capacity = 0; // table tokens
    std::vector<std::uint16_t> k, v;
    std::vector<bool> written;

    HostRow(int capacity_tokens, int history, std::uint32_t seed, float amplitude)
        : capacity(capacity_tokens),
          k(std::size_t(capacity_tokens) * kHkv * kD, kSentinel),
          v(std::size_t(capacity_tokens) * kHkv * kD, kSentinel), written(capacity_tokens, false) {
        const auto kk = random_bf16(std::size_t(history) * kHkv * kD, seed, -amplitude, amplitude);
        const auto vv = random_bf16(std::size_t(history) * kHkv * kD, seed + 7, -1.f, 1.f);
        for (std::size_t i = 0; i < kk.size(); ++i) {
            k[i] = kk[i];
            v[i] = bf16_to_f16_bits(vv[i]);
        }
        for (int p = 0; p < history; ++p) written[p] = true;
    }

    static std::size_t index(int pos, int head, int d) {
        return std::size_t(d) + kD * (std::size_t(head) + kHkv * std::size_t(pos));
    }

    // Column j of a contiguous [D,Hkv,...] BF16 input at absolute position pos.
    void append(const std::uint16_t* key, const std::uint16_t* value, int pos) {
        for (int h = 0; h < kHkv; ++h)
            for (int d = 0; d < kD; ++d) {
                k[index(pos, h, d)] = key[h * kD + d];
                v[index(pos, h, d)] = bf16_to_f16_bits(value[h * kD + d]);
            }
        written[pos] = true;
    }
};

// Oracle for `tokens` queries with absolute positions first..first+tokens-1 attending [0, pos].
void oracle_rows(const HostRow& row, const std::uint16_t* q, int tokens, int first, double scale,
                 double* out) {
    const int keys = first + tokens;
    naive_dense_softmax_attention(
        kGeometry, tokens, keys, scale,
        [&](int d, int h, int t) { return double(bf16_to_f32(q[d + kD * (h + kHq * t)])); },
        [&](int d, int h, int p) { return double(bf16_to_f32(row.k[HostRow::index(p, h, d)])); },
        [&](int d, int h, int p) {
            return double(float_codec::f16_bits_to_f32(row.v[HostRow::index(p, h, d)]));
        },
        [&](int t, int p) { return p <= first + t; },
        [&](int d, int h, int t, double value) { out[d + kD * (h + kHq * t)] = value; },
        std::int64_t(tokens) * kHq * keys * kD >= (1 << 16));
}

// Paged device cache with fragmented physical mapping and guard sentinels.
class GCache {
public:
    explicit GCache(const std::vector<HostRow>& rows)
        : rows_(int(rows.size())), logical_pages_(0), physical_pages_(0),
          packed_(make(rows)), table_(table_host_.size() * sizeof(std::int64_t)) {
        const auto offsets = packed_->table_offsets(table_host_);
        table_.copy_from_host(offsets.data(), offsets.size() * sizeof(std::int64_t));
        upload(rows);
    }

    PagedKVBatchLayerView view() {
        Tensor table(table_.span(), DType::I64, {logical_pages_, rows_});
        return {packed_->plane(0, table), packed_->plane(1, table), {}, {}, kD, kHkv,
                KvCacheStorage::BFloat16};
    }

    PagedKVLayerView single_view(int row) {
        Tensor table = Tensor(table_.span(), DType::I64, {logical_pages_, rows_})
                           .slice(1, row, 1)
                           .view({logical_pages_});
        return {packed_->plane(0, table), packed_->plane(1, table), {}, {}, kD, kHkv,
                KvCacheStorage::BFloat16};
    }

    void upload(const std::vector<HostRow>& rows) {
        std::vector<std::uint16_t> k(plane_elements(), kSentinel), v(plane_elements(), kSentinel);
        for (int r = 0; r < rows_; ++r)
            for (int p = 0; p < rows[r].capacity; ++p)
                for (int h = 0; h < kHkv; ++h) {
                    const auto dst = physical_index(r, p, h);
                    std::copy_n(&rows[r].k[HostRow::index(p, h, 0)], kD, &k[dst]);
                    std::copy_n(&rows[r].v[HostRow::index(p, h, 0)], kD, &v[dst]);
                }
        put(0, k, DType::BF16);
        put(1, v, DType::FP16);
    }

    void copy_from(const GCache& other) {
        CUDA_CHECK(cudaMemcpy(packed_->storage().data, other.packed_->storage().data,
                              packed_->storage().bytes, cudaMemcpyDeviceToDevice));
    }

    // Exact K/V bits for every row/position (including sentinel tails and unmapped pages).
    int verify(const std::string& label, const std::vector<HostRow>& expected) const {
        const auto kb = packed_->download_plane(0), vb = packed_->download_plane(1);
        std::vector<std::uint16_t> k(plane_elements()), v(plane_elements());
        std::memcpy(k.data(), kb.data(), kb.size());
        std::memcpy(v.data(), vb.data(), vb.size());
        std::vector<bool> mapped(std::size_t(physical_pages_) * kHkv * kPage, false);
        std::size_t mismatches = 0;
        for (int r = 0; r < rows_; ++r)
            for (int p = 0; p < expected[r].capacity; ++p)
                for (int h = 0; h < kHkv; ++h) {
                    const auto src = physical_index(r, p, h);
                    mapped[src / kD] = true;
                    for (int d = 0; d < kD; ++d) {
                        if (k[src + d] != expected[r].k[HostRow::index(p, h, d)]) ++mismatches;
                        if (v[src + d] != expected[r].v[HostRow::index(p, h, d)]) ++mismatches;
                    }
                }
        for (std::size_t row = 0; row < mapped.size(); ++row)
            if (!mapped[row])
                for (int d = 0; d < kD; ++d)
                    if (k[row * kD + d] != kSentinel || v[row * kD + d] != kSentinel) ++mismatches;
        int failures = 0;
        if (mismatches) {
            std::cerr << label << ": cache mismatches=" << mismatches << '\n';
            ++failures;
        }
        if (!packed_->guards_intact()) {
            std::cerr << label << ": cache record guards changed\n";
            ++failures;
        }
        return failures;
    }

private:
    std::unique_ptr<tool::PackedKVFixture> make(const std::vector<HostRow>& rows) {
        int linear = 0;
        for (const auto& row : rows)
            logical_pages_ = std::max(logical_pages_, (row.capacity + kPage - 1) / kPage);
        table_host_.assign(std::size_t(rows_) * logical_pages_, -1);
        for (int r = 0; r < rows_; ++r)
            for (int page = 0; page < (rows[r].capacity + kPage - 1) / kPage; ++page)
                table_host_[std::size_t(r) * logical_pages_ + page] = 2 * linear++ + 1;
        physical_pages_ = 2 * linear + 1;
        KVPageGeometry geometry;
        geometry.planes = {{DType::BF16, kD, kHkv}, {DType::FP16, kD, kHkv}};
        return std::make_unique<tool::PackedKVFixture>(cuda_environment().context.device(),
                                                       geometry, physical_pages_);
    }

    std::size_t plane_elements() const {
        return std::size_t(kD) * kPage * kHkv * physical_pages_;
    }

    // Dense fixture order per plane: [d, row, head, physical page].
    std::size_t physical_index(int row, int pos, int head) const {
        const int page = table_host_[std::size_t(row) * logical_pages_ + pos / kPage];
        return std::size_t(kD) *
               (std::size_t(pos % kPage) + kPage * (std::size_t(head) + kHkv * std::size_t(page)));
    }

    void put(int plane, const std::vector<std::uint16_t>& values, DType dtype) {
        Tensor dense({const_cast<std::uint16_t*>(values.data()), values.size() * 2, Device::cpu()},
                     dtype, {kD, kPage, kHkv, physical_pages_});
        packed_->upload_plane(plane, dense);
    }

    int rows_, logical_pages_, physical_pages_;
    std::vector<std::int32_t> table_host_;
    std::unique_ptr<tool::PackedKVFixture> packed_;
    GuardedDeviceBuffer table_;
};

int compare_live(const std::string& label, const std::vector<std::uint16_t>& got,
                 const std::vector<double>& ref, const std::vector<char>& live_column,
                 std::size_t column_elements) {
    std::vector<double> a, b;
    int failures      = 0;
    std::size_t zeros = 0;
    for (std::size_t c = 0; c < live_column.size(); ++c) {
        for (std::size_t i = 0; i < column_elements; ++i) {
            const auto idx = c * column_elements + i;
            if (live_column[c]) {
                a.push_back(bf16_to_f32(got[idx]));
                b.push_back(ref[idx]);
            } else if (got[idx] != 0) {
                ++zeros;
            }
        }
    }
    if (zeros) {
        std::cerr << label << ": inert columns not exact zero (" << zeros << ")\n";
        ++failures;
    }
    if (!a.empty()) {
        const auto stats = compute_reduction_stats(a.data(), b.data(), std::int64_t(a.size()));
        std::printf("  %-64s rel_l2=%.3e (limit %.1e) max_abs=%.3e\n", label.c_str(),
                    stats.relative_l2, kCriterion.relative_l2, stats.maximum_absolute_error);
        failures += verify_reduction(label, a, b, kCriterion);
    }
    return failures;
}

// ---------------------------------------------------------------- batched decode/verify

struct BatchCase {
    std::string name;
    int width;
    // One entry per phase; phase p uses contexts[p], valid[p] and buckets[p].
    std::vector<std::vector<int>> contexts;
    std::vector<std::vector<int>> valid; // empty = dense (no validity tensor)
    std::vector<ops::ContextBucket> buckets;
    bool graph       = false;
    Inputs inputs    = {};
    std::uint32_t seed = 1;
};

int run_batch(const BatchCase& c) {
    auto execution     = cuda_environment().context.execution_view();
    const int batch    = int(c.contexts.front().size());
    const int width    = c.width;
    const int phases   = int(c.contexts.size());
    const bool masked  = !c.valid.empty();
    const auto columns = std::size_t(width) * batch;
    std::vector<int> need(batch, 1);
    for (int p = 0; p < phases; ++p)
        for (int b = 0; b < batch; ++b) need[b] = std::max(need[b], c.contexts[p][b] + width);
    std::vector<HostRow> rows;
    for (int b = 0; b < batch; ++b) {
        int history = 0;
        for (int p = 0; p < phases; ++p) history = std::max(history, c.contexts[p][b]);
        rows.emplace_back(((need[b] + 2 + kPage - 1) / kPage) * kPage, history, c.seed + 11 * b,
                          c.inputs.qk_amplitude);
    }
    GCache cache(rows);
    std::optional<GCache> control;
    if (c.graph) control.emplace(rows);

    GuardedDeviceBuffer dq(columns * kHq * kD * 2), dk(columns * kHkv * kD * 2),
        dv(columns * kHkv * kD * 2), dp(columns * 4), dvalid(batch * 4), drows(batch * 4),
        dout(columns * kHq * kD * 2);
    Tensor tq(dq.span(), DType::BF16, {kD, kHq, width, batch});
    Tensor tk(dk.span(), DType::BF16, {kD, kHkv, width, batch});
    Tensor tv(dv.span(), DType::BF16, {kD, kHkv, width, batch});
    Tensor tp(dp.span(), DType::I32, {width, batch});
    Tensor tvalid(dvalid.span(), DType::I32, {batch});
    Tensor trows(drows.span(), DType::I32, {batch});
    Tensor tout(dout.span(), DType::BF16, {kD, kHq, width, batch});
    const auto [lo, hi] = std::minmax_element(c.buckets.begin(), c.buckets.end());
    const auto capacity = ops::causal_softmax_attention_workspace_capacity_bytes(
        kGeometry, KvCacheStorage::BFloat16, {*lo, *hi}, batch, width, width,
        execution.multiprocessor_count());
    GuardedDeviceBuffer scratch(std::max<std::size_t>(capacity, 256));
    MemoryArena workspace(scratch.span());
    const auto launch = [&](ops::ContextBucket bucket, CudaExecutionView cuda) {
        ops::causal_softmax_attention(tq, tk, tv, tp, masked ? tvalid : Tensor{}, trows, kGeometry,
                                      c.inputs.scale, cache.view(), bucket, workspace, tout, cuda);
    };

    int failures = 0;
    std::vector<CapturedKernelSequence> captures;
    std::optional<FlatGraphPatchHarness> patched, updated;
    if (c.graph) {
        std::vector<ops::OpGraphProfile> profiles;
        for (const auto bucket : c.buckets) {
            profiles.push_back(ops::causal_softmax_attention_graph_profile(
                kGeometry, KvCacheStorage::BFloat16, bucket, batch, width,
                execution.multiprocessor_count(), true, masked));
            captures.emplace_back(execution, [&](auto cuda) { launch(bucket, cuda); });
            if (captures.back().params().size() != captures.front().params().size()) {
                std::cerr << c.name << ": kernel node count changes across buckets\n";
                ++failures;
            }
            for (std::size_t i = 0; i + 1 < profiles.size(); ++i)
                if (profiles[i] == profiles.back() &&
                    !same_kernel_launches(captures[i], captures.back())) {
                    std::cerr << c.name << ": equal graph profiles, different launches\n";
                    ++failures;
                }
        }
        if (failures) return failures;
        patched.emplace(captures.front());
        updated.emplace(captures.front());
    }

    for (int phase = 0; phase < phases; ++phase) {
        const auto& ctx = c.contexts[phase];
        std::vector<int> valid = masked ? c.valid[phase] : std::vector<int>(batch, width);
        std::vector<int> positions(columns), table_rows(batch);
        for (int b = 0; b < batch; ++b) {
            table_rows[b] = valid[b] == 0 ? -1 : b;
            for (int j = 0; j < width; ++j)
                positions[b * width + j] = valid[b] == 0 ? -1 : ctx[b] + std::min(j, valid[b] - 1);
        }
        const auto seed = c.seed * 977 + 31 * phase;
        const float a   = c.inputs.qk_amplitude;
        auto q = random_bf16(columns * kHq * kD, seed, -a, a);
        auto k = random_bf16(columns * kHkv * kD, seed + 1, -a, a);
        auto v = random_bf16(columns * kHkv * kD, seed + 2, -1.f, 1.f);
        dq.copy_from_host(q.data(), q.size() * 2);
        dk.copy_from_host(k.data(), k.size() * 2);
        dv.copy_from_host(v.data(), v.size() * 2);
        dp.copy_from_host(positions.data(), positions.size() * 4);
        dvalid.copy_from_host(valid.data(), batch * 4);
        drows.copy_from_host(table_rows.data(), batch * 4);
        dout.fill(0xff);
        scratch.fill(phase ? 0xa5 : 0x5a);
        if (control) control->copy_from(cache);
        cuda_synchronize();

        std::vector<double> reference(q.size(), 0.0);
        std::vector<char> live(columns, 0);
        for (int b = 0; b < batch; ++b) {
            for (int j = 0; j < valid[b]; ++j) {
                live[b * width + j] = 1;
                rows[b].append(&k[(std::size_t(b) * width + j) * kHkv * kD],
                               &v[(std::size_t(b) * width + j) * kHkv * kD], ctx[b] + j);
            }
            if (valid[b])
                oracle_rows(rows[b], &q[std::size_t(b) * width * kHq * kD], valid[b], ctx[b],
                            c.inputs.scale, &reference[std::size_t(b) * width * kHq * kD]);
        }
        std::string label = c.name + " phase=" + std::to_string(phase) + " bucket=" +
                            std::string(ops::context_bucket_name(c.buckets[phase]));
        const auto check = [&](const std::string& what) {
            cuda_synchronize(execution.stream());
            std::vector<std::uint16_t> out(q.size());
            dout.copy_to_host(out.data(), out.size() * 2);
            int f = compare_live(what, out, reference, live, std::size_t(kHq) * kD);
            f += cache.verify(what + " cache", rows);
            return f;
        };
        if (c.graph) {
            patched->patch_and_launch(captures[phase], execution);
            failures += check(label + " node-patch");
            cache.copy_from(*control);
            dout.fill(0xff);
            cuda_synchronize();
            updated->update_whole_graph_and_launch(captures[phase], execution);
            failures += check(label + " graph-update");
        } else {
            launch(c.buckets[phase], execution);
            failures += check(label);
        }
        std::vector<std::uint16_t> q_after(q.size());
        dq.copy_to_host(q_after.data(), q_after.size() * 2);
        if (q_after != q) {
            std::cerr << label << ": q modified\n";
            ++failures;
        }
        failures += dq.verify_guards(label + " q") + dout.verify_guards(label + " out") +
                    scratch.verify_guards(label + " workspace");
    }
    return failures;
}

// ---------------------------------------------------------------- ragged / packed prefill

struct RaggedCase {
    std::string name;
    std::vector<int> lengths, histories;
    Inputs inputs      = {};
    std::uint32_t seed = 5;
};

int run_ragged(const RaggedCase& c) {
    auto execution     = cuda_environment().context.execution_view();
    const int segments = int(c.lengths.size());
    RaggedFixture ragged(c.lengths);
    const int n = ragged.tokens();
    // Segment s uses cache table row S-1-s; row r therefore holds segment S-1-r's history.
    std::vector<int> table_rows(segments);
    for (int s = 0; s < segments; ++s) table_rows[s] = segments - 1 - s;
    std::vector<HostRow> rows;
    int visible = 1;
    for (int r = 0; r < segments; ++r) {
        const int s    = segments - 1 - r;
        const int need = c.histories[s] + c.lengths[s];
        visible        = std::max(visible, need);
        rows.emplace_back(((need + 5 + kPage - 1) / kPage) * kPage, c.histories[s],
                          c.seed + 13 * s, c.inputs.qk_amplitude);
    }
    const auto bucket = ops::select_context_bucket(visible);
    GCache cache(rows);
    const float a = c.inputs.qk_amplitude;
    auto q        = random_bf16(std::size_t(n) * kHq * kD, c.seed * 3, -a, a);
    auto k        = random_bf16(std::size_t(n) * kHkv * kD, c.seed * 3 + 1, -a, a);
    auto v        = random_bf16(std::size_t(n) * kHkv * kD, c.seed * 3 + 2, -1.f, 1.f);
    std::vector<int> positions(n);
    std::vector<HostRow> expected = rows;
    std::vector<double> reference(q.size());
    for (int s = 0; s < segments; ++s) {
        const int begin = ragged.prefix[s];
        auto& row       = expected[table_rows[s]];
        for (int t = 0; t < c.lengths[s]; ++t) {
            positions[begin + t] = c.histories[s] + t;
            row.append(&k[std::size_t(begin + t) * kHkv * kD], &v[std::size_t(begin + t) * kHkv * kD],
                       c.histories[s] + t);
        }
        oracle_rows(row, &q[std::size_t(begin) * kHq * kD], c.lengths[s], c.histories[s],
                    c.inputs.scale, &reference[std::size_t(begin) * kHq * kD]);
    }
    auto dq = to_device(q), dk = to_device(k), dv = to_device(v), dp = to_device(positions),
         drows = to_device(table_rows);
    GuardedDeviceBuffer dout(q.size() * 2);
    Tensor tq(dq.span(), DType::BF16, {kD, kHq, n}), tk(dk.span(), DType::BF16, {kD, kHkv, n}),
        tv(dv.span(), DType::BF16, {kD, kHkv, n}), tp(dp.span(), DType::I32, {n}),
        trows(drows.span(), DType::I32, {segments}), tout(dout.span(), DType::BF16, {kD, kHq, n});
    const auto capacity = ops::causal_softmax_attention_ragged_workspace_capacity_bytes(
        kGeometry, KvCacheStorage::BFloat16, bucket, n, n, segments, segments,
        execution.multiprocessor_count());
    GuardedDeviceBuffer scratch(std::max<std::size_t>(capacity, 256));
    MemoryArena workspace(scratch.span());
    dout.fill(0xff);
    cuda_synchronize();
    ops::causal_softmax_attention(tq, tk, tv, ragged.view, tp, trows, kGeometry, c.inputs.scale,
                                  cache.view(), bucket, workspace, tout, execution);
    cuda_synchronize(execution.stream());
    std::vector<std::uint16_t> out(q.size());
    dout.copy_to_host(out.data(), out.size() * 2);
    const std::string label = c.name + " N=" + std::to_string(n) + " S=" +
                              std::to_string(segments) + " bucket=" +
                              std::string(ops::context_bucket_name(bucket));
    int failures = compare_live(label, out, reference, std::vector<char>(n, 1),
                                std::size_t(kHq) * kD);
    failures += cache.verify(label + " cache", expected);
    failures += dout.verify_guards(label + " out") + scratch.verify_guards(label + " workspace");
    if (workspace.peak_used() > capacity) {
        std::cerr << label << ": workspace exceeded capacity query\n";
        ++failures;
    }
    return failures;
}

// ---------------------------------------------------------------- read-only cached

int run_cached(int tokens, int history, std::uint32_t seed) {
    auto execution = cuda_environment().context.execution_view();
    std::vector<HostRow> rows;
    rows.emplace_back(((history + tokens + kPage - 1) / kPage) * kPage + kPage, history + tokens,
                      seed, 0.5f);
    GCache cache(rows);
    const int first = history;
    auto q          = random_bf16(std::size_t(tokens) * kHq * kD, seed + 3, -.5f, .5f);
    std::vector<int> positions(tokens);
    std::iota(positions.begin(), positions.end(), first);
    std::vector<double> reference(q.size());
    const float scale = float(1.0 / std::sqrt(128.0));
    oracle_rows(rows[0], q.data(), tokens, first, scale, reference.data());
    auto dq = to_device(q), dp = to_device(positions);
    GuardedDeviceBuffer dout(q.size() * 2);
    Tensor tq(dq.span(), DType::BF16, {kD, kHq, tokens}), tp(dp.span(), DType::I32, {tokens}),
        tout(dout.span(), DType::BF16, {kD, kHq, tokens});
    const auto bucket   = ops::select_context_bucket(history + tokens);
    const auto capacity = ops::causal_softmax_attention_workspace_capacity_bytes(
        kGeometry, KvCacheStorage::BFloat16, bucket, 1, tokens, tokens,
        execution.multiprocessor_count());
    GuardedDeviceBuffer scratch(std::max<std::size_t>(capacity, 256));
    MemoryArena workspace(scratch.span());
    ops::causal_softmax_attention_cached(tq, tp, kGeometry, scale, cache.single_view(0), bucket,
                                         workspace, tout, execution);
    cuda_synchronize(execution.stream());
    std::vector<std::uint16_t> out(q.size());
    dout.copy_to_host(out.data(), out.size() * 2);
    const std::string label =
        "cached T=" + std::to_string(tokens) + " history=" + std::to_string(history);
    return compare_live(label, out, reference, std::vector<char>(tokens, 1),
                        std::size_t(kHq) * kD) +
           cache.verify(label + " cache unchanged", rows);
}

// Prefill chunking invariance: the same query rows computed in chunks of different widths (all on
// the Prefill256 route, history not tile-aligned, split slices active) must give identical bits.
// Every chunk here is wider than 256; narrower tails take the grouped kernels.
int run_chunk_invariance(int history, int tokens, std::vector<int> chunks, std::uint32_t seed) {
    auto execution = cuda_environment().context.execution_view();
    std::vector<HostRow> rows;
    rows.emplace_back(((history + tokens + kPage - 1) / kPage) * kPage + kPage, history + tokens,
                      seed, 0.5f);
    GCache cache(rows);
    auto q = random_bf16(std::size_t(tokens) * kHq * kD, seed + 3, -.5f, .5f);
    const float scale = float(1.0 / std::sqrt(128.0));
    std::vector<double> reference(q.size());
    oracle_rows(rows[0], q.data(), tokens, history, scale, reference.data());
    const std::size_t row_elems = std::size_t(kHq) * kD;
    int failures = 0;
    std::vector<std::uint16_t> first;
    for (const int chunk : chunks) {
        std::vector<std::uint16_t> all(q.size());
        for (int begin = 0; begin < tokens; begin += chunk) {
            const int width = std::min(chunk, tokens - begin);
            std::vector<std::uint16_t> qc(q.begin() + std::ptrdiff_t(begin * row_elems),
                                          q.begin() + std::ptrdiff_t((begin + width) * row_elems));
            std::vector<int> positions(width);
            std::iota(positions.begin(), positions.end(), history + begin);
            auto dq = to_device(qc), dp = to_device(positions);
            GuardedDeviceBuffer dout(qc.size() * 2);
            Tensor tq(dq.span(), DType::BF16, {kD, kHq, width}), tp(dp.span(), DType::I32, {width}),
                tout(dout.span(), DType::BF16, {kD, kHq, width});
            const auto bucket   = ops::select_context_bucket(history + begin + width);
            const auto capacity = ops::causal_softmax_attention_workspace_capacity_bytes(
                kGeometry, KvCacheStorage::BFloat16, bucket, 1, width, width,
                execution.multiprocessor_count());
            GuardedDeviceBuffer scratch(std::max<std::size_t>(capacity, 256));
            scratch.fill(0x5a);
            MemoryArena workspace(scratch.span());
            ops::causal_softmax_attention_cached(tq, tp, kGeometry, scale, cache.single_view(0),
                                                 bucket, workspace, tout, execution);
            cuda_synchronize(execution.stream());
            dout.copy_to_host(all.data() + begin * row_elems, qc.size() * 2);
            failures += dout.verify_guards("chunk " + std::to_string(chunk) + " out") +
                        scratch.verify_guards("chunk " + std::to_string(chunk) + " workspace");
        }
        const std::string label = "chunk invariance history=" + std::to_string(history) +
                                  " T=" + std::to_string(tokens) + " chunk=" + std::to_string(chunk);
        failures += compare_live(label, all, reference, std::vector<char>(tokens, 1), row_elems);
        if (first.empty()) {
            first = all;
        } else {
            std::size_t differing = 0;
            for (std::size_t i = 0; i < all.size(); ++i) differing += all[i] != first[i];
            std::printf("  %-64s %s (%zu differing elements vs chunk=%d)\n", label.c_str(),
                        differing ? "FAIL" : "bit-identical", differing, chunks.front());
            failures += differing != 0;
        }
    }
    return failures;
}

// ---------------------------------------------------------------- kv_cache_append

int run_append_single(int tokens, int first, std::uint32_t seed) {
    auto execution = cuda_environment().context.execution_view();
    std::vector<HostRow> rows;
    rows.emplace_back(((first + tokens + kPage - 1) / kPage) * kPage + kPage, first, seed, 0.5f);
    GCache cache(rows);
    auto k = random_bf16(std::size_t(tokens) * kHkv * kD, seed + 1, -2.f, 2.f);
    auto v = random_bf16(std::size_t(tokens) * kHkv * kD, seed + 2, -70000.f, 70000.f);
    std::vector<int> positions(tokens);
    std::iota(positions.begin(), positions.end(), first);
    for (int t = 0; t < tokens; ++t)
        rows[0].append(&k[std::size_t(t) * kHkv * kD], &v[std::size_t(t) * kHkv * kD], first + t);
    auto dk = to_device(k), dv = to_device(v), dp = to_device(positions);
    Tensor tk(dk.span(), DType::BF16, {kD, kHkv, tokens}), tv(dv.span(), DType::BF16, {kD, kHkv, tokens}),
        tp(dp.span(), DType::I32, {tokens});
    ops::kv_cache_append(tk, tv, tp, cache.single_view(0), execution);
    cuda_synchronize(execution.stream());
    const std::string label =
        "append single T=" + std::to_string(tokens) + " first=" + std::to_string(first);
    const int f = cache.verify(label, rows);
    std::printf("  %-64s %s (exact bits)\n", label.c_str(), f ? "FAIL" : "exact");
    return f;
}

int run_append_ragged(std::vector<int> lengths, std::vector<int> firsts, std::uint32_t seed) {
    auto execution = cuda_environment().context.execution_view();
    RaggedFixture ragged(lengths);
    const int n = ragged.tokens(), segments = int(lengths.size());
    // Segment s writes table row (s+1)%S; row r holds segment (r+S-1)%S's history.
    std::vector<int> table_rows(segments);
    for (int s = 0; s < segments; ++s) table_rows[s] = (s + 1) % segments;
    std::vector<HostRow> rows;
    for (int r = 0; r < segments; ++r) {
        const int s = (r + segments - 1) % segments;
        rows.emplace_back(((firsts[s] + lengths[s] + kPage - 1) / kPage) * kPage + kPage,
                          firsts[s], seed + s, 0.5f);
    }
    GCache cache(rows);
    auto k = random_bf16(std::size_t(n) * kHkv * kD, seed + 100, -2.f, 2.f);
    auto v = random_bf16(std::size_t(n) * kHkv * kD, seed + 101, -2.f, 2.f);
    std::vector<int> positions(n);
    for (int s = 0; s < segments; ++s)
        for (int t = 0; t < lengths[s]; ++t) {
            const int i  = ragged.prefix[s] + t;
            positions[i] = firsts[s] + t;
            rows[table_rows[s]].append(&k[std::size_t(i) * kHkv * kD],
                                       &v[std::size_t(i) * kHkv * kD], firsts[s] + t);
        }
    auto dk = to_device(k), dv = to_device(v), dp = to_device(positions),
         drows = to_device(table_rows);
    Tensor tk(dk.span(), DType::BF16, {kD, kHkv, n}), tv(dv.span(), DType::BF16, {kD, kHkv, n}),
        tp(dp.span(), DType::I32, {n}), trows(drows.span(), DType::I32, {segments});
    ops::kv_cache_append(tk, tv, ragged.view, tp, trows, cache.view(), execution);
    cuda_synchronize(execution.stream());
    std::string label = "append ragged lengths={";
    for (int s = 0; s < segments; ++s) label += (s ? "," : "") + std::to_string(lengths[s]);
    label += "}";
    const int f = cache.verify(label, rows);
    std::printf("  %-64s %s (exact bits)\n", label.c_str(), f ? "FAIL" : "exact");
    return f;
}

int run_append_prefix(int width, std::vector<int> counts, std::vector<int> firsts,
                      std::uint32_t seed) {
    auto execution  = cuda_environment().context.execution_view();
    const int batch = int(counts.size());
    std::vector<HostRow> rows;
    for (int b = 0; b < batch; ++b)
        rows.emplace_back(((firsts[b] + width + kPage - 1) / kPage) * kPage + kPage, firsts[b],
                          seed + b, 0.5f);
    GCache cache(rows);
    const auto columns = std::size_t(width) * batch;
    auto k = random_bf16(columns * kHkv * kD, seed + 100, -2.f, 2.f);
    auto v = random_bf16(columns * kHkv * kD, seed + 101, -2.f, 2.f);
    std::vector<int> positions(columns), table_rows(batch);
    for (int b = 0; b < batch; ++b) {
        table_rows[b] = batch - 1 - b;
        for (int j = 0; j < width; ++j) positions[b * width + j] = firsts[b] + j;
        for (int j = 0; j < counts[b]; ++j)
            rows[table_rows[b]].append(&k[(std::size_t(b) * width + j) * kHkv * kD],
                                       &v[(std::size_t(b) * width + j) * kHkv * kD],
                                       firsts[b] + j);
    }
    // Host rows were created per batch index; histories must follow the row mapping.
    // Use symmetric firsts so each row's history matches (asserted by the caller's data).
    auto dk = to_device(k), dv = to_device(v), dp = to_device(positions), dc = to_device(counts),
         drows = to_device(table_rows);
    Tensor tk(dk.span(), DType::BF16, {kD, kHkv, width, batch}),
        tv(dv.span(), DType::BF16, {kD, kHkv, width, batch}),
        tp(dp.span(), DType::I32, {width, batch}), tc(dc.span(), DType::I32, {batch}),
        trows(drows.span(), DType::I32, {batch});
    const auto [mn, mx] = std::minmax_element(counts.begin(), counts.end());
    ops::kv_cache_append_prefix(tk, tv, tp, tc, trows,
                                {std::uint32_t(*mn), std::uint32_t(*mx)}, cache.view(),
                                execution);
    cuda_synchronize(execution.stream());
    std::string label = "append prefix W=" + std::to_string(width) + " counts={";
    for (int b = 0; b < batch; ++b) label += (b ? "," : "") + std::to_string(counts[b]);
    label += "}";
    const int f = cache.verify(label, rows);
    std::printf("  %-64s %s (exact bits)\n", label.c_str(), f ? "FAIL" : "exact");
    return f;
}

// ---------------------------------------------------------------- timing (no assertion)

int run_timing() {
    auto execution = cuda_environment().context.execution_view();
    const auto time_case = [&](const char* name, ops::AttentionHeadGeometry g, int width,
                               int batch, int context) {
        const int d = g.head_dim;
        KVPageGeometry geometry;
        geometry.planes   = {{DType::BF16, d, g.kv_heads}, {DType::FP16, d, g.kv_heads}};
        const int pages   = (context + width + kPage - 1) / kPage + 1;
        tool::PackedKVFixture packed(execution.device(), geometry, pages * batch);
        std::vector<std::int32_t> table(std::size_t(pages) * batch);
        std::iota(table.begin(), table.end(), 0);
        const auto offsets = packed.table_offsets(table);
        auto dtable        = to_device(offsets);
        Tensor ttable(dtable.span(), DType::I64, {pages, batch});
        PagedKVBatchLayerView view{packed.plane(0, ttable), packed.plane(1, ttable), {}, {}, d,
                                   g.kv_heads, KvCacheStorage::BFloat16};
        CUDA_CHECK(cudaMemset(packed.storage().data, 0, packed.storage().bytes));
        const auto cols = std::size_t(width) * batch;
        auto q = random_bf16(cols * g.query_heads * d, 1, -.5f, .5f);
        auto k = random_bf16(cols * g.kv_heads * d, 2, -.5f, .5f);
        auto dq = to_device(q), dk = to_device(k), dv = to_device(k);
        std::vector<int> pos(cols), rows(batch);
        for (int b = 0; b < batch; ++b) {
            rows[b] = b;
            for (int j = 0; j < width; ++j) pos[b * width + j] = context + j;
        }
        auto dp = to_device(pos), drows = to_device(rows);
        DeviceBuffer dout(execution.device(), q.size() * 2);
        Tensor tq(dq.span(), DType::BF16, {d, g.query_heads, width, batch}),
            tk(dk.span(), DType::BF16, {d, g.kv_heads, width, batch}),
            tv(dv.span(), DType::BF16, {d, g.kv_heads, width, batch}),
            tp(dp.span(), DType::I32, {width, batch}), tr(drows.span(), DType::I32, {batch}),
            to(dout.span(), DType::BF16, {d, g.query_heads, width, batch});
        const auto bucket = ops::select_context_bucket(context + width);
        const auto bytes  = ops::causal_softmax_attention_workspace_capacity_bytes(
            g, KvCacheStorage::BFloat16, bucket, batch, width, width,
            execution.multiprocessor_count());
        DeviceBuffer scratch(execution.device(), std::max<std::size_t>(bytes, 256));
        MemoryArena ws(scratch.span());
        const float scale = float(1.0 / std::sqrt(double(d)));
        const auto run    = [&] {
            ops::causal_softmax_attention(tq, tk, tv, tp, Tensor{}, tr, g, scale, view, bucket,
                                          ws, to, execution);
        };
        for (int i = 0; i < 5; ++i) run();
        cudaEvent_t start, stop;
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));
        constexpr int iterations = 50;
        CUDA_CHECK(cudaEventRecord(start, execution.stream()));
        for (int i = 0; i < iterations; ++i) run();
        CUDA_CHECK(cudaEventRecord(stop, execution.stream()));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        const double us    = 1000.0 * ms / iterations;
        const double bytes_kv = double(batch) * (context + width) * g.kv_heads * d * 4.0;
        std::printf("  TIMING %-28s D=%d Hq=%d Hkv=%d W=%d B=%d ctx=%d : %9.2f us  (KV read %.1f GB/s)\n",
                    name, d, g.query_heads, g.kv_heads, width, batch, context, us,
                    bytes_kv / (us * 1e3));
        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));
    };
    for (const auto g : {kGeometry, ops::AttentionHeadGeometry{256, 16, 2}}) {
        time_case("decode", g, 1, 1, 4096);
        time_case("decode", g, 1, 1, 32768);
        time_case("decode B4", g, 1, 4, 8192);
        time_case("verify", g, 16, 1, 8192);
        time_case("verify B4", g, 16, 4, 8192);
        time_case("prefill chunk", g, 2048, 1, 0);
        time_case("prefill chunk +ctx", g, 2048, 1, 8192);
        time_case("prefill 256", g, 256, 1, 4096);
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    OpSuite suite;
    using ops::ContextBucket;
    const auto K2 = ContextBucket::K2, K8 = ContextBucket::K8, K16 = ContextBucket::K16;
    const auto batch = [&](BatchCase c, std::string policy) {
        const auto id = c.name;
        suite.add(id, [c] { return run_batch(c); }, {{"suite", "attention"}, {"policy", policy}});
    };
    // Decode T=1.
    batch({"decode T1 B1 ctx0", 1, {{0}}, {}, {K2}}, "decode");
    batch({"decode T1 B1 ctx37", 1, {{37}}, {}, {K2}}, "decode");
    batch({"decode T1 B1 ctx4100", 1, {{4100}}, {}, {K8}}, "decode");
    batch({"decode T1 B1 ctx40000", 1, {{40000}}, {}, {ContextBucket::K64}}, "decode");
    batch({"decode T1 B4 ctx{0,5,130,3000}", 1, {{0, 5, 130, 3000}}, {}, {K8}}, "decode");
    batch({"decode T1 B4 masked{1,0,1,1}", 1, {{64, 9, 2047, 500}}, {{1, 0, 1, 1}}, {K8}},
          "decode");
    // Speculative verify block T=2..16 (dense and provisional-suffix masked).
    batch({"verify T2 B1 ctx100", 2, {{100}}, {}, {K2}}, "verify");
    batch({"verify T7 B3 ctx{0,63,1500}", 7, {{0, 63, 1500}}, {}, {K2}}, "verify");
    batch({"verify T16 B1 ctx0", 16, {{0}}, {}, {K2}}, "verify");
    batch({"verify T16 B1 ctx1000", 16, {{1000}}, {}, {K2}}, "verify");
    batch({"verify T16 B4 ctx{0,17,640,2500}", 16, {{0, 17, 640, 2500}}, {}, {K8}}, "verify");
    batch({"verify T16 B4 provisional valid{16,7,0,3}", 16, {{0, 17, 640, 2500}},
           {{16, 7, 0, 3}}, {K8}},
          "verify");
    batch({"verify T16 B4 ctx{5000,9000,12000,64} K16", 16, {{5000, 9000, 12000, 64}}, {},
           {K16}},
          "verify");
    // Sharper softmax: unit-RMS Q/K and a larger caller-provided scale.
    batch({"verify T16 B2 sharp scale=0.34", 16, {{300, 2000}}, {}, {K2}, false, {1.7f, 0.34f}},
          "verify");
    batch({"decode T1 B2 sharp scale=1.0", 1, {{300, 5000}}, {}, {K8}, false, {1.0f, 1.0f}},
          "decode");
    // Graph capture at the smallest bucket, node patch / whole-graph update to larger buckets.
    batch({"graph T1 B4 masked",
           1,
           {{0, 10, 500, 1500}, {1600, 30, 5000, 2000}, {9000, 40, 5100, 12000}},
           {{1, 1, 1, 1}, {1, 0, 1, 1}, {1, 1, 0, 1}},
           {K2, K8, K16},
           true},
          "graph");
    batch({"graph T16 B4 masked",
           16,
           {{0, 10, 500, 1500}, {1600, 30, 5000, 2000}, {9000, 40, 5100, 12000}},
           {{16, 3, 0, 9}, {1, 16, 7, 0}, {16, 16, 16, 2}},
           {K2, K8, K16},
           true},
          "graph");
    batch({"graph T16 B1 dense", 16, {{100}, {3000}, {10000}}, {}, {K2, K8, K16}, true}, "graph");
    // Long contexts above 256k (compact profile admits K512 and M1).
    const auto K256 = ContextBucket::K256, K512 = ContextBucket::K512, M1 = ContextBucket::M1;
    batch({"decode T1 B1 ctx300000 K512", 1, {{300000}}, {}, {K512}}, "long");
    batch({"decode T1 B2 ctx{600000,70000} M1", 1, {{600000, 70000}}, {}, {M1}}, "long");
    batch({"verify T16 B2 ctx{410000,5} K512", 16, {{410000, 5}}, {}, {K512}}, "long");
    batch({"graph T1 B2 K256->K512->M1",
           1,
           {{200000, 50}, {400000, 260000}, {700000, 100}},
           {},
           {K256, K512, M1},
           true},
          "long");

    // Single-row prefill widths >= 512 take the compact Prefill256 route (split KV slices merged
    // from FP32 partials when the plan asks for them); graph capture patches across buckets whose
    // slice counts differ.
    const auto K32 = ContextBucket::K32, K128 = ContextBucket::K128;
    batch({"prefill T512 B1 ctx3000", 512, {{3000}}, {}, {K8}}, "prefill");
    batch({"prefill T1024 B1 ctx0", 1024, {{0}}, {}, {K2}}, "prefill");
    batch({"prefill T1024 B1 ctx20000 K32", 1024, {{20000}}, {}, {K32}}, "prefill");
    batch({"prefill T700 B1 masked valid{450}", 700, {{5000}}, {{450}}, {K8}}, "prefill");
    batch({"prefill T1024 B1 sharp scale=0.34", 1024, {{9000}}, {}, {K16}, false, {1.7f, 0.34f}},
          "prefill");
    batch({"graph T768 B1 prefill K2->K32->K128",
           768,
           {{100}, {20000}, {60000}},
           {},
           {K2, K32, K128},
           true},
          "graph");

    // Prefill: single request (batched overload via one ragged segment) and ragged batches.
    const auto ragged = [&](RaggedCase c) {
        const auto id = c.name;
        suite.add(id, [c] { return run_ragged(c); }, {{"suite", "attention"}, {"policy", "prefill"}});
    };
    ragged({"prefill single 2048 hist0", {2048}, {0}});
    ragged({"prefill single 2048 hist1500", {2048}, {1500}});
    ragged({"prefill single 1000 hist7000", {1000}, {7000}});
    ragged({"prefill single 200 hist3000", {200}, {3000}});
    ragged({"prefill single 17 hist0", {17}, {0}});
    ragged({"ragged two-long + shorts", {700, 5, 16, 300, 1}, {0, 100, 2000, 64, 4000}});
    ragged({"ragged one-long + shorts", {1000, 3, 9}, {500, 0, 77}});
    ragged({"ragged shorts only", {16, 1, 7, 12}, {0, 3000, 64, 1}});
    ragged({"ragged 4x512 chunk", {512, 512, 512, 512}, {0, 1024, 200, 3000}});
    ragged({"prefill single 1024 hist400000", {1024}, {400000}});
    ragged({"ragged long-history + shorts", {512, 16, 3}, {500000, 100, 300000}});

    suite.add("cached T1", [] { return run_cached(1, 3000, 21); },
              {{"suite", "attention"}, {"policy", "cached"}});
    suite.add("cached T16", [] { return run_cached(16, 700, 22); },
              {{"suite", "attention"}, {"policy", "cached"}});
    suite.add("cached T1024", [] { return run_cached(1024, 1000, 23); },
              {{"suite", "attention"}, {"policy", "cached"}});
    suite.add("chunk invariance", [] { return run_chunk_invariance(9000, 2688, {2048, 1024, 384, 300}, 24); },
              {{"suite", "attention"}, {"policy", "prefill"}});

    const auto append = [&](std::string id, std::function<int()> run) {
        suite.add(id, std::move(run), {{"suite", "append"}});
    };
    append("append single T1", [] { return run_append_single(1, 0, 31); });
    append("append single T16", [] { return run_append_single(16, 70, 32); });
    append("append single T300", [] { return run_append_single(300, 1000, 33); });
    append("append ragged", [] { return run_append_ragged({5, 300, 1, 64}, {0, 30, 4000, 64}, 34); });
    append("append prefix", [] { return run_append_prefix(16, {0, 3, 16, 1}, {64, 64, 64, 64}, 35); });
    append("append prefix W1", [] { return run_append_prefix(1, {1, 1, 0}, {0, 0, 0}, 36); });

    suite.add("rejects unsupported D128 profiles", [] {
        int failures       = 0;
        const auto expect_throw = [&](const char* what, auto&& call) {
            try {
                call();
                std::cerr << what << ": accepted\n";
                ++failures;
            } catch (const std::invalid_argument&) {}
        };
        expect_throw("D128 FP8 cache", [] {
            (void)ops::causal_softmax_attention_workspace_capacity_bytes(
                kGeometry, KvCacheStorage::Fp8E4m3fnGroup128Ue8m0, ContextBucket::K2, 1, 1, 1, 100);
        });
        expect_throw("D128 (32,4)", [] {
            (void)ops::causal_softmax_attention_graph_profile(
                {128, 32, 4}, KvCacheStorage::BFloat16, ContextBucket::K2, 1, 1, 100);
        });
        expect_throw("D128 (16,2)", [] {
            (void)ops::causal_softmax_attention_workspace_capacity_bytes(
                {128, 16, 2}, KvCacheStorage::BFloat16, ContextBucket::K2, 1, 1, 1, 100);
        });
        std::printf("  %-64s %s\n", "rejects unsupported D128 profiles", failures ? "FAIL" : "ok");
        return failures;
    }, {{"suite", "attention"}, {"policy", "contract"}});
    suite.add("timing", run_timing, {{"suite", "timing"}});
    return suite.main(argc, argv);
}
