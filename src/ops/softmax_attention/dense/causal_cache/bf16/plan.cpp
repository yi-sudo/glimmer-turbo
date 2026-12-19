#include "ops/softmax_attention/dense/causal_cache/bf16/plan.h"
#include "ops/softmax_attention/kernels/causal/operands.h"
#include "ops/softmax_attention/kernels/causal/partition.h"
#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {
constexpr int kGroupedPrefillMaxWidth = 256;
// Compact D128 profile: single-row widths from here take the Prefill256 route.
constexpr int kCompactPrefillMinWidth = 512;
// Bound on the FP32 partial bytes of one split prefill launch.
constexpr std::int64_t kCompactPrefillPartialBytes = std::int64_t{64} << 20;

// KV slices per query tile for the Prefill256 route. Every (head, query tile, slice) CTA owns one
// SM (99 KB shared memory), so the slice count trades last-wave idle SMs against the FP32 partial
// round trip, estimated at the visible length of the bucket (an upper bound under graph replay).
int compact_prefill_splits(int width, int visible, int sms) {
    using S                        = Bf16KvInstanceTraits<Bf16KvInstance::Prefill256>::Schedule;
    const std::int64_t tiles       = (width + S::kQueryRows - 1) / S::kQueryRows;
    const std::int64_t items       = tiles * 32;
    const std::int64_t slice_bytes = std::int64_t(width) * 32 * kCausalCompactHeadDim * 4;
    const int limit =
        int(std::clamp<std::int64_t>(kCompactPrefillPartialBytes / slice_bytes, 1, 8));
    // Microseconds: one CTA computes ~1.6 GFLOP/ms; partials cost a write and a read at ~1.5 TB/s.
    const double item_us = double(S::kQueryRows) * (double(visible) + width / 2.0) *
                           (4.0 * kCausalCompactHeadDim) / 1.6e6;
    int best         = 1;
    double best_cost = 0;
    for (int splits = 1; splits <= limit; ++splits) {
        const auto waves  = (items * splits + sms - 1) / sms;
        const double cost = double(waves) * item_us / splits +
                            (splits > 1 ? 2.0 * double(slice_bytes) * splits / 1.5e6 + 5.0 : 0.0);
        if (splits == 1 || cost < best_cost * 0.98) {
            best      = splits;
            best_cost = cost;
        }
    }
    return best;
}
} // namespace

Bf16KvCausalPlan select_bf16_kv_causal_plan(int heads, int width, int batch, ContextBucket bucket,
                                            int multiprocessor_count) {
    if (multiprocessor_count <= 0 || (heads != 24 && heads != 16 && heads != 32) || width < 1 ||
        batch < 1 || (batch > 1 && width > 16))
        throw std::invalid_argument("BF16 attention: invalid plan inputs");
    // The compact D128 profile (heads 32) admits buckets through M1; D256 stays at K256.
    ContextBucketRange{bucket}.validate(heads == 32 ? ContextBucket::M1 : ContextBucket::K256,
                                        "causal_softmax_attention");
    const int kv_heads = bf16_kv_heads(heads), group = heads / kv_heads;
    const auto ceil_div = [](int a, int b) { return (a + b - 1) / b; };
    const int visible   = int(context_bucket_tokens(bucket));
    if (heads == 32 && width >= kCompactPrefillMinWidth && batch == 1) {
        Bf16KvPartition partition;
        partition.capacity = compact_prefill_splits(width, visible, multiprocessor_count);
        return {Bf16KvInstance::Prefill256, partition, heads, width, batch, bucket};
    }
    if (width > kGroupedPrefillMaxWidth) {
        const auto instance =
            heads == 16 && width >= 1024 && width % 128 == 0 && visible - width >= 8192
                ? Bf16KvInstance::Tiled128
                : Bf16KvInstance::Tiled64;
        return {instance, {}, heads, width, batch, bucket};
    }
    const int rows              = width * group;
    const auto instance         = width == 1   ? Bf16KvInstance::GroupedDecode
                                  : rows <= 32 ? Bf16KvInstance::Grouped32
                                               : Bf16KvInstance::Grouped64;
    const auto description      = bf16_kv_instance_description(instance);
    const int tiles             = ceil_div(rows, description.query_rows);
    const int tiles_per_row     = kv_heads * tiles;
    const int independent_tiles = batch * tiles_per_row;
    const std::int64_t sms      = multiprocessor_count;
    // Small queries permit up to six CTAs per SM, with a half-SM-count split budget per
    // independent query tile. Wider prefill targets two CTAs per SM to limit partial traffic.
    const auto long_target = [&](int query_tiles) {
        const bool many_memory_tiles = description.query_rows == 32 && query_tiles >= 16;
        const auto budget            = width <= 128 / group && (many_memory_tiles || tiles > 1)
                                           ? std::clamp((sms / 2) * query_tiles, 2 * sms, 6 * sms)
                                           : 2 * sms;
        return causal_partition_target(budget, query_tiles);
    };
    Bf16KvPartition partition{1,
                              causal_partition_target(2 * sms, independent_tiles),
                              long_target(independent_tiles),
                              description.key_rows,
                              causal_partition_target(2 * sms, tiles_per_row),
                              long_target(tiles_per_row)};
    partition.capacity =
        std::max(partition.interval_capacity(1, std::min(visible, 32767), partition.normal_target),
                 partition.interval_capacity(32768, visible, partition.long_target));
    return {instance, partition, heads, width, batch, bucket};
}

std::size_t bf16_kv_workspace_bytes(int heads, int batch, int min_width, int max_width,
                                    ContextBucket bucket, int multiprocessor_count) {
    std::size_t maximum = 0;
    // Split prefill partials (compact profile, single row).
    if (heads == 32 && batch == 1)
        for (int width = std::max(min_width, kCompactPrefillMinWidth); width <= max_width;
             ++width) {
            const auto plan =
                select_bf16_kv_causal_plan(heads, width, batch, bucket, multiprocessor_count);
            if (plan.partition.capacity == 1) continue;
            WorkspaceLayoutBuilder layout;
            (void)allocate_causal_partials(layout, heads, width, plan.partition.capacity, batch,
                                           bf16_kv_head_dim(heads));
            maximum = std::max(maximum, layout.peak_bytes(1));
        }
    for (int width = min_width; width <= std::min(max_width, kGroupedPrefillMaxWidth); ++width) {
        const auto plan =
            select_bf16_kv_causal_plan(heads, width, batch, bucket, multiprocessor_count);
        if (plan.partition.capacity == 1) continue;
        WorkspaceLayoutBuilder layout;
        (void)allocate_causal_partials(layout, heads, width, plan.partition.capacity, batch,
                                       bf16_kv_head_dim(heads));
        maximum = std::max(maximum, layout.peak_bytes(1));
    }
    return maximum;
}

kv::PagedWriteInstance select_bf16_kv_write(int heads) {
    return heads == 4 ? kv::PagedWriteInstance::Copy128 : kv::PagedWriteInstance::Copy96;
}

int bf16_kv_heads(int query_heads) { return query_heads == 24 ? 4 : 2; }

int bf16_kv_head_dim(int query_heads) {
    return query_heads == 32 ? kCausalCompactHeadDim : kCausalHeadDim;
}

} // namespace ninfer::ops::detail
