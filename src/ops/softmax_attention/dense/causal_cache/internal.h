#pragma once

#include "core/device.h"
#include "core/paged_kv_cache.h"
#include "ninfer/ops/softmax_attention.h"
#include "ops/softmax_attention/kernels/causal/geometry.h"
#include "ops/softmax_attention/kernels/causal/operands.h"

#include <array>
#include <cstdint>

namespace ninfer::ops::detail {

inline constexpr float kCausalExpectedScale        = 0.0625f;
inline constexpr std::int32_t kCausalMaximumVerify = 16;
inline constexpr std::int32_t kCausalMaximumRows   = 65535;

using CausalSliceGraphWords = std::array<std::uint64_t, 7>;

struct CausalSlicePlan {
    int route, query_tile, visible, writer;
    std::uint64_t partition;
    int partial_slots;

    CausalSliceGraphWords graph_words(int heads, int width, int batch,
                                      int head_dim = kCausalHeadDim) const;
};

// D256 profiles: [256,24,4] and [256,16,2] with every cache codec and scale 1/sqrt(256).
// Compact profile: [128,32,2] with the BF16 cache and a caller-chosen finite positive scale.
void require_causal_geometry(AttentionHeadGeometry geometry, const char* op);
void require_causal_storage(AttentionHeadGeometry geometry, KvCacheStorage storage,
                            const char* op);
void require_causal_scale(AttentionHeadGeometry geometry, float scale, const char* op);
// Largest context bucket: M1 for the compact [128,32,2] BF16 profile (Glimmer global layers,
// contexts up to 1M), K256 for the D256 profiles.
ContextBucket causal_max_bucket(AttentionHeadGeometry geometry);
int causal_rows_per_launch(int batch, int width);
void validate_causal_batch_cache(const ConstPagedKVBatchLayerView& cache, std::int32_t kv_heads,
                                 const char* op, Device device,
                                 std::int32_t head_dim = kCausalHeadDim);
CausalSlicePlan causal_slice_plan(AttentionHeadGeometry g, KvCacheStorage storage,
                                  ContextBucket bucket, int rows, int width, int sms, bool append);

} // namespace ninfer::ops::detail
