#include "ninfer/ops/cyclic_kv_append.h"

#include "core/platform.h"
#include "ops/common/host/operands.h"
#include "ops/common/numeric/convert.cuh"
#include "ops/kv_cache/kernels/layout.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

constexpr int kHeadDim = 128;
constexpr int kKVHeads = 2;
constexpr int kThreads = 128;
constexpr char kOp[]   = "cyclic_kv_append_prefix_hkv2";
constexpr int kUnits   = kKVHeads * kHeadDim / 8; // one int4 (8 elements) per unit

template <int Capacity>
__global__ void cyclic_append_kernel(const __nv_bfloat16* __restrict__ k,
                                     const __nv_bfloat16* __restrict__ v,
                                     const std::int32_t* __restrict__ positions,
                                     const std::int32_t* __restrict__ counts,
                                     const std::int64_t* __restrict__ offsets,
                                     __nv_bfloat16* __restrict__ cache_k,
                                     __half* __restrict__ cache_v, int width, int padded) {
    const int unit  = static_cast<int>(blockIdx.x) * kThreads + threadIdx.x;
    const int token = unit / kUnits;
    const int local = unit % kUnits;
    const int batch = static_cast<int>(blockIdx.y);
    if (token >= width || token >= counts[batch]) return;
    const int head = local / (kHeadDim / 8);
    const int d    = (local % (kHeadDim / 8)) * 8;
    const std::int64_t src =
        d + std::int64_t(kHeadDim) * (head + kKVHeads * (token + std::int64_t(width) * batch));
    const int position     = positions[std::int64_t(width) * batch + token];
    const std::int64_t dst = detail::kv::cyclic_offset<kHeadDim, Capacity>(position, head, padded, d);
    auto* row_k            = cache_k + offsets[batch] / std::int64_t(sizeof(__nv_bfloat16));
    auto* row_v            = cache_v + offsets[batch] / std::int64_t(sizeof(__half));
    const int4 key         = *reinterpret_cast<const int4*>(&k[src]);
    const int4 value = common::bf16x8_bits_to_f16x8_bits(*reinterpret_cast<const int4*>(&v[src]));
    *reinterpret_cast<int4*>(&row_k[dst]) = key;
    *reinterpret_cast<int4*>(&row_v[dst]) = value;
}

void require(bool condition, const char* what) {
    if (!condition) throw std::invalid_argument(std::string(kOp) + ": " + what);
}

} // namespace

void cyclic_kv_append_prefix_hkv2(const Tensor& k, const Tensor& v, const Tensor& positions,
                                  const Tensor& counts, CyclicKVCacheLayerView cache,
                                  CudaExecutionView execution) {
    const auto device = execution.device();
    require(k.dtype == DType::BF16 && v.dtype == DType::BF16, "k/v must be BF16");
    require(positions.dtype == DType::I32 && counts.dtype == DType::I32,
            "positions/counts must be I32");
    const int tokens = k.ne[2], batch = k.ne[3];
    require(tokens >= 1 && batch >= 1, "T and B must be positive");
    common::operand::shape(k, {kHeadDim, kKVHeads, tokens, batch}, kOp, "k");
    common::operand::shape(v, {kHeadDim, kKVHeads, tokens, batch}, kOp, "v");
    common::operand::shape(positions, {tokens, batch, 1, 1}, kOp, "positions");
    common::operand::shape(counts, {batch, 1, 1, 1}, kOp, "counts");
    common::operand::contiguous_nonnull(k, kOp, "k", device);
    common::operand::contiguous_nonnull(v, kOp, "v", device);
    common::operand::contiguous_nonnull(positions, kOp, "positions", device);
    common::operand::contiguous_nonnull(counts, kOp, "counts", device);
    require(common::operand::aligned(k.data, 16) && common::operand::aligned(v.data, 16),
            "k/v must be 16-byte aligned");
    require(cache.storage == KvCacheStorage::BFloat16 && cache.num_kv_heads == kKVHeads &&
                cache.head_dim == kHeadDim &&
                (cache.capacity == 1024 || cache.capacity == 2048 || cache.capacity == 4096) &&
                cache.padded_capacity >= cache.capacity,
            "invalid cyclic cache");
    const auto padded = static_cast<std::int32_t>(cache.padded_capacity);
    common::operand::state_field(cache.k, DType::BF16, {kHeadDim, padded, kKVHeads}, 16, kOp,
                                 "cache K", device);
    common::operand::state_field(cache.v, DType::FP16, {kHeadDim, padded, kKVHeads}, 16, kOp,
                                 "cache V", device);
    require(cache.k.records.byte_offsets.ne[0] == batch &&
                cache.v.records.byte_offsets.data == cache.k.records.byte_offsets.data,
            "K/V records must share one offset table of B rows");
    const dim3 grid((tokens * kUnits + kThreads - 1) / kThreads, batch);
    const auto launch = [&]<int Capacity>() {
        cyclic_append_kernel<Capacity><<<grid, kThreads, 0, execution.stream()>>>(
            static_cast<const __nv_bfloat16*>(k.data), static_cast<const __nv_bfloat16*>(v.data),
            static_cast<const std::int32_t*>(positions.data),
            static_cast<const std::int32_t*>(counts.data),
            static_cast<const std::int64_t*>(cache.k.records.byte_offsets.data),
            common::operand::state_field_base<__nv_bfloat16>(cache.k),
            common::operand::state_field_base<__half>(cache.v), tokens, padded);
    };
    if (cache.capacity == 1024)
        launch.template operator()<1024>();
    else if (cache.capacity == 2048)
        launch.template operator()<2048>();
    else
        launch.template operator()<4096>();
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
