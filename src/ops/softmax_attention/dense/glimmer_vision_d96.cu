#include "ops/softmax_attention/dense/glimmer_vision_d96.h"
#include "ops/softmax_attention/dense/packed/plan.h"
#include "ops/softmax_attention/kernels/noncausal/kernel.cuh"

namespace ninfer::ops::detail {
namespace {
// 64 query rows x 64 keys, 96 columns staged in 128-wide rows: (64 + 2*64) * 128 * 2 = 48 KiB.
constexpr int kRows = 64;
} // namespace

void launch_packed_attention_d96(const Tensor& q, const Tensor& k, const Tensor& v,
                                 const Tensor& cu_seqlens, Tensor* tiles, Tensor& out,
                                 cudaStream_t stream) {
    const int count = tiles ? tiles->ne[1] : q.ne[2] / kRows + (q.ne[2] % kRows != 0);
    if (tiles) {
        packed_attention_prepare_tiles_kernel<kRows><<<1, 256, 0, stream>>>(
            static_cast<const int*>(cu_seqlens.data), cu_seqlens.ne[0] - 1,
            static_cast<NoncausalAttentionTile*>(tiles->data), count, q.ne[2]);
        CUDA_CHECK(cudaGetLastError());
    }
    const auto* descriptors =
        tiles ? static_cast<const NoncausalAttentionTile*>(tiles->data) : nullptr;
    launch_flash<kRows, kRows, 128, 2, 96>(q, k, v, descriptors, 0, count, out, stream);
}

void launch_packed_attention_uniform_d96(const Tensor& q, const Tensor& k, const Tensor& v,
                                         std::int32_t segment_length, Tensor& out,
                                         cudaStream_t stream) {
    const int tiles = (q.ne[2] / segment_length) * ((segment_length + kRows - 1) / kRows);
    launch_flash<kRows, kRows, 128, 2, 96>(q, k, v, nullptr, segment_length, tiles, out, stream);
}

void launch_plain_attention_d96(const Tensor& q, const Tensor& k, const Tensor& v, Tensor& out,
                                cudaStream_t stream) {
    const int tokens = q.ne[2];
    launch_flash<kRows, kRows, 128, 2, 96>(q, k, v, nullptr, tokens,
                                           (tokens + kRows - 1) / kRows, out, stream);
}

} // namespace ninfer::ops::detail
