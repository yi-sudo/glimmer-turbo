#pragma once

// Head-dimension-96 (H16) non-causal attention entry points, used by the Glimmer vision tower.
// They share noncausal_flash_kernel with the D64/D72 profiles; only the instance is new.
#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninfer::ops::detail {

// tiles == nullptr means one segment covering all tokens.
void launch_packed_attention_d96(const Tensor& q, const Tensor& k, const Tensor& v,
                                 const Tensor& cu_seqlens, Tensor* tiles, Tensor& out,
                                 cudaStream_t stream);

void launch_packed_attention_uniform_d96(const Tensor& q, const Tensor& k, const Tensor& v,
                                         std::int32_t segment_length, Tensor& out,
                                         cudaStream_t stream);

// Single-sequence form used by ops::softmax_attention.
void launch_plain_attention_d96(const Tensor& q, const Tensor& k, const Tensor& v, Tensor& out,
                                cudaStream_t stream);

} // namespace ninfer::ops::detail
