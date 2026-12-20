#pragma once
// Glimmer W4A4 MLP projections at prefill-chunk extents (more than 512 columns): the warp-specialised
// TMA A4 MMA (256-token x 128-row tiles, 3 stages, weight codes promoted to L2 in 128-byte lines).
// Every output is the same FP32 chain of MMAs over K as the generic A4 MMA, so the results are
// bit-identical to the generic route it replaces; only the activation-scale plane is written in the
// tiled-256 layout this kernel reads.
#include "ops/linear/projection/nvfp4/nvfp4_launch.cuh"

namespace ninfer::ops::detail::glimmer_a4_prefill {
inline constexpr std::int32_t kMinTokens = 513;

void gate_up(const Weight& weight, Tensor& out, Nvfp4A4Workspace scratch, int tokens,
             cudaStream_t stream); // [19968, 6656]
void down(const Weight& weight, Tensor& out, Nvfp4A4Workspace scratch, int tokens,
          cudaStream_t stream); // [6656, 19968]

constexpr Nvfp4A4Route gate_up_route() { return {gate_up, Nvfp4ScaleLayout::Tiled256}; }
constexpr Nvfp4A4Route down_route() { return {down, Nvfp4ScaleLayout::Tiled256}; }
} // namespace ninfer::ops::detail::glimmer_a4_prefill
