#pragma once

// Glimmer 1.5 vision-tower linear geometries (rtx5090 registrations). All entries are separate
// from the shared dispatch tables; the shared dispatchers only call the lookups declared here.
#include "ops/linear/bias/mxfp8/dispatch.h"
#include "ops/linear/bias/nvfp4_mul/dispatch.h"
#include "ops/linear/kernels/bf16/bf16_launch.h"

#include <optional>

namespace ninfer::ops::detail {

// MXFP8 linear_bias: q/k/v/proj (N1536 K1536) and fc2 (N1536 K8960). Weight-only (A16) routes;
// the A8 policy resolves to the same routes.
extern const Mxfp8BiasShape kMxfp8BiasGlimmerVisionN1536K1536;
extern const Mxfp8BiasShape kMxfp8BiasGlimmerVisionN1536K8960;
[[nodiscard]] const Mxfp8BiasShape* glimmer_vision_mxfp8_bias_shape(int rows, int k);

// NVFP4_MUL linear_bias: fc1 (N8960 K1536).
[[nodiscard]] std::optional<Nvfp4MulBiasRoute> glimmer_vision_nvfp4_mul_bias_route(int rows, int k,
                                                                                    int tokens);

// BF16 linear (no bias): patch embedding, adapter fc1/fc2, projection.
[[nodiscard]] Bf16Launch select_bf16_glimmer_vision_n1536_k1176(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_glimmer_vision_n4096_k6144(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_glimmer_vision_n6656_k4096(std::int32_t tokens);

} // namespace ninfer::ops::detail
