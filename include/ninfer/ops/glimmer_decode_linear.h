#pragma once

#include "core/device.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "ninfer/ops/linear.h"

#include <span>

namespace ninfer::ops {

/**
 * Glimmer target decode projections for 1..16 columns (single- and two-request decode and
 * DFlash-2 verification): fused forms of the separate ops::linear calls the text model makes.
 * Each function returns false, doing nothing, when its fused route does not apply (another
 * geometry, encoding or column count, or an A4-admitting policy at a column count where A4 would
 * run); the caller then issues the separate calls. When it returns true the outputs are
 * bit-identical to the separate A16 calls.
 *
 * glimmer_attention_projection: Y_i = decode(W_i) * X for the four NVFP4 [N_i,6656] weights of a
 * layer (query, key, gate, value) in one launch. X contiguous BF16 [6656,T]; outputs contiguous
 * BF16 [N_i,T], disjoint from X and from each other.
 *
 * glimmer_gate_up_silu: out = BF16(silu(BF16(decode(G) * X)) * BF16(decode(U) * X)) for the NVFP4
 * [19968,6656] gate and up weights, i.e. linear, linear, silu_mul in one launch.
 */
[[nodiscard]] bool glimmer_attention_projection(const Tensor& x, std::span<const Weight* const> weights,
                                                std::span<const LinearPolicy> policies,
                                                std::span<Tensor* const> outputs,
                                                CudaExecutionView execution);

[[nodiscard]] bool glimmer_gate_up_silu(const Tensor& x, const Weight& gate, LinearPolicy gate_policy,
                                        const Weight& up, LinearPolicy up_policy, Tensor& out,
                                        CudaExecutionView execution);

} // namespace ninfer::ops
