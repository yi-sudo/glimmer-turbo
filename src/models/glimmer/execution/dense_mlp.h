#pragma once

#include "core/arena.h"
#include "models/glimmer/execution/profile.h"
#include "core/device.h"
#include "ninfer/ops/projection_weights.h"

namespace ninfer::models::glimmer::execution {

struct DenseParameters {
    ops::SingleProjectionWeight gate_up;
    ops::SingleProjectionWeight down;
};

[[nodiscard]] std::size_t dense_mlp_workspace_bytes(const DenseProfile& parameters,
                                                    std::int32_t first, std::int32_t last);

// SwiGLU MLP of the text blocks: delta = down(swiglu(hidden)); residual += norm(delta) where the
// post-feedforward norm (gain 1+w) is applied to the branch output BEFORE the residual add.
void dense_mlp(const Tensor& hidden, const DenseParameters& parameters, const Tensor& post_norm,
               float post_norm_eps, Tensor& residual, MemoryArena& workspace,
               CudaExecutionView execution);

} // namespace ninfer::models::glimmer::execution
