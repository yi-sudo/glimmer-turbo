#pragma once

#include "core/arena.h"
#include "models/glimmer/execution/profile.h"
#include "core/device.h"
#include "ninfer/ops/projection_weights.h"

#include <functional>

namespace ninfer::models::glimmer::execution {

// Drafter (DFlash-2) MLP weights: fused gate/up.
struct DenseParameters {
    ops::SingleProjectionWeight gate_up;
    ops::SingleProjectionWeight down;
};

// Text MLP weights: unfused gate, up and down (no fused SwiGLU geometry for Glimmer).
struct TextDenseParameters {
    ops::SingleProjectionWeight gate, up, down;
};

[[nodiscard]] std::size_t dense_mlp_workspace_bytes(const TextDenseProfile& parameters,
                                                    std::int32_t first, std::int32_t last);

// Optional observer of the named intermediate tensors (debug dumps only).
using BranchObserver = std::function<void(const char* name, const Tensor& value)>;

// SwiGLU MLP of the text blocks: delta = down(silu(gate(h)) * up(h)); residual += norm(delta)
// where the post-feedforward norm (gain 1+w) is applied to the branch output BEFORE the add.
void dense_mlp(const Tensor& hidden, const TextDenseParameters& parameters,
               const Tensor& post_norm, float post_norm_eps, Tensor& residual,
               MemoryArena& workspace, CudaExecutionView execution,
               const BranchObserver& observe = {});

} // namespace ninfer::models::glimmer::execution
