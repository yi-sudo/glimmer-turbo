#pragma once

#include "models/glimmer/execution/parameters.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_add.h"
#include "ninfer/ops/linear_swiglu.h"

#include <stdexcept>

namespace ninfer::models::glimmer::execution {

inline void project(const Tensor& input, const LinearParameters& p, Tensor& output,
                    MemoryArena& workspace, CudaExecutionView execution) {
    auto scope = workspace.scope();
    ops::linear(input, p.weight, output, p.policy, workspace, execution);
}

inline void project_add(const Tensor& input, const LinearParameters& p, Tensor& residual,
                        MemoryArena& workspace, CudaExecutionView execution) {
    auto scope = workspace.scope();
    ops::linear_add(input, p.weight, residual, p.policy, workspace, execution);
}

inline void project_swiglu(const Tensor& input, const LinearParameters& p, Tensor& output,
                           MemoryArena& workspace, CudaExecutionView execution) {
    auto scope = workspace.scope();
    ops::linear_swiglu(input, p.weight, output, p.policy, workspace, execution);
}

// Text output head: logits = softcap * tanh(output_multiplier * (hidden . W) / softcap).
// GLIMMER-TODO(M1b): fuse (or follow the projection with) the output_multiplier scale and the
// final_logit_softcapping tanh, and apply output_head_multiplier when the head is stored
// unscaled. Until then the projection is not usable for sampling, so refuse.
inline void project_output_head(const Tensor& input, const TextParameters& text,
                                const TextConfig& config, Tensor& output, MemoryArena& workspace,
                                CudaExecutionView execution) {
    (void)text;
    (void)config;
    (void)input;
    (void)output;
    (void)workspace;
    (void)execution;
    throw std::logic_error("glimmer: output head scale and logit softcap not implemented");
}

} // namespace ninfer::models::glimmer::execution
