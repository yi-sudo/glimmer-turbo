#pragma once

#include "models/glimmer/execution/debug_dump.h"
#include "models/glimmer/execution/parameters.h"
#include "ninfer/ops/logit_softcap.h"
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

// Text output head: logits = softcap * tanh(output_multiplier * output_head_multiplier *
// (hidden . W) / softcap). The head projection rounds z = hidden.W once to BF16; the pre-scaled
// softcap then computes FP32(z) * multiplier (one FP32 rounding) and the tanh in FP32 and rounds
// the result once to BF16 (the official BF16 model rounds after each of *mult, /cap, tanh, *cap).
// Rows >= unpadded_vocab_size are the zero padding rows of the NVFP4 head (logit exactly 0); they
// are outside the sampling domain (public tokens <= unpadded_vocab_size, checked at load).
inline void project_output_head(const Tensor& input, const TextParameters& text,
                                const TextConfig& config, Tensor& output, MemoryArena& workspace,
                                CudaExecutionView execution) {
    project(input, text.output_head, output, workspace, execution);
    const auto columns = output.ne[1];
    const auto rows    = static_cast<std::int32_t>(config.unpadded_vocab_size);
    if (debug::enabled())
        debug::capture_logits_raw(output.slice(1, columns - 1, 1), rows, execution);
    const auto scale = static_cast<float>(double(config.output_multiplier) *
                                          double(config.output_head_multiplier));
    ops::logit_softcap(output, scale, config.final_logit_softcapping, output, execution);
    if (debug::enabled())
        debug::capture_logits_final(output.slice(1, columns - 1, 1), rows, execution);
}

} // namespace ninfer::models::glimmer::execution
