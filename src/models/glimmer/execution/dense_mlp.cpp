#include "models/glimmer/execution/dense_mlp.h"

#include "core/layout.h"
#include "ninfer/ops/glimmer_decode_linear.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/residual_add.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/silu_mul.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::models::glimmer::execution {

std::size_t dense_mlp_workspace_bytes(const TextDenseProfile& parameters, std::int32_t first,
                                      std::int32_t last) {
    if (first <= 0 || last < first) {
        throw std::invalid_argument("Dense MLP: invalid column interval");
    }
    const auto& gate = parameters.gate;
    const auto& up   = parameters.up;
    const auto& down = parameters.down;
    const auto linear_bytes = [&](const ops::LinearProfile& p) {
        return ops::linear_workspace_capacity_bytes(p.qtype, p.n, p.k, p.policy, first, last);
    };
    WorkspaceLayoutBuilder layout;
    (void)layout.alloc(DType::BF16, {gate.n, last}); // gate projection
    (void)layout.alloc(DType::BF16, {up.n, last});   // up projection
    (void)layout.alloc(DType::BF16, {gate.n, last}); // silu(gate) * up
    {
        auto scope = layout.scope();
        (void)layout.alloc_bytes(std::max(linear_bytes(gate), linear_bytes(up)));
    }
    (void)layout.alloc(DType::BF16, {down.n, last}); // down-projection output
    (void)layout.alloc(DType::BF16, {down.n, last}); // post-feedforward norm output
    {
        auto scope = layout.scope();
        (void)layout.alloc_bytes(linear_bytes(down));
    }
    return layout.peak_bytes(1);
}

void dense_mlp(const Tensor& hidden, const TextDenseParameters& parameters,
               const Tensor& post_norm, float post_norm_eps, Tensor& residual,
               MemoryArena& workspace, CudaExecutionView execution,
               const BranchObserver& observe) {
    auto scope         = workspace.scope();
    const auto columns = hidden.ne[1];
    const auto& down   = parameters.down.weight;
    const auto width   = parameters.gate.weight.n;
    Tensor gate        = workspace.alloc(DType::BF16, {width, columns});
    Tensor up          = workspace.alloc(DType::BF16, {width, columns});
    Tensor activation  = workspace.alloc(DType::BF16, {width, columns});
    // 3..16 columns on the A16 routes: gate, up and silu_mul in one launch (bit-identical to the
    // separate calls). The observer needs the separate gate/up tensors, so it keeps them.
    if (observe || !ops::glimmer_gate_up_silu(hidden, parameters.gate.weight, parameters.gate.policy,
                                              parameters.up.weight, parameters.up.policy,
                                              activation, execution)) {
        {
            auto call = workspace.scope();
            ops::linear(hidden, parameters.gate.weight, gate, parameters.gate.policy, workspace,
                        execution);
        }
        {
            auto call = workspace.scope();
            ops::linear(hidden, parameters.up.weight, up, parameters.up.policy, workspace,
                        execution);
        }
        ops::silu_mul(gate, up, activation, execution);
    }
    if (observe) {
        observe("mlp_gate", gate);
        observe("mlp_up", up);
        observe("mlp_act", activation);
    }
    Tensor delta      = workspace.alloc(DType::BF16, {down.n, columns});
    Tensor normalized = workspace.alloc(DType::BF16, {down.n, columns});
    {
        auto call = workspace.scope();
        ops::linear(activation, down, delta, parameters.down.policy, workspace, execution);
    }
    ops::rmsnorm(delta, post_norm, post_norm_eps, /*unit_offset=*/true, normalized, execution);
    if (observe) {
        observe("mlp_out_pre", delta);
        observe("mlp_out_post", normalized);
    }
    ops::residual_add(normalized, residual, execution);
}

} // namespace ninfer::models::glimmer::execution
