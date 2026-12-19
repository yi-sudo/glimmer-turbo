#include "models/glimmer/execution/dense_mlp.h"

#include "core/layout.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_swiglu.h"
#include "ninfer/ops/residual_add.h"
#include "ninfer/ops/rmsnorm.h"

#include <stdexcept>

namespace ninfer::models::glimmer::execution {

std::size_t dense_mlp_workspace_bytes(const DenseProfile& parameters, std::int32_t first,
                                      std::int32_t last) {
    if (first <= 0 || last < first) {
        throw std::invalid_argument("Dense MLP: invalid column interval");
    }
    const auto& gu   = parameters.gate_up;
    const auto& down = parameters.down;
    WorkspaceLayoutBuilder layout;
    (void)layout.alloc(DType::BF16, {gu.n / 2, last});
    {
        auto scope = layout.scope();
        (void)layout.alloc_bytes(ops::linear_swiglu_workspace_capacity_bytes(
            gu.qtype, gu.n, gu.k, parameters.gate_up.policy, first, last));
    }
    (void)layout.alloc(DType::BF16, {down.n, last}); // down-projection output
    (void)layout.alloc(DType::BF16, {down.n, last}); // post-feedforward norm output
    {
        auto scope = layout.scope();
        (void)layout.alloc_bytes(ops::linear_workspace_capacity_bytes(
            down.qtype, down.n, down.k, parameters.down.policy, first, last));
    }
    return layout.peak_bytes(1);
}

void dense_mlp(const Tensor& hidden, const DenseParameters& parameters, const Tensor& post_norm,
               float post_norm_eps, Tensor& residual, MemoryArena& workspace,
               CudaExecutionView execution) {
    auto scope         = workspace.scope();
    const auto columns = hidden.ne[1];
    const auto& gu     = parameters.gate_up.weight;
    const auto& down   = parameters.down.weight;
    Tensor activation  = workspace.alloc(DType::BF16, {gu.n / 2, columns});
    {
        auto call = workspace.scope();
        ops::linear_swiglu(hidden, gu, activation, parameters.gate_up.policy, workspace, execution);
    }
    Tensor delta      = workspace.alloc(DType::BF16, {down.n, columns});
    Tensor normalized = workspace.alloc(DType::BF16, {down.n, columns});
    {
        auto call = workspace.scope();
        ops::linear(activation, down, delta, parameters.down.policy, workspace, execution);
    }
    ops::rmsnorm(delta, post_norm, post_norm_eps, /*unit_offset=*/true, normalized, execution);
    ops::residual_add(normalized, residual, execution);
}

} // namespace ninfer::models::glimmer::execution
