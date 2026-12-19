#pragma once

#include "core/device.h"
#include "models/glimmer/execution/parameters.h"
#include "ninfer/ops/softmax_attention.h"

#include <functional>

namespace ninfer::models::glimmer::execution {

struct CausalAttentionReadout;

using CausalAttentionSubmit = std::function<void(const CausalAttentionReadout&)>;

// Capture borrows the layer's operands and transient scratch on the execution stream.
struct CausalAttentionReadout {
    Tensor query, key, value, positions, valid_columns, table_rows, output;
    PagedKVBatchLayerView cache;
    ops::AttentionHeadGeometry geometry;
    float scale;
    MemorySpan scratch;

    [[nodiscard]] ops::OpGraphProfile profile(ops::ContextBucket, int sms) const;
    void execute(ops::ContextBucket, CudaExecutionView) const;
    void execute(ops::ContextBucket, MemoryArena&, CudaExecutionView) const;
    void submit(MemoryArena&, CudaExecutionView, const CausalAttentionSubmit&);
};

[[nodiscard]] std::size_t attention_projection_workspace_bytes(const AttentionProfile& parameters,
                                                               std::int32_t first,
                                                               std::int32_t last);
void attention_projection(const Tensor& hidden, const AttentionParameters& parameters,
                          Tensor& query, Tensor& gate, Tensor& key, Tensor& value,
                          MemoryArena& workspace, CudaExecutionView execution);

// RoPE of a sliding layer: split-half rotation over the full head_dim, 1-D positions.
// GLIMMER-TODO(M1b): unused until the sliding-window attention branch exists.
void text_rope(const Tensor& positions, std::uint32_t head_dim, float theta, Tensor& query,
               Tensor& key, CudaExecutionView execution);

} // namespace ninfer::models::glimmer::execution
