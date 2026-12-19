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



} // namespace ninfer::models::glimmer::execution
