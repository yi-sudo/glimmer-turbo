#include "models/glimmer/execution/attention.h"

#include "ninfer/ops/linear_split.h"
#include "ninfer/ops/rope.h"

#include <stdexcept>

namespace ninfer::models::glimmer::execution {
ops::OpGraphProfile CausalAttentionReadout::profile(ops::ContextBucket bucket, int sms) const {
    return ops::causal_softmax_attention_graph_profile(geometry, cache.storage, bucket, query.ne[3],
                                                       query.ne[2], sms, true,
                                                       valid_columns.data != nullptr);
}

void CausalAttentionReadout::execute(ops::ContextBucket bucket, MemoryArena& workspace,
                                     CudaExecutionView cuda) const {
    auto out = output;
    ops::causal_softmax_attention(query, key, value, positions, valid_columns, table_rows, geometry,
                                  scale, cache, bucket, workspace, out, cuda);
}

void CausalAttentionReadout::execute(ops::ContextBucket bucket, CudaExecutionView cuda) const {
    MemoryArena workspace(scratch);
    execute(bucket, workspace, cuda);
}

void CausalAttentionReadout::submit(MemoryArena& workspace, CudaExecutionView cuda,
                                    const CausalAttentionSubmit& submit) {
    // All bucket boundaries are page-aligned, so rounding to whole pages preserves the range.
    const auto pages   = static_cast<std::uint32_t>(cache.k_pages.records.page_offsets.ne[0]);
    const auto buckets = ops::ContextBucketRange::through(pages * kPagedKVPageSize);
    const auto bytes   = ops::causal_softmax_attention_workspace_capacity_bytes(
        geometry, cache.storage, buckets, query.ne[3], query.ne[2], query.ne[2],
        cuda.multiprocessor_count());
    auto scope = workspace.scope();
    scratch    = bytes ? workspace.alloc_bytes(bytes) : MemorySpan{nullptr, 0, cuda.device()};
    submit(*this);
}

std::size_t attention_projection_workspace_bytes(const AttentionProfile& parameters,
                                                 std::int32_t first, std::int32_t last) {
    return ops::linear_split_workspace_capacity_bytes(parameters.projection,
                                                      parameters.projection_rows, first, last);
}

void attention_projection(const Tensor& hidden, const AttentionParameters& parameters,
                          Tensor& query, Tensor& gate, Tensor& key, Tensor& value,
                          MemoryArena& workspace, CudaExecutionView execution) {
    std::array outputs{query, key, gate, value};
    ops::linear_split(hidden, parameters.projection, outputs, workspace, execution);
}

void text_rope(const Tensor& positions, std::uint32_t head_dim, float theta, Tensor& query,
               Tensor& key, CudaExecutionView execution) {
    ops::rope(positions, dimension(head_dim), theta, query, key, execution);
}

} // namespace ninfer::models::glimmer::execution
