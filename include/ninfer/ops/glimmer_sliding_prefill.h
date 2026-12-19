#pragma once

#include "core/arena.h"
#include "core/cyclic_kv_cache.h"
#include "core/device.h"
#include "core/tensor.h"

#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer::ops {

/**
 * Ragged causal sliding-window attention prefill with commit, D=128, (Hq,Hkv)=(32,2),
 * window = cyclic capacity = 2048 (Glimmer local layers).
 *
 * N packed query columns form S >= 1 segments [host_cu_seqlens[s], host_cu_seqlens[s+1]) of
 * positive length; cu_seqlens is the identical contiguous Device I32 [S+1]. q/out are contiguous
 * BF16 [128,32,N], k/v contiguous BF16 [128,2,N], positions contiguous Device I32 [N] with
 * positions[cu[s]+i] = L_s+i (L_s >= 0). cache selects one StateImage record per segment
 * (byte offsets Device I64 [S], K and V sharing one table); record s holds the committed keys
 * [max(0,L_s-2048), L_s) as BF16 K and FP16 V at slot p mod 2048. Records are distinct.
 *
 * Query at p sees the committed or new key at p_j iff 0 <= p-p_j < 2048 (new keys of its own
 * segment only); score = scale*dot(q,K), out = BF16(sum softmax(score)*V). After the attention the
 * last min(len_s,2048) new columns of every segment are committed to its record (K bit-exact,
 * V as FP16_RNE(BF16)); nothing else in the records changes.
 *
 * Chunk invariance: new V enters the value product as FP16_RNE(BF16), exactly as it is stored,
 * and keys are reduced in fixed absolute 64-position tiles in increasing order, so each output
 * column depends only on its query, its window's keys and values and the scale: splitting a
 * sequence into different prefill chunks or packing it with other segments gives bit-identical
 * results.
 *
 * Workspace: ragged_sliding_window_prefill_workspace_bytes(N). Not graph-capturable (the launch
 * grid follows host_cu_seqlens).
 */
void ragged_sliding_window_prefill_hkv2(const Tensor& q, const Tensor& k, const Tensor& v,
                                        const Tensor& positions, const Tensor& cu_seqlens,
                                        std::span<const std::int32_t> host_cu_seqlens, float scale,
                                        CyclicKVCacheLayerView cache, MemoryArena& workspace,
                                        Tensor& out, CudaExecutionView execution);

[[nodiscard]] std::size_t ragged_sliding_window_prefill_workspace_bytes(std::int32_t tokens);

} // namespace ninfer::ops
