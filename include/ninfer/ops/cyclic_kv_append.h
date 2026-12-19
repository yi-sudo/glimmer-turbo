#pragma once

#include "core/cyclic_kv_cache.h"
#include "core/device.h"
#include "core/tensor.h"

namespace ninfer::ops {

/**
 * Append device-selected BF16 prefixes to StateImage cyclic storage, D=128 and Hkv=2.
 *
 * Same mathematical contract as the cyclic kv_cache_append_prefix overload (which admits Hkv=8
 * only): k/v are contiguous 16-byte-aligned BF16 [128,2,T,B], positions is contiguous device I32
 * [T,B] and counts is contiguous device I32 [B] with 0 <= counts[b] <= T. For row b and
 * i < counts[b], K is stored bit-for-bit and V as FP16_RNE(BF16) at slot positions[i,b] mod
 * capacity of the record selected by the device I64 byte offset cache.k.records.byte_offsets[b].
 * Fields are dense [128,padded_capacity,2]; capacity is 1024, 2048 or 4096. A zero count reads
 * nothing for its row. The caller guarantees that the live interval of the row ends right before
 * positions[0,b] and counts[b] <= capacity, so no two live writes share a slot.
 *
 * Temporary home (Glimmer port, M1b): to be folded into kv_cache_append_prefix once its cyclic
 * overload admits Hkv=2 (see notes/k1-requests.md).
 */
void cyclic_kv_append_prefix_hkv2(const Tensor& k, const Tensor& v, const Tensor& positions,
                                  const Tensor& counts, CyclicKVCacheLayerView cache,
                                  CudaExecutionView execution);

} // namespace ninfer::ops
