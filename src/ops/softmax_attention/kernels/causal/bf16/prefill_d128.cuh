#pragma once

// Compact-profile (D128, 32 query heads / 2 KV heads) BF16-cache causal prefill.
//
// One CTA covers Br = Warps * WarpRows query rows of one query head. Each warp owns WarpRows rows
// (two m16 tiles at WarpRows = 32), so every K/V fragment read from shared memory feeds two MMAs,
// and each K/V tile staged from L2 serves Br rows. K/V tiles stream through a Stages-deep cp.async
// ring. Query tiles are aligned to absolute positions (multiples of Br), and the key range of a
// tile is cut into slices that depend only on that absolute tile, so every row is computed with the
// same arithmetic whatever chunk it arrives in. Split launches publish FP32 partials (numerator, log2
// maximum, sum) and a second pass merges the slices of each row in ascending order. Per row, keys
// are visited in ascending tiles of Bc; results are deterministic and independent of launch order.

#include "ops/kv_cache/kernels/layout.cuh"
#include "ops/softmax_attention/kernels/causal/bf16/schedule.cuh"
#include "ops/softmax_attention/kernels/causal/bf16/epilogue.cuh"
#include "ops/softmax_attention/kernels/causal/bf16/tile_io.cuh"
#include "ops/softmax_attention/kernels/causal/operands.h"
#include "ops/softmax_attention/kernels/softmax.cuh"
#include <math_constants.h>

namespace ninfer::ops::detail {

template <class Geometry, class Schedule>
inline constexpr int bf16_kv_prefill_shared_bytes =
    (Schedule::kQueryRows + 2 * Schedule::kStages * Schedule::kKeyRows) * Geometry::kHeadDim * 2;

// Slices of the absolute query tile that ends at key `tile_keys` (exclusive).
__device__ __forceinline__ int bf16_kv_prefill_slices(int tile_keys, int splits) {
    return tile_keys >= kBf16KvPrefillSplitMinKeys ? splits : 1;
}

// First key tile of slice `split` among `slices` for a query tile reaching `tiles` key tiles.
__device__ __forceinline__ int bf16_kv_prefill_split_begin(int tiles, int split, int slices) {
    return static_cast<int>(static_cast<long long>(tiles) * split / slices);
}

// Stage one [Bc, D] K or V tile of one KV head; keys past max_query_abs are zeroed so the unwritten
// cache tail never reaches the tensor cores.
template <int D, int Bc, int Threads, typename Element>
__device__ __forceinline__ void bf16_kv_prefill_stage(Element* dst, const Element* cache,
                                                      int kv_head, int k0, int max_query_abs,
                                                      std::int64_t record, int tid) {
    constexpr int VecPerRow = D / 8;
    const Element* block =
        cache + kv::record_offset<D, sizeof(Element)>(record, kv_head, k0 & kv::kPageMask, 0);
    const bool full = k0 + Bc - 1 <= max_query_abs;
#pragma unroll
    for (int chunk = tid; chunk < Bc * VecPerRow; chunk += Threads) {
        const int key = chunk / VecPerRow;
        const int d   = (chunk % VecPerRow) * 8;
        Element* p    = &dst[key * D + common::swizzle_xor_64(key, d)];
        if (full || k0 + key <= max_query_abs)
            common::cp_async<16, Cache::cg>(p, &block[key * D + d]);
        else
            common::store_vec(p, make_int4(0, 0, 0, 0));
    }
}

// grid = (query heads, ceil(width / Br) + 1 absolute query tiles, splits).
template <typename Geometry, class Schedule, typename Metadata, bool Split>
__launch_bounds__(Schedule::kThreads, 1) __global__
    void bf16_kv_prefill_mma_kernel(const __nv_bfloat16* __restrict__ q,
                                    const __nv_bfloat16* __restrict__ cache_k,
                                    const __half* __restrict__ cache_v, Metadata metadata,
                                    const std::int32_t* __restrict__ positions, float scale,
                                    __nv_bfloat16* __restrict__ out, std::int32_t width,
                                    CausalPartialView partial) {
    constexpr int D             = Geometry::kHeadDim;
    constexpr int Br            = Schedule::kQueryRows;
    constexpr int Bc            = Schedule::kKeyRows;
    constexpr int MT            = Schedule::kMTiles;
    constexpr int WarpRows      = Schedule::kWarpRows;
    constexpr int ST            = Schedule::kStages;
    constexpr int Threads       = Schedule::kThreads;
    constexpr int QKNt          = Bc / 8;
    constexpr int QKKs          = D / 16;
    constexpr int PVNt          = D / 8;
    constexpr int PVKs          = Bc / 16;
    constexpr unsigned FullMask = 0xffffffffu;
    static_assert(D == 128 && kPagedKVPageSize % Bc == 0);
    static_assert(bf16_kv_prefill_shared_bytes<Geometry, Schedule> <= 99 * 1024);

    extern __shared__ __align__(16) unsigned char bf16_prefill_smem[];
    auto* q_s = reinterpret_cast<__nv_bfloat16*>(bf16_prefill_smem); // [Br, D] swizzled
    auto* k_s = q_s + Br * D;                                         // ST x [Bc, D]
    auto* v_s = reinterpret_cast<__half*>(k_s + ST * Bc * D);         // ST x [Bc, D]

    const int q_head  = static_cast<int>(blockIdx.x);
    const int q_block = static_cast<int>(blockIdx.y);
    const int split   = static_cast<int>(blockIdx.z);
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int kv_head = q_head / Geometry::GroupSize;
    const int tokens  = metadata.valid_tokens(width);
    const int base_pos = tokens > 0 ? positions[0] : 0;
    // Shared-memory row 0 holds absolute position tile_abs, i.e. chunk row q0 (q0 <= 0 for the
    // first tile of a chunk that does not start on a tile boundary).
    const int tile_abs = (base_pos / Br + q_block) * Br;
    const int q0       = tile_abs - base_pos;

    if (q0 >= width) return;
    if (q0 >= tokens) {
        // Split launches leave padded rows to the merge pass.
        if (!Split) causal_zero_rows<Geometry>(out, q_head, q0, min(q0 + Br, width), tid, Threads);
        return;
    }
    const std::int64_t* block_table = metadata.block_table();
    const int row_lo                = max(q0, 0);
    const int max_query_abs         = base_pos + min(q0 + Br, tokens) - 1;
    int kb_begin = 0, kb_end = max_query_abs / Bc + 1;
    if constexpr (Split) {
        // Slice bounds depend on the absolute tile only; tiles past the last live row are skipped.
        const int tile_keys = tile_abs + Br;
        const int slices    = bf16_kv_prefill_slices(tile_keys, gridDim.z);
        if (split >= slices) return;
        kb_begin = bf16_kv_prefill_split_begin(tile_keys / Bc, split, slices);
        kb_end   = min(kb_end, bf16_kv_prefill_split_begin(tile_keys / Bc, split + 1, slices));
        if (kb_begin >= kb_end) return; // The merge skips empty slices.
    }

    const int gid       = lane >> 2;
    const int lid       = lane & 3;
    const int a_mat     = lane >> 3;
    const int a_rin     = lane & 7;
    const int a_rowoff  = a_rin + ((a_mat & 1) << 3);
    const int b_rin     = lane & 7;
    const int warp_row0 = warp * WarpRows;

    // Per-lane swizzled ldmatrix bases (see common::swizzle_xor_address).
    const unsigned q_lane_base = common::smem_addr(q_s) +
                                 static_cast<unsigned>((warp_row0 + a_rowoff) * (D * 2));
    const unsigned q_as        = static_cast<unsigned>((a_mat >> 1) << 4);
    const unsigned q_r         = static_cast<unsigned>(a_rin << 4);
    const unsigned k_lane_base = common::smem_addr(k_s) + static_cast<unsigned>(b_rin * (D * 2)) +
                                 static_cast<unsigned>(lane >> 4) * (8 * D * 2);
    const unsigned k_as        = static_cast<unsigned>(((lane >> 3) & 1) << 4);
    const unsigned k_r         = static_cast<unsigned>(b_rin << 4);
    const unsigned v_lane_base = common::smem_addr(v_s) +
                                 static_cast<unsigned>(((lane >> 3) & 1) * (8 * D * 2)) +
                                 static_cast<unsigned>(b_rin * (D * 2));
    const unsigned v_as        = static_cast<unsigned>((lane >> 4) << 4);
    const unsigned v_r         = static_cast<unsigned>(b_rin << 4);

    {
        constexpr int VecPerRow  = D / 8;
        constexpr int QRowStride = D * Geometry::QHeads;
        static_assert(QRowStride > 0);
#pragma unroll
        for (int chunk = tid; chunk < Br * VecPerRow; chunk += Threads) {
            const int row    = chunk / VecPerRow;
            const int d      = (chunk % VecPerRow) * 8;
            __nv_bfloat16* p = &q_s[row * D + common::swizzle_xor_64(row, d)];
            if (q0 + row >= 0 && q0 + row < tokens)
                common::cp_async<16, Cache::cg>(p,
                                                q + causal_q_index<Geometry>(q_head, d, q0 + row));
            else
                common::store_vec(p, make_int4(0, 0, 0, 0));
        }
    }

    float acc[MT][PVNt][4];
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int n = 0; n < PVNt; ++n)
            acc[m][n][0] = acc[m][n][1] = acc[m][n][2] = acc[m][n][3] = 0.0f;
    OnlineSoftmaxRow state[MT][2];

    // Scores stay raw; softmax_scale folds into exp2 as in the tiled kernel.
    const float scale_l2 = scale * common::kLog2E;
    const auto record_of = [&](int kb) { return block_table[(kb * Bc) >> kv::kPageShift]; };
    const auto load_tile = [&](int kb, int slot, std::int64_t record) {
        bf16_kv_prefill_stage<D, Bc, Threads>(k_s + slot * Bc * D, cache_k, kv_head, kb * Bc,
                                              max_query_abs, record, tid);
        bf16_kv_prefill_stage<D, Bc, Threads>(v_s + slot * Bc * D, cache_v, kv_head, kb * Bc,
                                              max_query_abs, record, tid);
    };

    // Prologue: Q joins the first K/V group; ST - 1 tiles in flight.
#pragma unroll
    for (int i = 0; i < ST - 1; ++i) {
        if (kb_begin + i < kb_end) load_tile(kb_begin + i, i, record_of(kb_begin + i));
        common::cp_commit();
    }
    std::int64_t next_record = kb_begin + ST - 1 < kb_end ? record_of(kb_begin + ST - 1) : 0;

    // Tiles before full_end are visible to every live row of the CTA (rows outside the chunk hold
    // zero queries and are never stored).
    const int full_end = min(kb_end, (base_pos + row_lo + 1) / Bc);

    const auto step = [&]<bool FullTile>(int kb) {
        const int i = kb - kb_begin;
        common::cp_wait<ST - 2>(); // tile kb landed (and Q with the first group)
        __syncthreads();           // ... for every thread; slot (i - 1) % ST is free again
        {
            const int ahead = kb + ST - 1;
            if (ahead < kb_end) {
                load_tile(ahead, (i + ST - 1) % ST, next_record);
                if (ahead + 1 < kb_end) next_record = record_of(ahead + 1);
            }
            common::cp_commit();
        }
        const unsigned slot = static_cast<unsigned>((i % ST) * Bc * D * 2);
        const int k0        = kb * Bc;

        // S = Q K^T for this warp's MT m-tiles; each K fragment feeds MT MMAs.
        float score[MT][QKNt][4];
#pragma unroll
        for (int m = 0; m < MT; ++m)
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt)
                score[m][nt][0] = score[m][nt][1] = score[m][nt][2] = score[m][nt][3] = 0.0f;
#pragma unroll
        for (int k = 0; k < QKKs; ++k) {
            const unsigned ck = static_cast<unsigned>(k << 5);
            unsigned af[MT][4];
            unsigned bf[QKNt][2];
#pragma unroll
            for (int m = 0; m < MT; ++m)
                common::ldmatrix_x4(af[m][0], af[m][1], af[m][2], af[m][3],
                                    common::swizzle_xor_address(
                                        q_lane_base + static_cast<unsigned>(m * 16 * D * 2), ck,
                                        q_as, q_r));
#pragma unroll
            for (int nt2 = 0; nt2 < QKNt; nt2 += 2)
                common::ldmatrix_x4(
                    bf[nt2][0], bf[nt2][1], bf[nt2 + 1][0], bf[nt2 + 1][1],
                    common::swizzle_xor_address(
                        k_lane_base + slot + static_cast<unsigned>(nt2 * (8 * D * 2)), ck, k_as,
                        k_r));
#pragma unroll
            for (int m = 0; m < MT; ++m)
#pragma unroll
                for (int nt = 0; nt < QKNt; ++nt)
                    common::mma_bf16(score[m][nt][0], score[m][nt][1], score[m][nt][2],
                                     score[m][nt][3], af[m][0], af[m][1], af[m][2], af[m][3],
                                     bf[nt][0], bf[nt][1]);
        }

        // Online softmax per row; P is repacked into the FP16 PV A-fragment layout.
        unsigned p_frag[MT][PVKs][4];
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int qrow0 = q0 + warp_row0 + m * 16 + gid;
            const int qrow1 = qrow0 + 8;
            const int qabs0 = qrow0 >= 0 && qrow0 < tokens ? base_pos + qrow0 : -1;
            const int qabs1 = qrow1 >= 0 && qrow1 < tokens ? base_pos + qrow1 : -1;
            float bm0 = -CUDART_INF_F, bm1 = -CUDART_INF_F;
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                auto& s = score[m][nt];
                if constexpr (!FullTile) {
                    const int key0 = k0 + nt * 8 + 2 * lid;
                    const int key1 = key0 + 1;
                    s[0]           = key0 <= qabs0 ? s[0] : -CUDART_INF_F;
                    s[1]           = key1 <= qabs0 ? s[1] : -CUDART_INF_F;
                    s[2]           = key0 <= qabs1 ? s[2] : -CUDART_INF_F;
                    s[3]           = key1 <= qabs1 ? s[3] : -CUDART_INF_F;
                }
                bm0 = fmaxf(bm0, fmaxf(s[0], s[1]));
                bm1 = fmaxf(bm1, fmaxf(s[2], s[3]));
            }
            bm0 = common::warp_max<4>(bm0, FullMask);
            bm1 = common::warp_max<4>(bm1, FullMask);
            // A split slice may hold no visible key for a row: keep the empty-row guard there.
            const float alpha0 = state[m][0].template update<!FullTile || Split>(bm0, scale_l2);
            const float alpha1 = state[m][1].template update<!FullTile || Split>(bm1, scale_l2);
            const float nm0    = state[m][0].scaled_maximum;
            const float nm1    = state[m][1].scaled_maximum;
            float bl0 = 0.0f, bl1 = 0.0f;
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                const auto& s = score[m][nt];
                float p00, p01, p10, p11;
                if constexpr (FullTile) {
                    p00 = common::exp2_approx(__fmaf_rn(s[0], scale_l2, -nm0));
                    p01 = common::exp2_approx(__fmaf_rn(s[1], scale_l2, -nm0));
                    p10 = common::exp2_approx(__fmaf_rn(s[2], scale_l2, -nm1));
                    p11 = common::exp2_approx(__fmaf_rn(s[3], scale_l2, -nm1));
                } else {
                    p00 = s[0] > -CUDART_INF_F
                              ? common::exp2_approx(__fmaf_rn(s[0], scale_l2, -nm0))
                              : 0.0f;
                    p01 = s[1] > -CUDART_INF_F
                              ? common::exp2_approx(__fmaf_rn(s[1], scale_l2, -nm0))
                              : 0.0f;
                    p10 = s[2] > -CUDART_INF_F
                              ? common::exp2_approx(__fmaf_rn(s[2], scale_l2, -nm1))
                              : 0.0f;
                    p11 = s[3] > -CUDART_INF_F
                              ? common::exp2_approx(__fmaf_rn(s[3], scale_l2, -nm1))
                              : 0.0f;
                }
                bl0 += p00 + p01;
                bl1 += p10 + p11;
                const int pk = nt >> 1;
                if ((nt & 1) == 0) {
                    p_frag[m][pk][0] = common::pack_f16x2(p00, p01);
                    p_frag[m][pk][1] = common::pack_f16x2(p10, p11);
                } else {
                    p_frag[m][pk][2] = common::pack_f16x2(p00, p01);
                    p_frag[m][pk][3] = common::pack_f16x2(p10, p11);
                }
            }
            state[m][0].accumulate(alpha0, bl0);
            state[m][1].accumulate(alpha1, bl1);
            // Skipping a multiply by exactly 1 is bit-exact; it also frees registers.
            if (__any_sync(FullMask, alpha0 != 1.0f || alpha1 != 1.0f))
#pragma unroll
            for (int n = 0; n < PVNt; ++n) {
                acc[m][n][0] *= alpha0;
                acc[m][n][1] *= alpha0;
                acc[m][n][2] *= alpha1;
                acc[m][n][3] *= alpha1;
            }
        }

        // O += P V; each transposed V fragment feeds MT pairs of MMAs.
#pragma unroll
        for (int k = 0; k < PVKs; ++k) {
#pragma unroll
            for (int n2 = 0; n2 < PVNt; n2 += 2) {
                unsigned vf[4];
                common::ldmatrix_x4_t(
                    vf[0], vf[1], vf[2], vf[3],
                    common::swizzle_xor_address(
                        v_lane_base + slot + static_cast<unsigned>(k * (16 * D * 2)),
                        static_cast<unsigned>(n2 << 4), v_as, v_r));
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    common::mma_f16(acc[m][n2][0], acc[m][n2][1], acc[m][n2][2], acc[m][n2][3],
                                    p_frag[m][k][0], p_frag[m][k][1], p_frag[m][k][2],
                                    p_frag[m][k][3], vf[0], vf[1]);
                    common::mma_f16(acc[m][n2 + 1][0], acc[m][n2 + 1][1], acc[m][n2 + 1][2],
                                    acc[m][n2 + 1][3], p_frag[m][k][0], p_frag[m][k][1],
                                    p_frag[m][k][2], p_frag[m][k][3], vf[2], vf[3]);
                }
            }
        }
    };
    for (int kb = kb_begin; kb < full_end; ++kb) step.template operator()<true>(kb);
    for (int kb = max(kb_begin, full_end); kb < kb_end; ++kb) step.template operator()<false>(kb);
    common::cp_wait<0>();

#pragma unroll
    for (int m = 0; m < MT; ++m) {
        state[m][0].finish();
        state[m][1].finish();
        const int qrow0 = q0 + warp_row0 + m * 16 + gid;
        const int qrow1 = qrow0 + 8;
#pragma unroll
        for (int n = 0; n < PVNt; ++n) {
            const int d0 = n * 8 + 2 * lid;
            if (qrow0 >= 0 && qrow0 < tokens)
                bf16_kv_store_pair<Geometry, Split>(partial, out, q_head, qrow0, d0, width, split,
                                                    acc[m][n][0], acc[m][n][1],
                                                    state[m][0].scaled_maximum, state[m][0].sum);
            if (qrow1 >= 0 && qrow1 < tokens)
                bf16_kv_store_pair<Geometry, Split>(partial, out, q_head, qrow1, d0, width, split,
                                                    acc[m][n][2], acc[m][n][3],
                                                    state[m][1].scaled_maximum, state[m][1].sum);
        }
    }
    if (!Split)
        causal_zero_rows<Geometry>(out, q_head, max(q0, tokens), min(q0 + Br, width), tid, Threads);
}

// One warp per (token, query head). The slices that the producer launch computed for the row's
// absolute query tile merge in ascending order; padded rows are zeroed.
template <typename Geometry, class Schedule, typename Metadata>
__launch_bounds__(128) __global__
    void bf16_kv_prefill_merge_kernel(const float* __restrict__ partial_acc,
                                      const float* __restrict__ partial_m,
                                      const float* __restrict__ partial_l, Metadata metadata,
                                      const std::int32_t* __restrict__ positions,
                                      std::int32_t width, std::int32_t splits,
                                      __nv_bfloat16* __restrict__ out) {
    constexpr int D = Geometry::kHeadDim;
    static_assert(D == 128);
    const int lane  = threadIdx.x & 31;
    const int index = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int token = index / Geometry::QHeads;
    const int head  = index - token * Geometry::QHeads;
    if (token >= width) return;
    const int d = lane * 4;
    auto* dst   = out + causal_q_index<Geometry>(head, d, token);
    const int tokens = metadata.valid_tokens(width);
    if (token >= tokens) {
        *reinterpret_cast<uint2*>(dst) = make_uint2(0u, 0u);
        return;
    }
    // Same slice bounds as the producer CTA of this row's absolute query tile.
    constexpr int Br     = Schedule::kQueryRows;
    constexpr int Bc     = Schedule::kKeyRows;
    const int base_pos   = positions[0];
    const int tile_abs   = (base_pos + token) / Br * Br;
    const int tiles      = (tile_abs + Br) / Bc;
    const int slices     = bf16_kv_prefill_slices(tile_abs + Br, splits);
    const int kb_end     = (base_pos + min(tile_abs + Br - base_pos, tokens) - 1) / Bc + 1;
    const auto live      = [&](int s) {
        return bf16_kv_prefill_split_begin(tiles, s, slices) <
               min(kb_end, bf16_kv_prefill_split_begin(tiles, s + 1, slices));
    };
    float maximum = -CUDART_INF_F;
    for (int s = 0; s < slices; ++s) {
        if (!live(s)) continue;
        const auto stat = causal_stat_index<Geometry>(head, token, s, width);
        if (partial_l[stat] > 0.0f) maximum = fmaxf(maximum, partial_m[stat]);
    }
    float4 numerator = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float total      = 0.0f;
    for (int s = 0; s < slices; ++s) {
        if (!live(s)) continue;
        const auto stat = causal_stat_index<Geometry>(head, token, s, width);
        const float l   = partial_l[stat];
        if (!(l > 0.0f)) continue;
        const float w  = common::exp2_approx(partial_m[stat] - maximum);
        const float4 a = *reinterpret_cast<const float4*>(
            partial_acc + causal_partial_index<Geometry>(head, d, token, s, width));
        total       = __fmaf_rn(l, w, total);
        numerator.x = __fmaf_rn(a.x, w, numerator.x);
        numerator.y = __fmaf_rn(a.y, w, numerator.y);
        numerator.z = __fmaf_rn(a.z, w, numerator.z);
        numerator.w = __fmaf_rn(a.w, w, numerator.w);
    }
    const float inv = total > 0.0f ? __frcp_rn(total) : 0.0f;
    *reinterpret_cast<uint2*>(dst) =
        make_uint2(common::pack_bf16x2(numerator.x * inv, numerator.y * inv),
                   common::pack_bf16x2(numerator.z * inv, numerator.w * inv));
}

} // namespace ninfer::ops::detail
