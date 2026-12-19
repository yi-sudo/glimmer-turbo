#include "ninfer/ops/glimmer_sliding_prefill.h"

#include "core/platform.h"
#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/mma.cuh"
#include "ops/common/cuda/pipeline.cuh"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/host/operands.h"
#include "ops/common/numeric/convert.cuh"
#include "ops/common/numeric/math.cuh"
#include "ops/kv_cache/kernels/layout.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

constexpr int kD          = 128;
constexpr int kHq         = 32;
constexpr int kHkv        = 2;
constexpr int kGroup      = kHq / kHkv;     // 16 query heads per KV head
constexpr int kWindow     = 2048;           // window == cyclic capacity
constexpr int kWarps      = 8;              // one query token (16 heads) per warp
constexpr int kTokens     = kWarps;         // query tokens per CTA
constexpr int kKeyBlock   = 64;             // absolute-aligned key tile
constexpr int kThreads    = kWarps * 32;
constexpr int kTileBytes  = kKeyBlock * kD * 2;
constexpr int kSmemBytes  = 2 * 2 * kTileBytes; // double-buffered K and V tiles (64 KiB)
constexpr char kOp[]      = "ragged_sliding_window_prefill_hkv2";

static_assert(kWarps * 16 == kTokens * kGroup);
static_assert(kTokens * kGroup * kD * 2 <= kSmemBytes);

__device__ __forceinline__ std::int64_t q_index(int head, int d, int token) {
    return d + std::int64_t(kD) * (head + std::int64_t(kHq) * token);
}

__device__ __forceinline__ std::int64_t kv_index(int head, int d, int token) {
    return d + std::int64_t(kD) * (head + std::int64_t(kHkv) * token);
}

// New V enters the value product exactly as the cyclic cache stores it.
__global__ void value_to_f16_kernel(const __nv_bfloat16* __restrict__ v, __half* __restrict__ out,
                                    std::int64_t vectors) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= vectors) return;
    const int4 bits = *reinterpret_cast<const int4*>(v + i * 8);
    *reinterpret_cast<int4*>(out + i * 8) = common::bf16x8_bits_to_f16x8_bits(bits);
}

__global__ void __launch_bounds__(kThreads, 1) ragged_sliding_prefill_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
    const __half* __restrict__ v16, const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ cu_seqlens, int segments,
    const std::int64_t* __restrict__ key_offsets, const std::int64_t* __restrict__ value_offsets,
    const __nv_bfloat16* __restrict__ cache_k, const __half* __restrict__ cache_v, int padded,
    float scale, __nv_bfloat16* __restrict__ out) {
    constexpr int RowBytes      = kD * static_cast<int>(sizeof(__half));
    constexpr int QKNt          = kKeyBlock / 8;
    constexpr int QKKs          = kD / 16;
    constexpr int PVNt          = kD / 8;
    constexpr int PVKs          = kKeyBlock / 16;
    constexpr float Log2E       = 1.4426950408889634074f;
    constexpr unsigned FullMask = 0xffffffffu;

    __shared__ int s_segment, s_tile;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kv   = static_cast<int>(blockIdx.y);
    if (tid == 0) {
        // Map the CTA to (segment, query tile): segments own ceil(len/kTokens) consecutive CTAs.
        int remaining = static_cast<int>(blockIdx.x), segment = 0;
        for (; segment < segments; ++segment) {
            const int tiles = (cu_seqlens[segment + 1] - cu_seqlens[segment] + kTokens - 1) / kTokens;
            if (remaining < tiles) break;
            remaining -= tiles;
        }
        s_segment = segment;
        s_tile    = remaining;
    }
    __syncthreads();
    const int segment = s_segment;
    if (segment >= segments) return;
    const int begin  = cu_seqlens[segment];
    const int length = cu_seqlens[segment + 1] - begin;
    const int first  = s_tile * kTokens;
    const int count  = min(kTokens, length - first);
    const int origin = positions[begin];        // L_s: first new position of the segment
    const int p0     = origin + first;          // first query position of the CTA
    const int key_lo = max(0, p0 - (kWindow - 1));
    const int key_hi = p0 + count - 1;
    const int tile_lo = key_lo / kKeyBlock, tile_hi = key_hi / kKeyBlock;
    const int tiles   = tile_hi - tile_lo + 1;

    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto* shared = reinterpret_cast<__nv_bfloat16*>(smem_raw);

    const auto* record_k = cache_k + key_offsets[segment] / 2;
    const auto* record_v = cache_v + value_offsets[segment] / 2;
    const std::int64_t head_tile = std::int64_t(kD) * padded * kv;

    // Stage Q: row r = token*16 + local head; warp w owns token w.
    for (int chunk = tid; chunk < kTokens * kGroup * (kD / 8); chunk += kThreads) {
        const int row   = chunk / (kD / 8);
        const int d     = (chunk - row * (kD / 8)) * 8;
        const int token = row / kGroup;
        const bool live = token < count;
        const auto* src = q + q_index(kv * kGroup + row % kGroup, d, live ? begin + first + token : 0);
        common::cp_async_zfill<16, Cache::cg>(&shared[row * kD + common::swizzle_xor_64(row, d)],
                                              src, live ? 16 : 0);
    }
    common::cp_commit();
    common::cp_wait<0>();
    __syncthreads();

    const int gid = lane >> 2;
    const int lid = lane & 3;
    const int a_mat    = lane >> 3;
    const int a_rin    = lane & 7;
    const int a_rowoff = a_rin + ((a_mat & 1) << 3);
    const int a_coloff = (a_mat >> 1) << 3;
    const int b_rin    = lane & 7;
    const int b_koff   = ((lane >> 3) & 1) << 3;
    const int warp_row0 = warp * 16;
    unsigned af_q[QKKs][4];
#pragma unroll
    for (int ks = 0; ks < QKKs; ++ks) {
        const int row = warp_row0 + a_rowoff;
        const int col = ks * 16 + a_coloff;
        common::ldmatrix_x4(af_q[ks][0], af_q[ks][1], af_q[ks][2], af_q[ks][3],
                            common::smem_addr(&shared[row * kD + common::swizzle_xor_64(row, col)]));
    }
    __syncthreads();

    const bool active  = warp < count;
    const int position = p0 + warp; // query position of this warp (all 16 rows)

    const auto stage = [&](int tile, int buffer) {
        auto* k_s       = shared + buffer * 2 * kKeyBlock * kD;
        auto* v_s       = reinterpret_cast<__half*>(k_s + kKeyBlock * kD);
        const int key0  = (tile_lo + tile) * kKeyBlock;
        for (int chunk = tid; chunk < kKeyBlock * (kD / 8); chunk += kThreads) {
            const int row  = chunk / (kD / 8);
            const int d    = (chunk - row * (kD / 8)) * 8;
            const int p    = key0 + row;
            const bool live = p >= key_lo && p <= key_hi;
            const void* src_k;
            const void* src_v;
            if (!live) {
                src_k = k;
                src_v = v16;
            } else if (p < origin) {
                const std::int64_t at = head_tile + d + std::int64_t(kD) * (p & (kWindow - 1));
                src_k = record_k + at;
                src_v = record_v + at;
            } else {
                const std::int64_t at = kv_index(kv, d, begin + (p - origin));
                src_k = k + at;
                src_v = v16 + at;
            }
            const int swz = row * kD + common::swizzle_xor_64(row, d);
            common::cp_async_zfill<16, Cache::cg>(&k_s[swz], src_k, live ? 16 : 0);
            common::cp_async_zfill<16, Cache::cg>(&v_s[swz], src_v, live ? 16 : 0);
        }
    };

    float acc[PVNt][4];
#pragma unroll
    for (int n = 0; n < PVNt; ++n)
#pragma unroll
        for (int item = 0; item < 4; ++item) acc[n][item] = 0.0f;
    float m0 = -CUDART_INF_F, m1 = -CUDART_INF_F, l0 = 0.0f, l1 = 0.0f;

    stage(0, 0);
    common::cp_commit();
    for (int t = 0; t < tiles; ++t) {
        common::cp_wait<0>();
        __syncthreads();
        if (t + 1 < tiles) {
            stage(t + 1, (t + 1) & 1);
            common::cp_commit();
        }
        const int key0 = (tile_lo + t) * kKeyBlock;
        // Warp-uniform skip of tiles outside this query's window: identical to a fully masked tile.
        if (!active || key0 > position || key0 + kKeyBlock - 1 < position - (kWindow - 1)) continue;
        const auto* k_s = shared + (t & 1) * 2 * kKeyBlock * kD;
        const auto* v_s = reinterpret_cast<const __half*>(k_s + kKeyBlock * kD);

        float score[QKNt][4];
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = 0.0f;
#pragma unroll
            for (int ks = 0; ks < QKKs; ++ks) {
                unsigned bf[2];
                const int brow = nt * 8 + b_rin;
                const int bcol = ks * 16 + b_koff;
                common::ldmatrix_x2(
                    bf[0], bf[1],
                    common::smem_addr(&k_s[brow * kD + common::swizzle_xor_64(brow, bcol)]));
                common::mma_bf16(score[nt][0], score[nt][1], score[nt][2], score[nt][3],
                                 af_q[ks][0], af_q[ks][1], af_q[ks][2], af_q[ks][3], bf[0], bf[1]);
            }
        }
        float block_m0 = -CUDART_INF_F, block_m1 = -CUDART_INF_F;
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            const int c0      = key0 + nt * 8 + 2 * lid;
            const bool vis0   = c0 <= position && c0 > position - kWindow;
            const bool vis1   = c0 + 1 <= position && c0 + 1 > position - kWindow;
            score[nt][0]      = vis0 ? score[nt][0] * scale : -CUDART_INF_F;
            score[nt][1]      = vis1 ? score[nt][1] * scale : -CUDART_INF_F;
            score[nt][2]      = vis0 ? score[nt][2] * scale : -CUDART_INF_F;
            score[nt][3]      = vis1 ? score[nt][3] * scale : -CUDART_INF_F;
            block_m0          = fmaxf(block_m0, fmaxf(score[nt][0], score[nt][1]));
            block_m1          = fmaxf(block_m1, fmaxf(score[nt][2], score[nt][3]));
        }
        block_m0 = common::warp_max<4>(block_m0, FullMask);
        block_m1 = common::warp_max<4>(block_m1, FullMask);
        const float next_m0 = fmaxf(m0, block_m0);
        const float next_m1 = fmaxf(m1, block_m1);
        const float alpha0 =
            m0 == -CUDART_INF_F ? 0.0f : common::exp2_approx((m0 - next_m0) * Log2E);
        const float alpha1 =
            m1 == -CUDART_INF_F ? 0.0f : common::exp2_approx((m1 - next_m1) * Log2E);

        unsigned p_frag[PVKs][4];
        float block_l0 = 0.0f, block_l1 = 0.0f;
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            const float p00 = score[nt][0] > -CUDART_INF_F
                                  ? common::exp2_approx((score[nt][0] - next_m0) * Log2E) : 0.0f;
            const float p01 = score[nt][1] > -CUDART_INF_F
                                  ? common::exp2_approx((score[nt][1] - next_m0) * Log2E) : 0.0f;
            const float p10 = score[nt][2] > -CUDART_INF_F
                                  ? common::exp2_approx((score[nt][2] - next_m1) * Log2E) : 0.0f;
            const float p11 = score[nt][3] > -CUDART_INF_F
                                  ? common::exp2_approx((score[nt][3] - next_m1) * Log2E) : 0.0f;
            block_l0 += p00 + p01;
            block_l1 += p10 + p11;
            const int pk = nt >> 1;
            if ((nt & 1) == 0) {
                p_frag[pk][0] = common::pack_f16x2(p00, p01);
                p_frag[pk][1] = common::pack_f16x2(p10, p11);
            } else {
                p_frag[pk][2] = common::pack_f16x2(p00, p01);
                p_frag[pk][3] = common::pack_f16x2(p10, p11);
            }
        }
        block_l0 = common::warp_sum<4>(block_l0, FullMask);
        block_l1 = common::warp_sum<4>(block_l1, FullMask);
        l0 = l0 * alpha0 + block_l0;
        l1 = l1 * alpha1 + block_l1;
        m0 = next_m0;
        m1 = next_m1;
#pragma unroll
        for (int n = 0; n < PVNt; ++n) {
            acc[n][0] *= alpha0;
            acc[n][1] *= alpha0;
            acc[n][2] *= alpha1;
            acc[n][3] *= alpha1;
        }

        const unsigned v_lane_base = common::smem_addr(v_s) +
                                     static_cast<unsigned>(((lane >> 3) & 1) * 8 * RowBytes) +
                                     static_cast<unsigned>(b_rin * RowBytes);
        const unsigned v_as = static_cast<unsigned>((lane >> 4) << 4);
        const unsigned v_r  = static_cast<unsigned>(b_rin << 4);
        constexpr int PVTilePairs = (PVNt + 1) / 2;
        constexpr int PVLoads     = PVKs * PVTilePairs;
        unsigned vf[2][4];
        common::ldmatrix_x4_t(vf[0][0], vf[0][1], vf[0][2], vf[0][3],
                              common::swizzle_xor_address(v_lane_base, 0u, v_as, v_r));
#pragma unroll
        for (int load = 0; load < PVLoads; ++load) {
            const int pk   = load / PVTilePairs;
            const int n2   = (load % PVTilePairs) * 2;
            const int cur  = load & 1;
            const int next = cur ^ 1;
            if (load + 1 < PVLoads) {
                const int next_pk = (load + 1) / PVTilePairs;
                const int next_n2 = ((load + 1) % PVTilePairs) * 2;
                common::ldmatrix_x4_t(
                    vf[next][0], vf[next][1], vf[next][2], vf[next][3],
                    common::swizzle_xor_address(
                        v_lane_base + static_cast<unsigned>(next_pk * 16 * RowBytes),
                        static_cast<unsigned>(next_n2 << 4), v_as, v_r));
            }
            common::mma_f16(acc[n2][0], acc[n2][1], acc[n2][2], acc[n2][3], p_frag[pk][0],
                            p_frag[pk][1], p_frag[pk][2], p_frag[pk][3], vf[cur][0], vf[cur][1]);
            common::mma_f16(acc[n2 + 1][0], acc[n2 + 1][1], acc[n2 + 1][2], acc[n2 + 1][3],
                            p_frag[pk][0], p_frag[pk][1], p_frag[pk][2], p_frag[pk][3],
                            vf[cur][2], vf[cur][3]);
        }
    }
    if (!active) return;
    const int token   = begin + first + warp;
    const float inv0  = l0 > 0.0f ? 1.0f / l0 : 0.0f;
    const float inv1  = l1 > 0.0f ? 1.0f / l1 : 0.0f;
    const int head0   = kv * kGroup + gid;
    const int head1   = head0 + 8;
#pragma unroll
    for (int n = 0; n < PVNt; ++n) {
        const int d = n * 8 + 2 * lid;
        common::store_vec(&out[q_index(head0, d, token)],
                          common::pack_bf16x2(acc[n][0] * inv0, acc[n][1] * inv0));
        common::store_vec(&out[q_index(head1, d, token)],
                          common::pack_bf16x2(acc[n][2] * inv1, acc[n][3] * inv1));
    }
}

// Commit the last min(len,2048) new columns of every segment (blockIdx.y) to its record.
__global__ void ragged_commit_kernel(const __nv_bfloat16* __restrict__ k,
                                     const __half* __restrict__ v16,
                                     const std::int32_t* __restrict__ positions,
                                     const std::int32_t* __restrict__ cu_seqlens,
                                     const std::int64_t* __restrict__ offsets,
                                     __nv_bfloat16* __restrict__ cache_k,
                                     __half* __restrict__ cache_v, int padded) {
    constexpr int Units = kHkv * kD / 8;
    const int segment   = static_cast<int>(blockIdx.y);
    const int begin     = cu_seqlens[segment];
    const int length    = cu_seqlens[segment + 1] - begin;
    const int start     = max(0, length - kWindow);
    const int unit      = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int i         = start + unit / Units;
    if (i >= length) return;
    const int local    = unit % Units;
    const int head     = local / (kD / 8);
    const int d        = (local % (kD / 8)) * 8;
    const int token    = begin + i;
    const auto src     = kv_index(head, d, token);
    const auto dst     = detail::kv::cyclic_offset<kD, kWindow>(positions[token], head, padded, d);
    auto* row_k        = cache_k + offsets[segment] / 2;
    auto* row_v        = cache_v + offsets[segment] / 2;
    *reinterpret_cast<int4*>(&row_k[dst]) = *reinterpret_cast<const int4*>(&k[src]);
    *reinterpret_cast<int4*>(&row_v[dst]) = *reinterpret_cast<const int4*>(&v16[src]);
}

void require(bool condition, const char* what) {
    if (!condition) throw std::invalid_argument(std::string(kOp) + ": " + what);
}

} // namespace

std::size_t ragged_sliding_window_prefill_workspace_bytes(std::int32_t tokens) {
    return (std::size_t(kD) * kHkv * std::size_t(tokens) * sizeof(__half) + 255) / 256 * 256 + 256;
}

void ragged_sliding_window_prefill_hkv2(const Tensor& q, const Tensor& k, const Tensor& v,
                                        const Tensor& positions, const Tensor& cu_seqlens,
                                        std::span<const std::int32_t> host_cu_seqlens, float scale,
                                        CyclicKVCacheLayerView cache, MemoryArena& workspace,
                                        Tensor& out, CudaExecutionView execution) {
    const auto device = execution.device();
    require(host_cu_seqlens.size() >= 2 && host_cu_seqlens.front() == 0, "invalid segments");
    const int segments = static_cast<int>(host_cu_seqlens.size() - 1);
    const int tokens   = host_cu_seqlens.back();
    int ctas           = 0;
    for (int s = 0; s < segments; ++s) {
        const int length = host_cu_seqlens[s + 1] - host_cu_seqlens[s];
        require(length > 0, "segments must be non-empty");
        ctas += (length + kTokens - 1) / kTokens;
    }
    require(q.dtype == DType::BF16 && k.dtype == DType::BF16 && v.dtype == DType::BF16 &&
                out.dtype == DType::BF16,
            "q/k/v/out must be BF16");
    require(std::isfinite(scale) && scale > 0.0f, "scale must be finite and positive");
    common::operand::shape(q, {kD, kHq, tokens, 1}, kOp, "q");
    common::operand::shape(out, {kD, kHq, tokens, 1}, kOp, "out");
    common::operand::shape(k, {kD, kHkv, tokens, 1}, kOp, "k");
    common::operand::shape(v, {kD, kHkv, tokens, 1}, kOp, "v");
    common::operand::shape(positions, {tokens, 1, 1, 1}, kOp, "positions");
    common::operand::shape(cu_seqlens, {segments + 1, 1, 1, 1}, kOp, "cu_seqlens");
    for (const Tensor* t : std::initializer_list<const Tensor*>{&q, &k, &v, &out}) {
        common::operand::contiguous_nonnull(*t, kOp, "operand", device);
        require(common::operand::aligned(t->data, 16), "q/k/v/out must be 16-byte aligned");
    }
    common::operand::contiguous_nonnull(positions, kOp, "positions", device);
    common::operand::contiguous_nonnull(cu_seqlens, kOp, "cu_seqlens", device);
    require(positions.dtype == DType::I32 && cu_seqlens.dtype == DType::I32,
            "positions/cu_seqlens must be I32");
    require(cache.storage == KvCacheStorage::BFloat16 && cache.num_kv_heads == kHkv &&
                cache.head_dim == kD && cache.capacity == kWindow &&
                cache.padded_capacity >= cache.capacity,
            "invalid cyclic cache");
    const auto padded = static_cast<std::int32_t>(cache.padded_capacity);
    common::operand::state_field(cache.k, DType::BF16, {kD, padded, kHkv}, 16, kOp, "cache K",
                                 device);
    common::operand::state_field(cache.v, DType::FP16, {kD, padded, kHkv}, 16, kOp, "cache V",
                                 device);
    require(cache.k.records.byte_offsets.ne[0] == segments &&
                cache.v.records.byte_offsets.data == cache.k.records.byte_offsets.data,
            "K/V records must share one offset table of S rows");

    auto scope        = workspace.scope();
    Tensor v16        = workspace.alloc(DType::FP16, {kD, kHkv, tokens});
    const auto stream = execution.stream();
    const std::int64_t vectors = std::int64_t(kD) * kHkv * tokens / 8;
    value_to_f16_kernel<<<static_cast<unsigned>((vectors + 255) / 256), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(v.data), static_cast<__half*>(v16.data), vectors);
    CUDA_CHECK(cudaGetLastError());

    static const bool configured = [] {
        CUDA_CHECK(cudaFuncSetAttribute(ragged_sliding_prefill_kernel,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes));
        return true;
    }();
    (void)configured;
    const auto* offsets = static_cast<const std::int64_t*>(cache.k.records.byte_offsets.data);
    ragged_sliding_prefill_kernel<<<dim3(ctas, kHkv), kThreads, kSmemBytes, stream>>>(
        static_cast<const __nv_bfloat16*>(q.data), static_cast<const __nv_bfloat16*>(k.data),
        static_cast<const __half*>(v16.data), static_cast<const std::int32_t*>(positions.data),
        static_cast<const std::int32_t*>(cu_seqlens.data), segments, offsets,
        static_cast<const std::int64_t*>(cache.v.records.byte_offsets.data),
        common::operand::state_field_base<const __nv_bfloat16>(cache.k),
        common::operand::state_field_base<const __half>(cache.v), padded, scale,
        static_cast<__nv_bfloat16*>(out.data));
    CUDA_CHECK(cudaGetLastError());

    int longest = 0;
    for (int s = 0; s < segments; ++s)
        longest = std::max(longest, std::min(kWindow, host_cu_seqlens[s + 1] - host_cu_seqlens[s]));
    constexpr int CommitThreads = 128;
    const int units             = longest * (kHkv * kD / 8);
    ragged_commit_kernel<<<dim3((units + CommitThreads - 1) / CommitThreads, segments),
                           CommitThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(k.data), static_cast<const __half*>(v16.data),
        static_cast<const std::int32_t*>(positions.data),
        static_cast<const std::int32_t*>(cu_seqlens.data), offsets,
        common::operand::state_field_base<__nv_bfloat16>(cache.k),
        common::operand::state_field_base<__half>(cache.v), padded);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
