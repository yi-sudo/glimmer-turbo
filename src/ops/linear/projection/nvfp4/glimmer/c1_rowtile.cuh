#pragma once
// Glimmer W4A16 NVFP4 routes for 1..16 columns (single-request and two-request decode / DFlash-2
// verification of the target model). A variant of the sliced-K MMA (nvfp4_a16_sliced_k_mma.cuh)
// in which one CTA owns RowTiles 16-row tiles instead of one: the activation slice a warp stages
// per K step is reused by every row tile, so L2->SM activation traffic per weight byte drops by
// RowTiles, and the cp.async pipeline may be deeper (Stages).
//
// With KWarps == 8 the K partition (each warp a 64-wide slice of a 512-wide stage), the per-warp
// MMA chain and the cross-warp reduction order are those of the generic sliced-K kernel, so each
// output is bit-identical to it.
//
// A CTA reads its row tiles from a Source:
//   SingleSource   one weight (plain projection);
//   GroupedSource  up to four weights that share the input (q/k/gate/v of a layer) in one launch,
//                  the grid's row blocks concatenated in segment order;
//   SwiGluSource   gate and up weights: the first half of the row tiles are gate rows, the second
//                  half the same rows of up; the epilogue writes silu(bf16(gate)) * bf16(up), the
//                  arithmetic of the separate linear, linear, silu_mul sequence.
#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/mma.cuh"
#include "ops/common/cuda/pipeline.cuh"
#include "ops/common/host/launch.h"
#include "ops/common/numeric/math.cuh"
#include "ops/common/quant/nvfp4.cuh"
#include "ops/linear/kernels/nvfp4/nvfp4_launch.h"
#include "ops/linear/kernels/nvfp4/nvfp4_operands.h"

#include "core/device.h"

#include <cuda_bf16.h>

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail::glimmer_c1 {

template <int RowTiles, int KWarps, int TileTokens, int Stages, int MinBlocksPerSm = 1>
struct RowTileSchedule {
    static_assert(RowTiles >= 1 && RowTiles <= 8);
    static_assert(KWarps == 4 || KWarps == 8);
    static_assert(TileTokens == 8 || TileTokens == 16);
    static_assert(Stages >= 2 && Stages <= 4);
    static constexpr int kRowTiles       = RowTiles;
    static constexpr int kKWarps         = KWarps;
    static constexpr int kBlockTokens    = TileTokens;
    static constexpr int kTokenMmas      = TileTokens / 8;
    static constexpr int kStages         = Stages;
    static constexpr int kMinBlocksPerSm = MinBlocksPerSm;
    static constexpr int kThreads        = KWarps * 32;
    static constexpr int kTileKPerWarp   = 64;
    static constexpr int kBlockK         = KWarps * kTileKPerWarp;
    static constexpr int kBlockRows      = 16 * RowTiles;
    static constexpr int kCodeBytes      = kBlockRows * (kBlockK / 2);
    static constexpr int kScaleBytes     = kBlockRows * (kBlockK / 16);
    static constexpr int kActBytes       = KWarps * TileTokens * kTileKPerWarp * 2;
    static constexpr int kStageBytes     = kCodeBytes + kScaleBytes + kActBytes;
    static constexpr int kStagingBytes   = Stages * kStageBytes;
    static constexpr int kPartialBytes   = KWarps * RowTiles * kTokenMmas * 32 * 16;
    static constexpr int kSharedBytes =
        kStagingBytes > kPartialBytes ? kStagingBytes : kPartialBytes;
    static constexpr bool kFits = kSharedBytes <= 99 * 1024;
};

// Per-CTA view a Source resolves once: weight planes of the two row halves (equal unless SwiGLU)
// and the first weight row of the CTA.
struct CtaWeights {
    const std::uint8_t* codes[2];
    const std::uint8_t* scales[2];
    int weight_row0;
    int segment;
};

struct SingleSource {
    static constexpr bool kSwiGlu = false;
    const std::uint8_t* codes;
    const std::uint8_t* scales;
    float alpha;
    __nv_bfloat16* out;
    int rows;

    template <int Rows>
    __device__ __forceinline__ CtaWeights cta(int block) const {
        return {{codes, codes}, {scales, scales}, block * Rows, 0};
    }
    __device__ __forceinline__ void store(const CtaWeights& c, int row, int token, float v) const {
        out[static_cast<std::int64_t>(token) * rows + row] = __float2bfloat16_rn(v * alpha);
    }
};

template <int Segments>
struct GroupedSource {
    static constexpr bool kSwiGlu = false;
    const std::uint8_t* codes[Segments];
    const std::uint8_t* scales[Segments];
    float alpha[Segments];
    __nv_bfloat16* out[Segments];
    int rows[Segments];
    int block_end[Segments]; // exclusive prefix of row blocks

    template <int Rows>
    __device__ __forceinline__ CtaWeights cta(int block) const {
        int s = 0, first = 0;
#pragma unroll
        for (int i = 0; i + 1 < Segments; ++i)
            if (block >= block_end[i]) s = i + 1, first = block_end[i];
        const std::uint8_t* c = codes[0];
        const std::uint8_t* q = scales[0];
#pragma unroll
        for (int i = 1; i < Segments; ++i)
            if (s == i) c = codes[i], q = scales[i];
        return {{c, c}, {q, q}, (block - first) * Rows, s};
    }
    __device__ __forceinline__ void store(const CtaWeights& c, int row, int token, float v) const {
        __nv_bfloat16* o = out[0];
        int n            = rows[0];
        float a          = alpha[0];
#pragma unroll
        for (int i = 1; i < Segments; ++i)
            if (c.segment == i) o = out[i], n = rows[i], a = alpha[i];
        o[static_cast<std::int64_t>(token) * n + row] = __float2bfloat16_rn(v * a);
    }
};

struct SwiGluSource {
    static constexpr bool kSwiGlu = true;
    const std::uint8_t* gate_codes;
    const std::uint8_t* gate_scales;
    const std::uint8_t* up_codes;
    const std::uint8_t* up_scales;
    float gate_alpha, up_alpha;
    __nv_bfloat16* out;
    int rows; // intermediate width

    template <int Rows>
    __device__ __forceinline__ CtaWeights cta(int block) const {
        return {{gate_codes, up_codes}, {gate_scales, up_scales}, block * (Rows / 2), 0};
    }
    __device__ __forceinline__ void store_pair(int row, int token, float gate, float up) const {
        // Round each projection to BF16 as the separate linear outputs are, then silu_mul's
        // FP32 product and one rounding.
        const float g = __bfloat162float(__float2bfloat16_rn(gate * gate_alpha));
        const float u = __bfloat162float(__float2bfloat16_rn(up * up_alpha));
        out[static_cast<std::int64_t>(token) * rows + row] =
            __float2bfloat16_rn(common::silu(g) * u);
    }
};

template <class S, int K, class Source>
__global__ __launch_bounds__(S::kThreads, S::kMinBlocksPerSm) void rowtile_kernel(
    const __nv_bfloat16* __restrict__ x, int tokens, Source source) {
    static_assert(K % S::kBlockK == 0 && S::kFits);
    static_assert(!Source::kSwiGlu || S::kRowTiles % 2 == 0);
    constexpr int kGroups      = K / S::kBlockK;
    constexpr int kTileK       = S::kTileKPerWarp;
    constexpr int kWarps       = S::kKWarps;
    constexpr int kRows        = S::kBlockRows;
    constexpr int kBlockK      = S::kBlockK;
    constexpr int kTokens      = S::kBlockTokens;
    constexpr int kTokenMmas   = S::kTokenMmas;
    constexpr int kRowTiles    = S::kRowTiles;
    constexpr int kHalfRows    = Source::kSwiGlu ? kRows / 2 : kRows;
    constexpr int kCodeChunks  = kBlockK / 32; // 16-byte chunks per row and stage
    constexpr int kCodeSwizzle = kCodeChunks < 8 ? kCodeChunks - 1 : 7;

    extern __shared__ __align__(16) unsigned char shared_raw[];
    auto* code_base  = shared_raw;                              // [S][rows][BK/2]
    auto* scale_base = shared_raw + S::kStages * S::kCodeBytes; // [S][rows][BK/16]
    auto* act_base =
        reinterpret_cast<__nv_bfloat16*>(scale_base + S::kStages * S::kScaleBytes);
    const auto code_at = [&](int stage, int row) {
        return code_base + (stage * kRows + row) * (kBlockK / 2);
    };
    const auto scale_at = [&](int stage, int row) {
        return scale_base + (stage * kRows + row) * (kBlockK / 16);
    };
    const auto act_at = [&](int stage, int warp) {
        return act_base + (stage * kWarps + warp) * (kTokens * kTileK);
    };

    const int tid         = static_cast<int>(threadIdx.x);
    const int warp        = tid >> 5;
    const int lane        = tid & 31;
    const int gid         = lane >> 2;
    const int lid         = lane & 3;
    const CtaWeights cta  = source.template cta<kRows>(static_cast<int>(blockIdx.x));
    const int token_begin = static_cast<int>(blockIdx.y) * kTokens;
    const int live        = min(kTokens, tokens - token_begin);

    const auto stage_load = [&](int stage, int group_k0) {
        // Weight codes: rows x (BK/2) bytes as 16-byte chunks, XOR-swizzled within a row.
#pragma unroll
        for (int item = tid; item < kRows * kCodeChunks; item += S::kThreads) {
            const int row   = item / kCodeChunks;
            const int chunk = item - row * kCodeChunks;
            const int half  = row >= kHalfRows;
            const int wrow  = cta.weight_row0 + row - half * kHalfRows;
            common::cp_async<16, Cache::cg>(code_at(stage, row) + (chunk ^ (row & kCodeSwizzle)) * 16,
                                            cta.codes[half] + static_cast<std::int64_t>(wrow) * (K / 2) +
                                                group_k0 / 2 + chunk * 16);
        }
        // Scales: four consecutive K16 groups of a row are 4 contiguous bytes.
#pragma unroll
        for (int item = tid; item < kRows * (kBlockK / 64); item += S::kThreads) {
            const int row  = item / (kBlockK / 64);
            const int tile = item - row * (kBlockK / 64);
            const int half = row >= kHalfRows;
            const int wrow = cta.weight_row0 + row - half * kHalfRows;
            common::cp_async<4>(scale_at(stage, row) + tile * 4,
                                cta.scales[half] +
                                    common::nvfp4_scale_byte_offset(wrow, group_k0 / 16 + tile * 4, K));
        }
        // Activations: each warp stages its own 64-wide K slice for every token of the tile.
        constexpr int kItems = kTokens * (kTileK / 8);
#pragma unroll
        for (int item = lane; item < kItems; item += 32) {
            const int token = item / (kTileK / 8);
            const int k8    = item - token * (kTileK / 8);
            const int src   = token < live ? token : 0;
            common::cp_async_zfill<16, Cache::ca>(
                act_at(stage, warp) + token * kTileK + common::swizzle_xor_64(token, k8 * 8),
                x + static_cast<std::int64_t>(token_begin + src) * K + group_k0 + warp * kTileK +
                    k8 * 8,
                token < live ? 16 : 0);
        }
    };

    const int b_row                     = lane & 7;
    const int b_k_offset                = ((lane >> 3) & 1) << 3;
    const int warp_k0                   = warp * kTileK;
    float acc[kRowTiles][kTokenMmas][4] = {};

#pragma unroll
    for (int stage = 0; stage < S::kStages; ++stage) {
        if (stage < kGroups) {
            stage_load(stage, stage * kBlockK);
            common::cp_commit();
        }
    }
#pragma unroll 1
    for (int group = 0; group < kGroups; ++group) {
        const int stage = group % S::kStages;
        if (group + S::kStages - 1 < kGroups)
            common::cp_wait<S::kStages - 1>();
        else
            common::cp_wait<0>();
        __syncthreads();
#pragma unroll
        for (int k_step = 0; k_step < kTileK / 16; ++k_step) {
            unsigned b[kTokenMmas][2];
#pragma unroll
            for (int tm = 0; tm < kTokenMmas; ++tm) {
                const int row = tm * 8 + b_row;
                common::ldmatrix_x2(
                    b[tm][0], b[tm][1],
                    common::smem_addr(act_at(stage, warp) + row * kTileK +
                                      common::swizzle_xor_64(row, k_step * 16 + b_k_offset)));
            }
            const int byte = (warp_k0 + k_step * 16) / 2;
#pragma unroll
            for (int rt = 0; rt < kRowTiles; ++rt) {
                const auto load = [&](int row) {
                    const int offset = ((byte / 16) ^ (row & kCodeSwizzle)) * 16 + (byte & 15);
                    return common::load_vec<uint2>(code_at(stage, row) + offset);
                };
                const int r_lo = rt * 16 + gid;
                const auto lo  = load(r_lo);
                const auto hi  = load(r_lo + 8);
                unsigned sl    = scale_at(stage, r_lo)[(warp_k0 + k_step * 16) / 16];
                unsigned sh    = scale_at(stage, r_lo + 8)[(warp_k0 + k_step * 16) / 16];
                sl             = common::fp8_e4m3x2_to_bf16x2_bits(sl | (sl << 8));
                sh             = common::fp8_e4m3x2_to_bf16x2_bits(sh | (sh << 8));
                const unsigned a0 = common::nvfp4_pair_bf16_scaled((lo.x >> (lid * 8)) & 255, sl);
                const unsigned a2 = common::nvfp4_pair_bf16_scaled((lo.y >> (lid * 8)) & 255, sl);
                const unsigned a1 = common::nvfp4_pair_bf16_scaled((hi.x >> (lid * 8)) & 255, sh);
                const unsigned a3 = common::nvfp4_pair_bf16_scaled((hi.y >> (lid * 8)) & 255, sh);
#pragma unroll
                for (int tm = 0; tm < kTokenMmas; ++tm)
                    common::mma_bf16(acc[rt][tm][0], acc[rt][tm][1], acc[rt][tm][2],
                                     acc[rt][tm][3], a0, a1, a2, a3, b[tm][0], b[tm][1]);
            }
        }
        __syncthreads();
        const int next = group + S::kStages;
        if (next < kGroups) {
            stage_load(stage, next * kBlockK);
            common::cp_commit();
        }
    }

    // Cross-warp reduction. The staging buffers are dead (the last iteration ended in a barrier).
    auto* partial = reinterpret_cast<float4*>(shared_raw);
#pragma unroll
    for (int rt = 0; rt < kRowTiles; ++rt)
#pragma unroll
        for (int tm = 0; tm < kTokenMmas; ++tm)
            partial[((warp * kRowTiles + rt) * kTokenMmas + tm) * 32 + lane] =
                make_float4(acc[rt][tm][0], acc[rt][tm][1], acc[rt][tm][2], acc[rt][tm][3]);
    __syncthreads();

    // Same association as the generic sliced-K reduction: (w0 + w1) + (w2 + w3) + ...
    const auto reduce = [&](int rt, int tm) {
        const auto at = [&](int w) {
            return partial[((w * kRowTiles + rt) * kTokenMmas + tm) * 32 + lane];
        };
        float4 sum = at(0);
        {
            const float4 p = at(1);
            sum.x += p.x, sum.y += p.y, sum.z += p.z, sum.w += p.w;
        }
#pragma unroll
        for (int w = 2; w < kWarps; w += 2) {
            const float4 p = at(w), q = at(w + 1);
            sum.x += p.x + q.x;
            sum.y += p.y + q.y;
            sum.z += p.z + q.z;
            sum.w += p.w + q.w;
        }
        return sum;
    };
    constexpr int kOutTiles = Source::kSwiGlu ? kRowTiles / 2 : kRowTiles;
    for (int item = warp; item < kOutTiles * kTokenMmas; item += kWarps) {
        const int rt          = item / kTokenMmas;
        const int tm          = item - rt * kTokenMmas;
        const int local_token = tm * 8 + 2 * lid;
        const int token0      = token_begin + local_token;
        const int row_a       = cta.weight_row0 + rt * 16 + gid;
        const int row_b       = row_a + 8;
        const float4 sum      = reduce(rt, tm);
        if constexpr (Source::kSwiGlu) {
            const float4 up = reduce(rt + kRowTiles / 2, tm);
            if (local_token < live) {
                source.store_pair(row_a, token0, sum.x, up.x);
                source.store_pair(row_b, token0, sum.z, up.z);
            }
            if (local_token + 1 < live) {
                source.store_pair(row_a, token0 + 1, sum.y, up.y);
                source.store_pair(row_b, token0 + 1, sum.w, up.w);
            }
        } else {
            if (local_token < live) {
                source.store(cta, row_a, token0, sum.x);
                source.store(cta, row_b, token0, sum.z);
            }
            if (local_token + 1 < live) {
                source.store(cta, row_a, token0 + 1, sum.y);
                source.store(cta, row_b, token0 + 1, sum.w);
            }
        }
    }
}

template <class S, int K, class Source>
void launch_rowtile(const __nv_bfloat16* x, int tokens, int blocks, const Source& source,
                    cudaStream_t stream) {
    if (tokens <= 0 || blocks <= 0)
        throw std::invalid_argument("Glimmer row-tile NVFP4 route: empty launch");
    constexpr auto kernel           = rowtile_kernel<S, K, Source>;
    static const cudaError_t status = cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, S::kSharedBytes);
    CUDA_CHECK(status);
    const dim3 grid(blocks, common::div_up(tokens, S::kBlockTokens));
    kernel<<<grid, S::kThreads, S::kSharedBytes, stream>>>(x, tokens, source);
    CUDA_CHECK(cudaGetLastError());
}

inline SingleSource single_source(const Weight& w, Tensor& y) {
    return {static_cast<const std::uint8_t*>(w.qdata), static_cast<const std::uint8_t*>(w.scales),
            1.0f / w.weight_scale, static_cast<__nv_bfloat16*>(y.data), w.n};
}

// Plain projection route (registered in the Glimmer shape files).
template <class Geometry, class S>
void linear(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t stream) {
    if (w.k != Geometry::kInputRows || w.n % S::kBlockRows)
        throw std::invalid_argument("Glimmer row-tile NVFP4 route: shape mismatch");
    launch_rowtile<S, Geometry::kInputRows>(static_cast<const __nv_bfloat16*>(x.data), x.ne[1],
                                            w.n / S::kBlockRows, single_source(w, y), stream);
}
} // namespace ninfer::ops::detail::glimmer_c1
