#pragma once
#include "ops/common/cuda/pipeline.cuh"

#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/mma.cuh"
#include "ops/common/host/launch.h"
#include "ops/common/numeric/math.h"
#include "ops/common/quant/fp8.cuh"
#include "ops/common/quant/nvfp4.cuh"

// W4A16 NVFP4 MMA for medium token counts (tens to a few hundred columns).
//
// Each CTA computes a BlockRows x BlockTokens output tile over one contiguous K range. A
// multi-stage cp.async pipeline keeps several K tiles of codes, scales and activations in
// flight. Weight fragments are widened from the staged codes either directly into MMA registers
// or, with ExpandWeights, once per CTA into a shared BF16 tile read back with ldmatrix.
// With Splits > 1 the K range of a tile is divided among the CTAs of one thread-block cluster;
// their FP32 partial tiles are summed through distributed shared memory in rank order
// 0..Splits-1, so the result is deterministic and a column never mixes with another column.
//
// NVFP4 codes multiplied by their raw E4M3 G16 scales are exactly representable in BF16. The
// matrix coefficient is applied to the complete FP32 reduction. Activations remain the
// represented public BF16 inputs.

#include "ops/linear/common/epilogue.cuh"
#include "ops/linear/common/output.cuh"
#include "ops/linear/kernels/nvfp4/nvfp4_operands.h"
#include "ops/linear/kernels/nvfp4/nvfp4_schedule.cuh"

#include <cooperative_groups.h>
#include <cuda_bf16.h>

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {

template <int BlockRows, int BlockTokens, int WarpsRows, int WarpsTokens, int Stages, int Splits,
          int MinBlocksPerSm = 1, int BlockK = 64, bool ExpandWeights = false,
          bool RotateK = false>
struct Nvfp4A16SplitMmaSchedule {
    static constexpr int kStaticK        = 0;
    static constexpr int kBlockRows      = BlockRows;
    static constexpr int kBlockTokens    = BlockTokens;
    static constexpr int kBlockK         = BlockK;
    static constexpr int kWarpsRows      = WarpsRows;
    static constexpr int kWarpsTokens    = WarpsTokens;
    static constexpr int kStages         = Stages;
    static constexpr int kSplits         = Splits;
    static constexpr int kMinBlocksPerSm = MinBlocksPerSm;
    static constexpr bool kExpandWeights = ExpandWeights;
    // Start each row tile at a different K tile so concurrent CTAs do not all read the same
    // activation lines at once (the reduction order of a row then depends on its tile only).
    static constexpr bool kRotateK = RotateK;
    static constexpr int kWarps          = WarpsRows * WarpsTokens;
    static constexpr int kThreads        = kWarps * 32;
    static constexpr int kWarpRows       = BlockRows / WarpsRows;
    static constexpr int kWarpTokens     = BlockTokens / WarpsTokens;
    static constexpr int kMmaRows        = kWarpRows / 16;
    static constexpr int kMmaTokens      = kWarpTokens / 8;
    static constexpr int kKSteps         = BlockK / 16;
    // A stage holds each row's G16 scales as one 32-bit word per K64 (four E4M3 bytes).
    static constexpr int kKScaleTiles     = BlockK / 64;
    static constexpr int kCodeRowBytes    = BlockK / 2;
    static constexpr int kCodeStageBytes  = BlockRows * kCodeRowBytes;
    static constexpr int kScaleStageBytes = BlockRows * kKScaleTiles * 4;
    static constexpr int kActStageBytes   = BlockTokens * BlockK * 2;
    static constexpr int kStageBytes      = kCodeStageBytes + kScaleStageBytes + kActStageBytes;
    static constexpr int kExpandedBytes   = ExpandWeights ? BlockRows * BlockK * 2 : 0;
    static constexpr int kPipelineBytes   = Stages * kStageBytes + kExpandedBytes;
    static constexpr int kReduceBytes     = Splits > 1 ? BlockRows * BlockTokens * 4 : 0;
    static constexpr int kSharedBytes =
        kPipelineBytes > kReduceBytes ? kPipelineBytes : kReduceBytes;

    static_assert(BlockK == 64 || BlockK == 128);
    static_assert(BlockRows == 16 || BlockRows == 32 || BlockRows == 64 || BlockRows % 128 == 0);
    static_assert(BlockRows % WarpsRows == 0 && kWarpRows % 16 == 0);
    static_assert(BlockTokens % WarpsTokens == 0 && kWarpTokens % 16 == 0);
    static_assert(Stages >= 2 && Stages <= 6);
    static_assert(Splits >= 1 && Splits <= 8);
    static_assert(kThreads <= 1024 && kSharedBytes <= 99 * 1024);
};

template <class Schedule, bool FullTokens, class Output, class Epilogue, class RowPolicy>
__global__ __launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm) void
    nvfp4_a16_split_mma_kernel(const __nv_bfloat16* __restrict__ x,
                               const std::uint8_t* __restrict__ weight_codes,
                               const std::uint8_t* __restrict__ weight_scales, float alpha,
                               Output output, Epilogue epilogue, RowPolicy row_policy, int rows,
                               int input_rows, int token_offset, int count) {
    constexpr int BM        = Schedule::kBlockRows;
    constexpr int BN        = Schedule::kBlockTokens;
    constexpr int BK        = Schedule::kBlockK;
    constexpr int WM        = Schedule::kWarpRows;
    constexpr int WN        = Schedule::kWarpTokens;
    constexpr int MT        = Schedule::kMmaRows;
    constexpr int NT        = Schedule::kMmaTokens;
    constexpr int S         = Schedule::kSplits;
    constexpr int STAGES    = Schedule::kStages;
    constexpr int THREADS   = Schedule::kThreads;
    constexpr int ROW_BYTES = Schedule::kCodeRowBytes;
    constexpr int KSCALE    = Schedule::kKScaleTiles;
    const int K             = Schedule::kStaticK ? Schedule::kStaticK : input_rows;
    const int tokens        = token_offset + count;
    const int M             = rows;

    extern __shared__ __align__(16) unsigned char shared_raw[];
    const auto codes_at = [&](int stage) { return shared_raw + stage * Schedule::kStageBytes; };
    const auto scales_at = [&](int stage) {
        return shared_raw + stage * Schedule::kStageBytes + Schedule::kCodeStageBytes;
    };
    const auto acts_at = [&](int stage) {
        return reinterpret_cast<__nv_bfloat16*>(shared_raw + stage * Schedule::kStageBytes +
                                                Schedule::kCodeStageBytes +
                                                Schedule::kScaleStageBytes);
    };
    auto* expanded =
        reinterpret_cast<__nv_bfloat16*>(shared_raw + STAGES * Schedule::kStageBytes);

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp / Schedule::kWarpsTokens;
    const int wn   = warp - wm * Schedule::kWarpsTokens;
    const int gid  = lane >> 2;
    const int lid  = lane & 3;

    const int rank        = S > 1 ? static_cast<int>(blockIdx.x) : 0;
    const int row_begin   = static_cast<int>(blockIdx.y) * (BM / (RowPolicy::kPaired ? 2 : 1));
    const int token_begin = token_offset + static_cast<int>(blockIdx.z) * BN;

    const int k_tiles  = K / BK;
    const int kt_begin = rank * k_tiles / S;
    const int kt_end   = (rank + 1) * k_tiles / S;
    const int n_tiles  = kt_end - kt_begin;
    const int rotation = Schedule::kRotateK ? static_cast<int>(blockIdx.y) % n_tiles : 0;
    const auto tile_of = [&](int i) {
        const int j = i + rotation;
        return kt_begin + (j >= n_tiles ? j - n_tiles : j);
    };

    // Code rows are swizzled in 16-byte chunks so that the four rows read by one quarter of a
    // warp land on distinct banks.
    const auto code_chunk = [](int row, int chunk) {
        if constexpr (ROW_BYTES == 64) return chunk ^ ((row >> 1) & 1) * 2;
        return chunk;
    };

    const auto load_stage = [&](int stage, int k_tile) {
        const int k0 = k_tile * BK;
        auto* codes  = codes_at(stage);
        for (int item = tid; item < BM * (ROW_BYTES / 16); item += THREADS) {
            const int row = item / (ROW_BYTES / 16), chunk = item % (ROW_BYTES / 16);
            const int parent = row_policy.weight_row(row_begin, row, M);
            common::cp_async<16, Cache::cg>(
                codes + row * ROW_BYTES + code_chunk(row, chunk) * 16,
                weight_codes + static_cast<std::int64_t>(parent) * (K / 2) + k0 / 2 + chunk * 16);
        }
        auto* scales = scales_at(stage);
        for (int item = tid; item < BM * KSCALE; item += THREADS) {
            const int row = item / KSCALE, part = item % KSCALE;
            const int parent = row_policy.weight_row(row_begin, row, M);
            common::cp_async<4>(scales + item * 4,
                                weight_scales + common::nvfp4_scale_byte_offset(
                                                    parent, k0 / 16 + part * 4, K));
        }
        auto* acts = acts_at(stage);
        for (int item = tid; item < BN * (BK / 8); item += THREADS) {
            const int local_token = item / (BK / 8);
            const int kk          = (item % (BK / 8)) * 8;
            const int token       = token_begin + local_token;
            auto* destination = acts + local_token * BK + common::swizzle_xor_64(local_token, kk);
            if constexpr (FullTokens) {
                common::cp_async<16, Cache::cg>(destination,
                                                x + static_cast<std::int64_t>(token) * K + k0 + kk);
            } else {
                const bool valid = token < tokens;
                common::cp_async_zfill<16, Cache::cg>(
                    destination, x + static_cast<std::int64_t>(valid ? token : 0) * K + k0 + kk,
                    valid ? 16 : 0);
            }
        }
    };

    // Byte offset of a row's first staged scale word.
    const auto scale_offset = [](int local_row) { return local_row * KSCALE * 4; };
    // Code byte offset of an eight-byte K16 group of a row.
    const auto code_offset = [&](int row, int k_step) {
        const int byte = k_step * 8;
        return row * ROW_BYTES + code_chunk(row, byte >> 4) * 16 + (byte & 15);
    };

    float acc[MT][NT][4] = {};

#pragma unroll
    for (int stage = 0; stage < STAGES - 1; ++stage) {
        if (stage < n_tiles) load_stage(stage, tile_of(stage));
        common::cp_commit();
    }

    int scale_offsets[MT][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        scale_offsets[mt][0] = scale_offset(wm * WM + mt * 16 + gid);
        scale_offsets[mt][1] = scale_offset(wm * WM + mt * 16 + gid + 8);
    }

    const int b_token = (lane & 7) + ((lane >> 4) << 3);
    const int b_col   = ((lane >> 3) & 1) << 3;
    const int a_row   = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col   = (lane >> 4) << 3;

#pragma unroll 1
    for (int i = 0; i < n_tiles; ++i) {
        common::cp_wait<STAGES - 2>();
        __syncthreads();
        {
            const int next = i + STAGES - 1;
            if (next < n_tiles) load_stage(next % STAGES, tile_of(next));
            common::cp_commit();
        }
        const int stage    = i % STAGES;
        const auto* codes  = codes_at(stage);
        const auto* scales = scales_at(stage);
        const auto* acts   = acts_at(stage);

        if constexpr (Schedule::kExpandWeights) {
            // Widen the staged tile once: each item is one row's K16 group (eight code bytes).
            for (int item = tid; item < BM * (BK / 16); item += THREADS) {
                const int row = item / (BK / 16), k_step = item % (BK / 16);
                const uint2 packed = common::load_vec<uint2>(codes + code_offset(row, k_step));
                const unsigned s = scales[scale_offset(row) + k_step];
                const unsigned sf = common::fp8_e4m3x2_to_bf16x2_bits(s | (s << 8));
                uint4 lo, hi;
                lo.x = common::nvfp4_pair_bf16_scaled(packed.x & 255u, sf);
                lo.y = common::nvfp4_pair_bf16_scaled((packed.x >> 8) & 255u, sf);
                lo.z = common::nvfp4_pair_bf16_scaled((packed.x >> 16) & 255u, sf);
                lo.w = common::nvfp4_pair_bf16_scaled(packed.x >> 24, sf);
                hi.x = common::nvfp4_pair_bf16_scaled(packed.y & 255u, sf);
                hi.y = common::nvfp4_pair_bf16_scaled((packed.y >> 8) & 255u, sf);
                hi.z = common::nvfp4_pair_bf16_scaled((packed.y >> 16) & 255u, sf);
                hi.w = common::nvfp4_pair_bf16_scaled(packed.y >> 24, sf);
                const int col = k_step * 16;
                common::store_vec(expanded + row * BK + common::swizzle_xor_64(row, col), lo);
                common::store_vec(expanded + row * BK + common::swizzle_xor_64(row, col + 8), hi);
            }
            __syncthreads();
        }

        unsigned scale_words[MT][2][KSCALE];
        if constexpr (!Schedule::kExpandWeights) {
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int part = 0; part < KSCALE; ++part)
                        scale_words[mt][h][part] = common::load_vec<unsigned>(
                            scales + scale_offsets[mt][h] + part * 4);
        }

#pragma unroll
        for (int k_step = 0; k_step < BK / 16; ++k_step) {
            unsigned a[MT][4];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int row = wm * WM + mt * 16;
                if constexpr (Schedule::kExpandWeights) {
                    const int r = row + a_row, c = k_step * 16 + a_col;
                    common::ldmatrix_x4(
                        a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                        common::smem_addr(expanded + r * BK + common::swizzle_xor_64(r, c)));
                } else {
                    const uint2 lo = common::load_vec<uint2>(codes + code_offset(row + gid, k_step));
                    const uint2 hi =
                        common::load_vec<uint2>(codes + code_offset(row + gid + 8, k_step));
                    const int part    = k_step >> 2;
                    const int shift_s = (k_step & 3) * 8;
                    const unsigned s0 = (scale_words[mt][0][part] >> shift_s) & 255u;
                    const unsigned s1 = (scale_words[mt][1][part] >> shift_s) & 255u;
                    const unsigned sf0 = common::fp8_e4m3x2_to_bf16x2_bits(s0 | (s0 << 8));
                    const unsigned sf1 = common::fp8_e4m3x2_to_bf16x2_bits(s1 | (s1 << 8));
                    const int shift    = lid * 8;
                    a[mt][0] = common::nvfp4_pair_bf16_scaled((lo.x >> shift) & 255u, sf0);
                    a[mt][1] = common::nvfp4_pair_bf16_scaled((hi.x >> shift) & 255u, sf1);
                    a[mt][2] = common::nvfp4_pair_bf16_scaled((lo.y >> shift) & 255u, sf0);
                    a[mt][3] = common::nvfp4_pair_bf16_scaled((hi.y >> shift) & 255u, sf1);
                }
            }
#pragma unroll
            for (int nt = 0; nt < NT; nt += 2) {
                const int token = wn * WN + nt * 8 + b_token;
                const int col   = k_step * 16 + b_col;
                unsigned b0, b1, b2, b3;
                common::ldmatrix_x4(
                    b0, b1, b2, b3,
                    common::smem_addr(acts + token * BK + common::swizzle_xor_64(token, col)));
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    common::mma_bf16(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2],
                                     acc[mt][nt][3], a[mt][0], a[mt][1], a[mt][2], a[mt][3], b0,
                                     b1);
                    common::mma_bf16(acc[mt][nt + 1][0], acc[mt][nt + 1][1],
                                     acc[mt][nt + 1][2], acc[mt][nt + 1][3], a[mt][0], a[mt][1],
                                     a[mt][2], a[mt][3], b2, b3);
                }
            }
        }
    }
    common::cp_wait<0>();

    const auto destination =
        linear_output_tile<BM / (RowPolicy::kPaired ? 2 : 1)>(output, row_begin);
    constexpr bool kCollective = requires {
        epilogue.template finish_tile<Schedule, FullTokens>(destination, shared_raw, acc, row_begin,
                                                            token_begin, M, tokens);
    };
    static_assert(kCollective || !RowPolicy::kPaired, "paired rows require a collective epilogue");

    // The epilogue and output are parameters so that collective epilogues (no apply, no scalar
    // store) never instantiate this path.
    const auto store = [&](int mt, int nt, auto v, const auto& ep, const auto& dst) {
        const int row0   = row_begin + wm * WM + mt * 16 + gid;
        const int row1   = row0 + 8;
        const int token0 = token_begin + wn * WN + nt * 8 + 2 * lid;
        if (FullTokens || token0 < tokens) {
            dst.store(row0, token0, ep.apply(row0, token0, v.x * alpha));
            dst.store(row1, token0, ep.apply(row1, token0, v.z * alpha));
        }
        if (FullTokens || token0 + 1 < tokens) {
            dst.store(row0, token0 + 1, ep.apply(row0, token0 + 1, v.y * alpha));
            dst.store(row1, token0 + 1, ep.apply(row1, token0 + 1, v.w * alpha));
        }
    };

    if constexpr (S > 1) {
        namespace cg = cooperative_groups;
        auto cluster = cg::this_cluster();
        // The pipeline buffers are no longer read once every warp has left the main loop.
        __syncthreads();
        auto* partial = reinterpret_cast<float4*>(shared_raw);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int nt = 0; nt < NT; ++nt)
                partial[(mt * NT + nt) * THREADS + tid] =
                    make_float4(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3]);
        cluster.sync();
        // Partials are summed in rank order 0..S-1. A collective epilogue needs the whole tile in
        // one CTA (rank 0); otherwise rank r finishes the fragments with (mt * NT + nt) % S == r.
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                if (kCollective ? rank != 0 : (mt * NT + nt) % S != rank) continue;
                float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
                for (int source = 0; source < S; ++source) {
                    const float4* remote = cluster.map_shared_rank(partial, source);
                    const float4 v       = remote[(mt * NT + nt) * THREADS + tid];
                    if (source == 0) {
                        sum = v;
                    } else {
                        sum.x += v.x;
                        sum.y += v.y;
                        sum.z += v.z;
                        sum.w += v.w;
                    }
                }
                if constexpr (kCollective) {
                    acc[mt][nt][0] = sum.x;
                    acc[mt][nt][1] = sum.y;
                    acc[mt][nt][2] = sum.z;
                    acc[mt][nt][3] = sum.w;
                } else {
                    store(mt, nt, sum, epilogue, destination);
                }
            }
        }
        // Keep every partial tile alive until all ranks have read it.
        cluster.sync();
        if constexpr (!kCollective) return;
        if (rank != 0) return;
    }

    if constexpr (kCollective) {
        // Complete the represented row scaling in FP32 before entering the fused operation.
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[mt][nt][j] *= alpha;
        epilogue.template finish_tile<Schedule, FullTokens>(destination, shared_raw, acc, row_begin,
                                                            token_begin, M, tokens);
    } else if constexpr (S == 1) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int nt = 0; nt < NT; ++nt)
                store(mt, nt,
                      make_float4(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3]),
                      epilogue, destination);
    }
}

template <class Schedule, class Output, class Epilogue, class Rows = Nvfp4IdentityRows>
void launch_nvfp4_a16_split_mma(const Nvfp4A16Operands& p, Output output, Epilogue epilogue,
                                cudaStream_t stream, Rows rows = {}) {
    validate_nvfp4_operands<Schedule>(p);
    if (p.rows % Schedule::kBlockRows || p.k % Schedule::kBlockK ||
        p.k / Schedule::kBlockK < Schedule::kSplits)
        throw std::invalid_argument("NVFP4 A16 split MMA requires complete row/K tiles");
    common::for_each_token_slice(p.tokens, Schedule::kBlockTokens, [&](int offset, int count) {
        const dim3 grid(Schedule::kSplits, p.rows / Schedule::kBlockRows,
                        common::div_up(count, Schedule::kBlockTokens));
        const auto launch = [&]<bool Full>() {
            constexpr auto kernel =
                nvfp4_a16_split_mma_kernel<Schedule, Full, Output, Epilogue, Rows>;
            const int bytes =
                common::prepare_shared<linear_mma_shared_bytes<Schedule, Epilogue>, kernel, true>();
            cudaLaunchConfig_t config{};
            config.gridDim          = grid;
            config.blockDim         = dim3(Schedule::kThreads);
            config.dynamicSmemBytes = static_cast<std::size_t>(bytes);
            config.stream           = stream;
            cudaLaunchAttribute attribute[1];
            attribute[0].id               = cudaLaunchAttributeClusterDimension;
            attribute[0].val.clusterDim.x = Schedule::kSplits;
            attribute[0].val.clusterDim.y = 1;
            attribute[0].val.clusterDim.z = 1;
            config.attrs                  = attribute;
            config.numAttrs               = 1;
            CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, p.x, p.codes, p.scales, p.alpha,
                                          output, epilogue, rows, p.rows, p.k, offset, count));
        };
        if (count % Schedule::kBlockTokens == 0)
            launch.template operator()<true>();
        else
            launch.template operator()<false>();
    });
}
} // namespace ninfer::ops::detail
