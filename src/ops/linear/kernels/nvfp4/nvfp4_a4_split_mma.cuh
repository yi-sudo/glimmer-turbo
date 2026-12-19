#pragma once
#include "ops/common/cuda/pipeline.cuh"

#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/mma.cuh"
#include "ops/common/host/launch.h"
#include "ops/common/numeric/math.h"

// W4A4 NVFP4 MMA for medium token counts (tens to a few hundred columns).
//
// Same operands, shared-memory image and MMA sequence as nvfp4_a4_mma_kernel, with three
// differences aimed at weight streaming when the whole token extent fits one or two tiles:
//   - a cp.async pipeline of up to six stages that issues the next K tile before the current one
//     is consumed (one barrier per K tile);
//   - the token tiles of one row block are adjacent in launch order, so a row block's weights are
//     read from DRAM once and re-served from L2 to its other token tiles;
//   - with Splits > 1 the K range of a tile is divided among the CTAs of one thread-block cluster.
//     Their FP32 partial tiles are summed through distributed shared memory in rank order
//     0..Splits-1, so the result is deterministic and a column never mixes with another column.
// With Splits == 1 every output is the same FP32 chain of MMAs over K as nvfp4_a4_mma_kernel, so
// the two kernels agree bit for bit.

#include "ops/linear/common/epilogue.cuh"
#include "ops/linear/common/output.cuh"
#include "ops/linear/kernels/nvfp4/nvfp4_a4_mma.cuh"
#include "ops/linear/kernels/nvfp4/nvfp4_operands.h"
#include "ops/linear/kernels/nvfp4/nvfp4_schedule.cuh"

#include <cooperative_groups.h>
#include <cuda_bf16.h>

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {

template <int BlockTokens, int BlockRows, int BlockK, int WarpsTokens, int WarpsRows, int Stages,
          int Splits, int MinBlocksPerSm = 1, Cache WeightCache = Cache::cg,
          Cache ActivationCache = Cache::cg>
struct Nvfp4A4SplitMmaSchedule {
    static constexpr int kStaticK           = 0;
    static constexpr Cache kWeightCache     = WeightCache;
    static constexpr Cache kActivationCache = ActivationCache;
    static_assert(BlockTokens > 0 && (BlockTokens % 16) == 0);
    static_assert(BlockRows == 64 || (BlockRows % 128) == 0);
    static_assert(BlockK == 64 || BlockK == 128 || BlockK == 256 || BlockK == 512);
    static_assert((BlockTokens % WarpsTokens) == 0 && ((BlockTokens / WarpsTokens) % 16) == 0);
    static_assert((BlockRows % WarpsRows) == 0 && ((BlockRows / WarpsRows) % 8) == 0);
    static_assert(Stages >= 2 && Stages <= 6);
    static_assert(Splits >= 1 && Splits <= 8);
    static_assert(MinBlocksPerSm > 0);

    static constexpr int kBlockTokens    = BlockTokens;
    static constexpr int kBlockRows      = BlockRows;
    static constexpr int kBlockK         = BlockK;
    static constexpr int kWarpsTokens    = WarpsTokens;
    static constexpr int kWarpsRows      = WarpsRows;
    static constexpr int kStages         = Stages;
    static constexpr int kSplits         = Splits;
    static constexpr int kMinBlocksPerSm = MinBlocksPerSm;
    static constexpr int kWarps          = WarpsTokens * WarpsRows;
    static constexpr int kThreads        = kWarps * 32;
    static constexpr int kWarpTokens     = BlockTokens / WarpsTokens;
    static constexpr int kWarpRows       = BlockRows / WarpsRows;
    static constexpr int kMmaTokens      = kWarpTokens / 16;
    static constexpr int kMmaRows        = kWarpRows / 8;
    static constexpr int kK64PerStage    = BlockK / 64;
    static constexpr int kCodeRowBytes   = BlockK / 2;
    static constexpr int kSegmentsPerRow = kCodeRowBytes / 16;
    static constexpr int kStagingBytes =
        Stages * (BlockTokens + BlockRows) * (BlockK / 2 + BlockK / 16);
    static constexpr int kReduceBytes    = Splits > 1 ? BlockTokens * BlockRows * 4 : 0;
    static constexpr int kSharedBytes =
        kStagingBytes > kReduceBytes ? kStagingBytes : kReduceBytes;
    static_assert(kThreads <= 1024 && kSharedBytes <= 99 * 1024);
    static_assert((kSegmentsPerRow & (kSegmentsPerRow - 1)) == 0);
};

template <class Schedule, bool FullTokens, class Epilogue, class OutputPolicy>
__global__ __launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm) void
    nvfp4_a4_split_mma_kernel(const std::uint8_t* __restrict__ x,
                              const std::uint8_t* __restrict__ x_scales,
                              const std::uint8_t* __restrict__ weight_codes,
                              const std::uint8_t* __restrict__ weight_scales, int rows,
                              int input_rows, float alpha, OutputPolicy output, Epilogue epilogue,
                              int token_offset, int count) {
    constexpr int S      = Schedule::kSplits;
    constexpr int STAGES = Schedule::kStages;
    constexpr int MT     = Schedule::kMmaTokens;
    constexpr int MR     = Schedule::kMmaRows;
    const int k          = Schedule::kStaticK ? Schedule::kStaticK : input_rows;
    const int tokens     = token_offset + count;
    extern __shared__ __align__(16) unsigned char shared_raw[];
    auto& shared = *reinterpret_cast<Nvfp4A4SharedStorage<Schedule>*>(shared_raw);
    const Nvfp4IdentityRows row_policy{};

    // Grid: x = K split (cluster rank), y = token tile, z = row block. Token tiles of a row block
    // are adjacent in launch order so they share the row block's weights through L2.
    const int rank        = S > 1 ? static_cast<int>(blockIdx.x) : 0;
    const int token_begin = token_offset + static_cast<int>(blockIdx.y) * Schedule::kBlockTokens;
    const int row_begin   = static_cast<int>(blockIdx.z) * Schedule::kBlockRows;

    const int k_tiles  = k / Schedule::kBlockK;
    const int kt_begin = rank * k_tiles / S;
    const int kt_end   = (rank + 1) * k_tiles / S;
    const int n_tiles  = kt_end - kt_begin;

    const auto load = [&](int stage, int k_tile) {
        stage_nvfp4_a4_activation<Schedule>(x, x_scales, k, shared, stage, k_tile, token_begin,
                                            tokens);
        stage_nvfp4_a4_weight<Schedule>(weight_codes, weight_scales, shared, stage, k_tile,
                                        row_begin, row_policy, rows, k);
    };

#pragma unroll
    for (int stage = 0; stage < STAGES - 1; ++stage) {
        if (stage < n_tiles) load(stage, kt_begin + stage);
        common::cp_commit();
    }

    float accumulators[MT][MR][4] = {};
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int warp_m = warp / Schedule::kWarpsRows;
    const int warp_n = warp - warp_m * Schedule::kWarpsRows;

    const int a_matrix      = lane >> 3;
    const int a_row_offset  = (lane & 7) + ((a_matrix & 1) << 3);
    const int a_column_byte = (a_matrix >> 1) * 16;
    const int b_row_offset  = lane & 7;
    const int b_column_byte = ((lane >> 3) & 1) * 16;
    const int sfa_row       = ((lane & 1) << 3) | (lane >> 2);
    const int sfb_row       = lane >> 2;

#pragma unroll 1
    for (int i = 0; i < n_tiles; ++i) {
        common::cp_wait<STAGES - 2>();
        __syncthreads();
        {
            // The slot refilled here was consumed in iteration i - 1, which every warp has left.
            const int next = i + STAGES - 1;
            if (next < n_tiles) load(next % STAGES, kt_begin + next);
            common::cp_commit();
        }
        const int stage = i % STAGES;

#pragma unroll
        for (int local_k64 = 0; local_k64 < Schedule::kK64PerStage; ++local_k64) {
            unsigned a_fragments[MT][4];
            unsigned b_fragments[MR][2];
            unsigned a_scales[MT];
            unsigned b_scales[MR];

#pragma unroll
            for (int mma_m = 0; mma_m < MT; ++mma_m) {
                const int row          = warp_m * Schedule::kWarpTokens + mma_m * 16 + a_row_offset;
                const int logical_byte = local_k64 * 32 + a_column_byte;
                const int physical_byte = nvfp4_a4_swizzled_byte<Schedule>(row, logical_byte);
                const auto* address =
                    shared.a_codes[stage] + row * Schedule::kCodeRowBytes + physical_byte;
                common::ldmatrix_x4(a_fragments[mma_m][0], a_fragments[mma_m][1],
                                    a_fragments[mma_m][2], a_fragments[mma_m][3],
                                    common::smem_addr(address));
                const int scale_row = warp_m * Schedule::kWarpTokens + mma_m * 16 + sfa_row;
                a_scales[mma_m] =
                    shared.a_scale4[stage][scale_row * Schedule::kK64PerStage + local_k64];
            }

#pragma unroll
            for (int mma_n = 0; mma_n < MR; ++mma_n) {
                const int row           = warp_n * Schedule::kWarpRows + mma_n * 8 + b_row_offset;
                const int logical_byte  = local_k64 * 32 + b_column_byte;
                const int physical_byte = nvfp4_a4_swizzled_byte<Schedule>(row, logical_byte);
                const auto* address =
                    shared.b_codes[stage] + row * Schedule::kCodeRowBytes + physical_byte;
                common::ldmatrix_x2(b_fragments[mma_n][0], b_fragments[mma_n][1],
                                    common::smem_addr(address));
                const int scale_row = warp_n * Schedule::kWarpRows + mma_n * 8 + sfb_row;
                constexpr int kQuartilesPerTile =
                    Schedule::kBlockRows >= 128 ? 4 : Schedule::kBlockRows / 32;
                constexpr int kScaleBytesPerTask = kQuartilesPerTile * 4;
                const int row_tile               = scale_row / 128;
                const int row_in_tile            = scale_row & 127;
                const int row_mod32              = row_in_tile & 31;
                const int row_quartile           = row_in_tile >> 5;
                const std::uint8_t* scale_address =
                    shared.b_scales[stage] +
                    ((row_tile * Schedule::kK64PerStage + local_k64) * 32 + row_mod32) *
                        kScaleBytesPerTask +
                    row_quartile * 4;
                b_scales[mma_n] = common::load_vec<unsigned>(scale_address);
            }

#pragma unroll
            for (int mma_m = 0; mma_m < MT; ++mma_m) {
#pragma unroll
                for (int mma_n = 0; mma_n < MR; ++mma_n) {
                    common::mma_nvfp4_e4m3(
                        accumulators[mma_m][mma_n][0], accumulators[mma_m][mma_n][1],
                        accumulators[mma_m][mma_n][2], accumulators[mma_m][mma_n][3],
                        a_fragments[mma_m][0], a_fragments[mma_m][1], a_fragments[mma_m][2],
                        a_fragments[mma_m][3], b_fragments[mma_n][0], b_fragments[mma_n][1],
                        a_scales[mma_m], b_scales[mma_n]);
                }
            }
        }
    }
    common::cp_wait<0>();

    // Fragment (mma_m, mma_n): tokens t0 = ... + gid and t0 + 8, rows r0 = ... + 2 * lid and
    // r0 + 1. The value chain (scale by alpha, epilogue, round to BF16) is that of
    // nvfp4_a4_mma_kernel.
    const int gid   = lane >> 2;
    const int lid   = lane & 3;
    const auto store = [&](int mma_m, int mma_n, float4 v) {
        const int t0 = token_begin + warp_m * Schedule::kWarpTokens + mma_m * 16 + gid;
        const int t1 = t0 + 8;
        const int r0 = row_begin + warp_n * Schedule::kWarpRows + mma_n * 8 + 2 * lid;
        const auto put = [&](int token, float a, float b) {
            a = epilogue.apply(r0, token, a * alpha);
            b = epilogue.apply(r0 + 1, token, b * alpha);
            if constexpr (requires { output.at(r0, token); }) {
                *reinterpret_cast<__nv_bfloat162*>(output.at(r0, token)) =
                    __floats2bfloat162_rn(a, b);
            } else {
                output.store(r0, token, a);
                output.store(r0 + 1, token, b);
            }
        };
        if (FullTokens || t0 < tokens) put(t0, v.x, v.y);
        if (FullTokens || t1 < tokens) put(t1, v.z, v.w);
    };

    if constexpr (S > 1) {
        namespace cg = cooperative_groups;
        auto cluster = cg::this_cluster();
        // The pipeline buffers are no longer read once every warp has left the main loop.
        __syncthreads();
        auto* partial = reinterpret_cast<float4*>(shared_raw);
        const int tid = static_cast<int>(threadIdx.x);
#pragma unroll
        for (int mm = 0; mm < MT; ++mm)
#pragma unroll
            for (int mn = 0; mn < MR; ++mn)
                partial[(mm * MR + mn) * Schedule::kThreads + tid] =
                    make_float4(accumulators[mm][mn][0], accumulators[mm][mn][1],
                                accumulators[mm][mn][2], accumulators[mm][mn][3]);
        cluster.sync();
        // Rank r finishes the fragments with (mm * MR + mn) % S == r, summing ranks 0..S-1.
#pragma unroll
        for (int mm = 0; mm < MT; ++mm) {
#pragma unroll
            for (int mn = 0; mn < MR; ++mn) {
                if ((mm * MR + mn) % S != rank) continue;
                float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
                for (int source = 0; source < S; ++source) {
                    const float4* remote = cluster.map_shared_rank(partial, source);
                    const float4 v       = remote[(mm * MR + mn) * Schedule::kThreads + tid];
                    if (source == 0) {
                        sum = v;
                    } else {
                        sum.x += v.x;
                        sum.y += v.y;
                        sum.z += v.z;
                        sum.w += v.w;
                    }
                }
                store(mm, mn, sum);
            }
        }
        // Keep every partial tile alive until all ranks have read it.
        cluster.sync();
    } else {
#pragma unroll
        for (int mm = 0; mm < MT; ++mm)
#pragma unroll
            for (int mn = 0; mn < MR; ++mn)
                store(mm, mn,
                      make_float4(accumulators[mm][mn][0], accumulators[mm][mn][1],
                                  accumulators[mm][mn][2], accumulators[mm][mn][3]));
    }
}

template <class Schedule, class Output, class Epilogue>
void launch_nvfp4_a4_split_mma(const Nvfp4A4Operands& p, Output output, Epilogue epilogue,
                               cudaStream_t stream) {
    validate_nvfp4_operands<Schedule>(p);
    if (p.rows % Schedule::kBlockRows || p.k % Schedule::kBlockK ||
        p.k / Schedule::kBlockK < Schedule::kSplits)
        throw std::invalid_argument("NVFP4 A4 split MMA requires complete row/K tiles");
    if (p.scale_layout != Nvfp4ScaleLayout::RowMajor)
        throw std::invalid_argument("NVFP4 A4 split MMA requires row-major activation scales");
    common::for_each_token_slice(p.tokens, Schedule::kBlockTokens, [&](int offset, int count) {
        const dim3 grid(Schedule::kSplits, common::div_up(count, Schedule::kBlockTokens),
                        p.rows / Schedule::kBlockRows);
        const auto launch = [&]<bool Full>() {
            constexpr auto kernel = nvfp4_a4_split_mma_kernel<Schedule, Full, Epilogue, Output>;
            const int bytes       = common::prepare_shared<Schedule::kSharedBytes, kernel, true>();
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
            CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, p.x, p.x_scales, p.codes, p.scales,
                                          p.rows, p.k, p.alpha, output, epilogue, offset, count));
        };
        if (count % Schedule::kBlockTokens == 0)
            launch.template operator()<true>();
        else
            launch.template operator()<false>();
    });
}
} // namespace ninfer::ops::detail
