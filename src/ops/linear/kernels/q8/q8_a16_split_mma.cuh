#pragma once
#include "ops/common/cuda/pipeline.cuh"

#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/mma.cuh"
#include "ops/common/host/launch.h"
#include "ops/common/numeric/math.h"
#include "ops/linear/common/epilogue.cuh"
#include "ops/linear/common/output.cuh"
#include "ops/linear/kernels/q8/q8_operands.h"

// W8A16 (Q8_G32_FP16 row-split) MMA for medium token counts (tens to a few hundred columns).
//
// Each CTA computes a BlockRows x BlockTokens output tile over one contiguous K range. A
// multi-stage cp.async pipeline keeps several K tiles of raw int8 codes, FP16 group scales and
// BF16 activations in flight; weight fragments are widened from the staged codes directly into
// MMA registers (no shared BF16 weight tile). With Splits > 1 the K range of a tile is divided
// among the CTAs of one thread-block cluster and their FP32 partial tiles are summed through
// distributed shared memory in rank order 0..Splits-1, so the result is deterministic and a
// column never mixes with another column.
//
// Every weight is widened exactly as the shared-tile Q8 MMA does: FP32(code) * FP32(scale),
// rounded once to BF16. Within one 32-wide quantization group the MMA K order is permuted: lane
// quad member q owns the physical K bytes 8q..8q+7 of the group, which serve as the logical
// columns {2q, 2q+1, 2q+8, 2q+9} of the group's two m16n8k16 steps. Activations are read with
// the same permutation, so every product pairs a weight with its own activation.

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {

template <int BlockRows, int BlockTokens, int WarpsRows, int WarpsTokens, int BlockK, int Stages,
          int Splits, int MinBlocksPerSm = 1>
struct Q8A16SplitMmaSchedule {
    static constexpr int kBlockRows      = BlockRows;
    static constexpr int kBlockTokens    = BlockTokens;
    static constexpr int kBlockK         = BlockK;
    static constexpr int kWarpsRows      = WarpsRows;
    static constexpr int kWarpsTokens    = WarpsTokens;
    static constexpr int kStages         = Stages;
    static constexpr int kSplits         = Splits;
    static constexpr int kMinBlocksPerSm = MinBlocksPerSm;
    static constexpr int kWarps          = WarpsRows * WarpsTokens;
    static constexpr int kThreads        = kWarps * 32;
    static constexpr int kWarpRows       = BlockRows / WarpsRows;
    static constexpr int kWarpTokens     = BlockTokens / WarpsTokens;
    static constexpr int kMmaRows        = kWarpRows / 16;
    static constexpr int kMmaTokens      = kWarpTokens / 8;
    static constexpr int kGroups         = BlockK / 32;
    static constexpr int kCodeStageBytes  = BlockRows * BlockK;
    static constexpr int kScaleStageBytes = BlockRows * kGroups * 2;
    static constexpr int kActStageBytes   = BlockTokens * BlockK * 2;
    static constexpr int kStageBytes      = kCodeStageBytes + kScaleStageBytes + kActStageBytes;
    static constexpr int kPipelineBytes   = Stages * kStageBytes;
    static constexpr int kReduceBytes     = Splits > 1 ? BlockRows * BlockTokens * 4 : 0;
    static constexpr int kSharedBytes =
        kPipelineBytes > kReduceBytes ? kPipelineBytes : kReduceBytes;

    static_assert(BlockK == 64 || BlockK == 128);
    static_assert(BlockRows % WarpsRows == 0 && kWarpRows % 16 == 0);
    static_assert(BlockTokens % WarpsTokens == 0 && kWarpTokens % 8 == 0);
    static_assert(kScaleStageBytes % 16 == 0);
    static_assert(Stages >= 2 && Stages <= 6);
    static_assert(Splits >= 1 && Splits <= 8);
    static_assert(kThreads <= 1024 && kSharedBytes <= 99 * 1024);
};

namespace q8_split {
// FP32(code) for the signed byte `index` of `word`: 2^23 + (code + 128) - (2^23 + 128), exact.
template <int Index>
__device__ __forceinline__ float code_value(unsigned biased) {
    return __uint_as_float(__byte_perm(biased, 0x4B000000u, 0x7540 | Index)) - 8388736.0f;
}

// Two adjacent codes (bytes Index, Index + 1) as one BF16x2 MMA register, lower K in the low half.
template <int Index>
__device__ __forceinline__ unsigned pair(unsigned biased, float scale) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(code_value<Index>(biased) * scale,
                                                   code_value<Index + 1>(biased) * scale);
    return *reinterpret_cast<const unsigned*>(&v);
}
} // namespace q8_split

template <class Schedule, bool FullTokens, class Output, class Epilogue>
__global__ __launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm) void
    q8_a16_split_mma_kernel(const __nv_bfloat16* __restrict__ x,
                            const std::uint8_t* __restrict__ weight_codes,
                            const std::uint8_t* __restrict__ weight_scales, Output output,
                            Epilogue epilogue, int rows, int input_rows, int token_offset,
                            int count) {
    constexpr int BM      = Schedule::kBlockRows;
    constexpr int BN      = Schedule::kBlockTokens;
    constexpr int BK      = Schedule::kBlockK;
    constexpr int WM      = Schedule::kWarpRows;
    constexpr int WN      = Schedule::kWarpTokens;
    constexpr int MT      = Schedule::kMmaRows;
    constexpr int NT      = Schedule::kMmaTokens;
    constexpr int G       = Schedule::kGroups;
    constexpr int S       = Schedule::kSplits;
    constexpr int STAGES  = Schedule::kStages;
    constexpr int THREADS = Schedule::kThreads;
    constexpr int CODE_CHUNKS = BK / 16; // 16-byte chunks per staged code row
    constexpr int ACT_CHUNKS  = BK / 8;  // 16-byte chunks per staged activation row
    const int K      = input_rows;
    const int kg     = K / 32;
    const int tokens = token_offset + count;

    extern __shared__ __align__(16) unsigned char shared_raw[];
    const auto codes_at  = [&](int stage) { return shared_raw + stage * Schedule::kStageBytes; };
    const auto scales_at = [&](int stage) {
        return reinterpret_cast<const __half*>(shared_raw + stage * Schedule::kStageBytes +
                                               Schedule::kCodeStageBytes);
    };
    const auto acts_at = [&](int stage) {
        return shared_raw + stage * Schedule::kStageBytes + Schedule::kCodeStageBytes +
               Schedule::kScaleStageBytes;
    };

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp / Schedule::kWarpsTokens;
    const int wn   = warp - wm * Schedule::kWarpsTokens;
    const int gid  = lane >> 2;
    const int lid  = lane & 3;

    const int rank        = S > 1 ? static_cast<int>(blockIdx.x) : 0;
    const int token_begin = token_offset + static_cast<int>(blockIdx.y) * BN;
    const int row_begin   = static_cast<int>(blockIdx.z) * BM;

    const int k_tiles  = K / BK;
    const int kt_begin = rank * k_tiles / S;
    const int kt_end   = (rank + 1) * k_tiles / S;
    const int n_tiles  = kt_end - kt_begin;

    // 16-byte chunk swizzles: the four code rows of a half warp and the two activation rows of
    // a quarter warp land on distinct banks.
    const auto code_chunk = [](int row, int chunk) {
        if constexpr (CODE_CHUNKS == 4) return chunk ^ (((row >> 1) & 1) << 1);
        return chunk ^ ((row & 3) << 1);
    };
    const auto act_chunk = [](int token, int chunk) { return chunk ^ ((token & 1) << 2); };

    const auto load_stage = [&](int stage, int k_tile) {
        const int k0 = k_tile * BK;
        auto* codes  = codes_at(stage);
        for (int item = tid; item < BM * CODE_CHUNKS; item += THREADS) {
            const int row = item / CODE_CHUNKS, chunk = item % CODE_CHUNKS;
            common::cp_async<16, Cache::cg>(
                codes + row * BK + code_chunk(row, chunk) * 16,
                weight_codes + static_cast<std::int64_t>(row_begin + row) * K + k0 + chunk * 16);
        }
        auto* scales = const_cast<__half*>(scales_at(stage));
        for (int row = tid; row < BM; row += THREADS) {
            common::cp_async<G * 2>(scales + row * G,
                                    weight_scales +
                                        (static_cast<std::int64_t>(row_begin + row) * kg + k0 / 32) *
                                            2);
        }
        auto* acts = acts_at(stage);
        for (int item = tid; item < BN * ACT_CHUNKS; item += THREADS) {
            const int local_token = item / ACT_CHUNKS, chunk = item % ACT_CHUNKS;
            const int token       = token_begin + local_token;
            auto* destination     = acts + local_token * BK * 2 + act_chunk(local_token, chunk) * 16;
            if constexpr (FullTokens) {
                common::cp_async<16, Cache::cg>(
                    destination, x + static_cast<std::int64_t>(token) * K + k0 + chunk * 8);
            } else {
                const bool valid = token < tokens;
                common::cp_async_zfill<16, Cache::cg>(
                    destination,
                    x + static_cast<std::int64_t>(valid ? token : 0) * K + k0 + chunk * 8,
                    valid ? 16 : 0);
            }
        }
    };

    float acc[MT][NT][4] = {};

#pragma unroll
    for (int stage = 0; stage < STAGES - 1; ++stage) {
        if (stage < n_tiles) load_stage(stage, kt_begin + stage);
        common::cp_commit();
    }

#pragma unroll 1
    for (int i = 0; i < n_tiles; ++i) {
        common::cp_wait<STAGES - 2>();
        __syncthreads();
        {
            const int next = i + STAGES - 1;
            if (next < n_tiles) load_stage(next % STAGES, kt_begin + next);
            common::cp_commit();
        }
        const int stage    = i % STAGES;
        const auto* codes  = codes_at(stage);
        const auto* scales = scales_at(stage);
        const auto* acts   = acts_at(stage);

#pragma unroll
        for (int g = 0; g < G; ++g) {
            // a[step][mt][reg]: the group's two K16 steps.
            unsigned a[2][MT][4];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int row     = wm * WM + mt * 16 + gid + h * 8;
                    const float scale = __half2float(scales[row * G + g]);
                    const uint2 raw   = common::load_vec<uint2>(
                        codes + row * BK + code_chunk(row, 2 * g + (lid >> 1)) * 16 +
                        (lid & 1) * 8);
                    const unsigned lo = raw.x ^ 0x80808080u, hi = raw.y ^ 0x80808080u;
                    a[0][mt][h]     = q8_split::pair<0>(lo, scale);
                    a[0][mt][h + 2] = q8_split::pair<2>(lo, scale);
                    a[1][mt][h]     = q8_split::pair<0>(hi, scale);
                    a[1][mt][h + 2] = q8_split::pair<2>(hi, scale);
                }
            }
            uint4 b[NT];
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int token = wn * WN + nt * 8 + gid;
                b[nt] = common::load_vec<uint4>(acts + token * BK * 2 +
                                                act_chunk(token, 4 * g + lid) * 16);
            }
            // Step-major order: consecutive MMAs never share an accumulator.
#pragma unroll
            for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                for (int mt = 0; mt < MT; ++mt)
                    common::mma_bf16(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2],
                                     acc[mt][nt][3], a[0][mt][0], a[0][mt][1], a[0][mt][2],
                                     a[0][mt][3], b[nt].x, b[nt].y);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                for (int mt = 0; mt < MT; ++mt)
                    common::mma_bf16(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2],
                                     acc[mt][nt][3], a[1][mt][0], a[1][mt][1], a[1][mt][2],
                                     a[1][mt][3], b[nt].z, b[nt].w);
        }
    }
    common::cp_wait<0>();

    const auto destination = linear_output_tile<BM>(output, row_begin);
    const auto store       = [&](int mt, int nt, float4 v) {
        const int row0   = row_begin + wm * WM + mt * 16 + gid;
        const int row1   = row0 + 8;
        const int token0 = token_begin + wn * WN + nt * 8 + 2 * lid;
        if (FullTokens || token0 < tokens) {
            destination.store(row0, token0, epilogue.apply(row0, token0, v.x));
            destination.store(row1, token0, epilogue.apply(row1, token0, v.z));
        }
        if (FullTokens || token0 + 1 < tokens) {
            destination.store(row0, token0 + 1, epilogue.apply(row0, token0 + 1, v.y));
            destination.store(row1, token0 + 1, epilogue.apply(row1, token0 + 1, v.w));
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
        // Partials are summed in rank order 0..S-1; rank r stores fragments (mt * NT + nt) % S == r.
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                if ((mt * NT + nt) % S != rank) continue;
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
                store(mt, nt, sum);
            }
        }
        // Keep every partial tile alive until all ranks have read it.
        cluster.sync();
    } else {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int nt = 0; nt < NT; ++nt)
                store(mt, nt,
                      make_float4(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3]));
    }
}

template <class Schedule, class Output, class Epilogue>
void launch_q8_a16_split_mma(const Q8LinearOperands& p, Output output, Epilogue epilogue,
                             cudaStream_t stream) {
    validate_q8_operands(p);
    if (p.rows % Schedule::kBlockRows || p.k != p.padded_k || p.k % Schedule::kBlockK ||
        p.k / Schedule::kBlockK < Schedule::kSplits)
        throw std::invalid_argument("Q8 A16 split MMA requires complete row/K tiles");
    common::for_each_token_slice(p.tokens, Schedule::kBlockTokens, [&](int offset, int count) {
        // Token tiles of one row tile are adjacent in launch order and share its weights in L2.
        const dim3 grid(Schedule::kSplits, common::div_up(count, Schedule::kBlockTokens),
                        p.rows / Schedule::kBlockRows);
        const auto launch = [&]<bool Full>() {
            constexpr auto kernel = q8_a16_split_mma_kernel<Schedule, Full, Output, Epilogue>;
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
            CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, p.x, p.codes, p.scales, output,
                                          epilogue, p.rows, p.k, offset, count));
        };
        if (count % Schedule::kBlockTokens == 0)
            launch.template operator()<true>();
        else
            launch.template operator()<false>();
    });
}
} // namespace ninfer::ops::detail
