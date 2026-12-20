// Glimmer 1.5 gate_up [2*19968, 6656] fused SwiGLU (also the DFlash-2 drafter MLP).
// Copied from swiglu/nvfp4/rtx5090/shapes/n28672_k5120/dispatch.cu re-instantiated at
// K=6656 / 19968 outputs; schedules untuned. The A4 TMA route is not registered
// (it needs an Nvfp4GeometryId enumerator), so A4 uses the generic MMA at every T.
#include "ops/linear/swiglu/nvfp4/dispatch.h"
#include "ops/linear/kernels/nvfp4/nvfp4_a4_plan.h"
#include "ops/linear/kernels/nvfp4/nvfp4_instances.cuh"
#include "ops/linear/kernels/nvfp4/nvfp4_template_launch.cuh"
#include "ops/linear/swiglu/paired_output.cuh"
#include "ops/linear/swiglu/token_major_mma_epilogue.cuh"
#include "ops/linear/swiglu/row_major_mma_epilogue.cuh"
#include "ops/linear/projection/nvfp4/glimmer/a16_split_routes.cuh"

namespace ninfer::ops::detail {
namespace {
template <class Schedule>
struct FusedSchedule : Nvfp4ScheduleInstance<Schedule, 6656> {};

using Gemv =
    Nvfp4A16GemvSchedule<8, 2, 16, 4, Nvfp4ScaleAccess::Direct, Nvfp4CodeCache::Default, 2>;
template <int Capacity>
using Small =
    Nvfp4ScheduleInstance<Nvfp4A16SlicedKMmaSchedule<8, 8, 2, Cache::ca, Cache::cg,
                                                     Nvfp4ActivationStage::ActiveOnly, 2, true>,
                          6656, Capacity>;
using T16  = Nvfp4A4MmaSchedule<16, 64, 512, 1, 4, 3, 2>;
using T32  = Nvfp4A4MmaSchedule<32, 64, 512, 2, 4, 2, 1>;
using T64  = Nvfp4A4MmaSchedule<64, 64, 512, 2, 4, 2, 1>;
using T128 = Nvfp4A4MmaSchedule<128, 64, 256, 4, 2, 2, 1>;

bool use_a4(LinearPolicy policy, int tokens) {
    if (tokens <= 0 || !valid_linear_policy(policy))
        throw std::invalid_argument("NVFP4 SwiGLU: invalid policy or token extent");
    return policy == LinearPolicy::AllowA4 && tokens >= 8;
}

template <class Schedule>
void launch_cp(const Nvfp4A4Operands& p, LinearBf16Output output, cudaStream_t stream) {
    using S = FusedSchedule<Schedule>;
    launch_nvfp4_a4_mma<S>(p, output, SwiGluTokenMajorMmaEpilogue{}, stream,
                           SwiGluTokenMajorMmaRows<S>{});
}

template <class Schedule>
void launch_a16_mma(const Nvfp4A16Operands& p, LinearBf16Output output, cudaStream_t stream) {
    using S = FusedSchedule<Schedule>;
    launch_nvfp4_a16_mma<S>(p, output, SwiGluRowMajorMmaEpilogue{}, stream,
                            SwiGluRowMajorMmaRows<S>{});
}

// Split-K MMA rows: each warp's 16-row MMA groups alternate gate / up for the same 16 output
// rows, so one thread holds both operands of every SwiGLU product.
template <class Schedule>
struct SwiGluInterleavedRows {
    static constexpr bool kPaired     = true;
    static constexpr bool kContiguous = false;
    static_assert(Schedule::kMmaRows % 2 == 0);

    __device__ __forceinline__ int weight_row(int row0, int local_row, int rows) const {
        const int group = local_row >> 4;
        return row0 + (group >> 1) * 16 + (local_row & 15) + ((group & 1) ? rows / 2 : 0);
    }
};

struct SwiGluInterleavedEpilogue {
    template <class Cfg, bool Full, class Output>
    __device__ __forceinline__ void finish_tile(Output output, unsigned char*,
                                                float (&acc)[Cfg::kMmaRows][Cfg::kMmaTokens][4],
                                                int m0, int n0, int m, int n) const {
        constexpr int MT = Cfg::kMmaRows, NT = Cfg::kMmaTokens;
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        const int wm = warp / Cfg::kWarpsTokens, wn = warp % Cfg::kWarpsTokens;
        const int gid = lane >> 2, lid = lane & 3;
#pragma unroll
        for (int mi = 0; mi < MT; mi += 2) {
            const int r0 = m0 + (wm * MT + mi) / 2 * 16 + gid;
            const int r1 = r0 + 8;
#pragma unroll
            for (int ni = 0; ni < NT; ++ni) {
                const int c0          = n0 + wn * Cfg::kWarpTokens + ni * 8 + 2 * lid;
                const int c1          = c0 + 1;
                const float* gate_acc = acc[mi][ni];
                const float* up_acc   = acc[mi + 1][ni];
                if (Full || (r0 < m / 2 && c0 < n))
                    output.store(r0, c0, common::silu(gate_acc[0]) * up_acc[0]);
                if (Full || (r0 < m / 2 && c1 < n))
                    output.store(r0, c1, common::silu(gate_acc[1]) * up_acc[1]);
                if (Full || (r1 < m / 2 && c0 < n))
                    output.store(r1, c0, common::silu(gate_acc[2]) * up_acc[2]);
                if (Full || (r1 < m / 2 && c1 < n))
                    output.store(r1, c1, common::silu(gate_acc[3]) * up_acc[3]);
            }
        }
    }
};

template <class Schedule>
void launch_a16_split(const Nvfp4A16Operands& p, LinearBf16Output output, cudaStream_t stream) {
    using S = Nvfp4ScheduleInstance<Schedule, 6656>;
    launch_nvfp4_a16_split_mma<S>(p, output, SwiGluInterleavedEpilogue{}, stream,
                                  SwiGluInterleavedRows<S>{});
}

void launch_large_a16(const Nvfp4A16Operands& p, LinearBf16Output output, cudaStream_t stream) {
    {
        using namespace glimmer_a16;
        // Token tiles sized to the DFlash-2 drafting extents; one K pass per tile, so every
        // tile choice accumulates in the same order.
        if (p.tokens <= 32) return launch_a16_split<R128T32<4>>(p, output, stream);
        if (p.tokens <= 48) return launch_a16_split<HeadTn<48, 3>>(p, output, stream);
        if (p.tokens <= 64) return launch_a16_split<R128T64<1>>(p, output, stream);
        if (p.tokens <= 80) return launch_a16_split<HeadTn<80, 3>>(p, output, stream);
        if (p.tokens <= 96) return launch_a16_split<HeadTn<96, 3>>(p, output, stream);
        if (p.tokens <= 112) return launch_a16_split<HeadTn<112, 2>>(p, output, stream);
        if (p.tokens <= 256) return launch_a16_split<R128T128<1>>(p, output, stream);
    }
    if (p.tokens <= 32)
        launch_a16_mma<Nvfp4A16MmaSchedule<64, 32, 128, 32, 16, 1, 3>>(p, output, stream);
    else if (p.tokens <= 64 || (p.tokens > 112 && p.tokens <= 128))
        launch_a16_mma<Nvfp4A16MmaSchedule<64, 64, 64, 64, 16, 2, 2>>(p, output, stream);
    else if (p.tokens <= 80)
        launch_a16_mma<Nvfp4A16MmaSchedule<64, 80, 64, 64, 16, 2, 3>>(p, output, stream);
    else if (p.tokens <= 96)
        launch_a16_mma<Nvfp4A16MmaSchedule<64, 96, 64, 32, 16, 2, 2>>(p, output, stream);
    else if (p.tokens > 128 && p.tokens <= 192)
        launch_a16_mma<Nvfp4A16MmaSchedule<128, 64, 64, 64, 16, 2, 2>>(p, output, stream);
    else {
        using S = Nvfp4A16MmaSchedule<64, 128, 64, 64, 16, 2, 2, Cache::cg, Cache::cg,
                                      Nvfp4MmaFragmentPipeline::PingPong, false, 4>;
        launch_a16_mma<S>(p, output, stream);
    }
}
} // namespace

std::size_t nvfp4_swiglu_n39936_k6656_capacity(LinearPolicy policy, int min_tokens,
                                               int max_tokens) {
    if (min_tokens <= 0 || max_tokens < min_tokens)
        throw std::invalid_argument("NVFP4 SwiGLU workspace: invalid interval");
    (void)use_a4(policy, min_tokens);
    return use_a4(policy, max_tokens) ? nvfp4_a4_workspace_capacity_bytes(max_tokens, 6656) : 0;
}

void launch_nvfp4_swiglu_n39936_k6656(const Tensor& x, const Weight& w, Tensor& y,
                                      LinearPolicy policy, MemoryArena& workspace,
                                      cudaStream_t stream) {
    const int tokens = x.ne[1];
    const LinearBf16Output output{static_cast<__nv_bfloat16*>(y.data), 19968};
    if (!use_a4(policy, tokens)) {
        const auto p = nvfp4_a16_operands(x, w);
        if (tokens > 16)
            launch_large_a16(p, output, stream);
        else if (tokens == 1)
            launch_nvfp4_a16_gemv<FusedSchedule<Gemv>>(p, output, SwiGluPairEpilogue{}, stream,
                                                       SwiGluBranchRows<1>{});
        else if (tokens <= 4)
            launch_nvfp4_a16_sliced_k_mma<Small<4>>(p, output, SwiGluPairEpilogue{}, stream,
                                                    SwiGluBranchRows<8>{});
        else if (tokens <= 8)
            launch_nvfp4_a16_sliced_k_mma<Small<8>>(p, output, SwiGluPairEpilogue{}, stream,
                                                    SwiGluBranchRows<8>{});
        else
            launch_nvfp4_a16_sliced_k_mma<FusedSchedule<Nvfp4SlicedInstance<16, 8, 2>>>(
                p, output, SwiGluPairEpilogue{}, stream, SwiGluBranchRows<8>{});
        return;
    }
    auto scope         = workspace.scope();
    const auto scratch = allocate_nvfp4_a4_workspace(workspace, tokens, 6656);
    const auto layout  = Nvfp4ScaleLayout::RowMajor; // no TMA route for this shape
    launch_nvfp4_a4_quantize(x, w, scratch, layout, stream);
    const auto p = nvfp4_a4_operands(w, scratch, tokens, layout);
    if (tokens <= 16)
        launch_cp<T16>(p, output, stream);
    else if (tokens <= 32)
        launch_cp<T32>(p, output, stream);
    else if (tokens <= 64)
        launch_cp<T64>(p, output, stream);
    else
        launch_cp<T128>(p, output, stream); // T>128: the generic MMA route, no TMA
}
} // namespace ninfer::ops::detail
