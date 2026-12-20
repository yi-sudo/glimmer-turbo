// Glimmer smoke: registration of the generic NVFP4 projection templates for [19968,6656].
// Schedules copied from the existing [5120,6144] shape; A4 uses only the generic MMA routes
// (the TMA route needs an Nvfp4GeometryId enumerator, i.e. not a pure registration).
#include "ops/linear/projection/nvfp4/nvfp4_shapes.h"
#include "ops/linear/projection/nvfp4/nvfp4_launch.cuh"
#include "ops/linear/kernels/nvfp4/nvfp4_instances.cuh"
#include "ops/linear/projection/nvfp4/glimmer/c1_rowtile.cuh"
#include "ops/linear/projection/nvfp4/glimmer/a4_split_routes.cuh"
#include "ops/linear/projection/nvfp4/glimmer/a4_tma_prefill.h"

namespace ninfer::ops::detail {
namespace {
using Geometry = Nvfp4Geometry<19968, 6656>;
using Gemv =
    Nvfp4A16GemvSchedule<8, 2, 16, 4, Nvfp4ScaleAccess::StagedRaw, Nvfp4CodeCache::Default, 2>;
using C2      = Nvfp4A16SimtSchedule<4, 1, 2, 16, 2, 1, Nvfp4SimtActivationAccess::TokenPacked,
                                     Nvfp4ScaleAccess::Direct, Nvfp4CodeCache::Default, 1,
                                     Nvfp4SimtBlockOrder::RowsContiguous, 1>;
using Small   = Nvfp4A16SlicedKMmaSchedule<8, 8, 2, Cache::ca, Cache::cg,
                                           Nvfp4ActivationStage::ActiveOnly, 2, true>;
using T16R64  = Nvfp4A4MmaSchedule<16, 64, 512, 1, 4, 3, 2>;
using T32R64  = Nvfp4A4MmaSchedule<32, 64, 256, 2, 4, 2, 2>;
using T64R128 = Nvfp4A4MmaSchedule<64, 128, 256, 4, 2, 2, 1>;
using T128R128Pipelined = Nvfp4A4MmaSchedule<128, 128, 256, 4, 2, 2, 1>;
using T128R128Resident  = Nvfp4A4MmaSchedule<128, 128, 256, 4, 2, 1, 2>;

Nvfp4Launch select_a16(int tokens) {
    if (tokens == 1) return nvfp4_linear_a16_gemv<Geometry, Gemv>;
    if (tokens <= 2) return nvfp4_linear_a16_simt<Geometry, 2, C2, true>;
    // 3..16 columns (one or two requests): 64-row CTAs of the sliced-K MMA (bit-identical to it).
    if (tokens <= 8) return glimmer_c1::linear<Geometry, glimmer_c1::RowTileSchedule<4, 8, 8, 2>>;
    if (tokens <= 16) return glimmer_c1::linear<Geometry, glimmer_c1::RowTileSchedule<4, 8, 16, 2>>;
    if (tokens <= 24) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedInstance<32, 8, 1>>;
    if (tokens <= 32) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedInstance<32, 4, 2>>;
    if (tokens <= 48) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedInstance<32, 2, 2>>;
    if (tokens <= 64) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedInstance<64, 2, 2>>;
    if (tokens <= 128)
        return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<64, 64, 128, 32, 16, 2, 1>>;
    return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>;
}

void launch_a16(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t stream) {
    select_a16(x.ne[1])(x, w, y, stream);
}

Nvfp4A4Route select_a4(std::int32_t tokens) {
    // Prefill chunks: TMA A4 MMA (bit-identical to the generic route; see a4_tma_prefill.h).
    if (tokens >= glimmer_a4_prefill::kMinTokens) return glimmer_a4_prefill::gate_up_route();
    // 17..192 and 257..512 columns: pipelined A4 MMA with the token tiles of a row block adjacent
    // (weights read once from DRAM). No K split: every output is the MMA chain of the generic A4
    // MMA, so results are bit-identical to it. 193..256 and above 512 keep the generic routes.
    {
        namespace a4 = glimmer_a4;
        if (tokens > 16 && tokens <= 32)
            return a4::route<Geometry, a4::Schedule<32, 128, 512, 1, 4, 2>>();
        if (tokens > 32 && tokens <= 64)
            return a4::route<Geometry, a4::Schedule<64, 64, 512, 2, 2, 2, 1, 2>>();
        if (tokens > 64 && tokens <= 128)
            return a4::route<Geometry, a4::Schedule<128, 128, 256, 2, 4, 2>>();
        if (tokens > 128 && tokens <= 192)
            return a4::route<Geometry, a4::Schedule<64, 128, 256, 2, 4, 3>>();
        if (tokens > 256 && tokens <= 512)
            return a4::route<Geometry, a4::Schedule<128, 128, 256, 2, 4, 2>>();
    }
    if (tokens <= 16) return nvfp4_a4_mma_route<Geometry, T16R64>();
    if (tokens <= 128) return nvfp4_a4_mma_route<Geometry, T32R64>();
    if (tokens <= 192) return nvfp4_a4_mma_route<Geometry, T64R128>();
    if (tokens <= 384) return nvfp4_a4_mma_route<Geometry, T128R128Resident>();
    if (tokens <= 512) return nvfp4_a4_mma_route<Geometry, T128R128Pipelined>();
    return nvfp4_a4_mma_route<Geometry, T128R128Resident>();
}

bool uses_a4(std::int32_t, std::int32_t max_tokens) { return max_tokens >= 9; }
} // namespace

const Nvfp4LinearShape kNvfp4GlimmerN19968K6656{19968, 6656, launch_a16, launch_nvfp4_a4<select_a4>,
                                             uses_a4};
} // namespace ninfer::ops::detail
