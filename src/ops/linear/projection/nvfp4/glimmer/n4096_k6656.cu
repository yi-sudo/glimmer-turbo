// Glimmer smoke: registration of the generic NVFP4 projection templates for [4096,6656].
// Schedules copied from the existing [5120,6144] shape; A4 uses only the generic MMA routes
// (the TMA route needs an Nvfp4GeometryId enumerator, i.e. not a pure registration).
#include "ops/linear/projection/nvfp4/nvfp4_shapes.h"
#include "ops/linear/projection/nvfp4/nvfp4_launch.cuh"
#include "ops/linear/kernels/nvfp4/nvfp4_instances.cuh"
#include "ops/linear/projection/nvfp4/glimmer/c1_rowtile.cuh"
#include "ops/linear/projection/nvfp4/glimmer/a16_split_routes.cuh"

namespace ninfer::ops::detail {
namespace {
using Geometry = Nvfp4Geometry<4096, 6656>;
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
    using namespace glimmer_a16;
    if (tokens <= 32) return linear<Geometry, R128T32<4>>;
    if (tokens <= 48) return linear<Geometry, R128Tn<48, 5>>;
    if (tokens <= 64) return linear<Geometry, R128T64<4>>;
    if (tokens <= 80) return linear<Geometry, R128Tn<80, 5>>;
    if (tokens <= 96) return linear<Geometry, R128Tn<96, 5>>;
    if (tokens <= 128) return linear<Geometry, R128T128K64W4<5>>;
    if (tokens <= 256) return linear<Geometry, R128T128<2>>;
    // Prefill chunks.
    if (tokens <= 512) return linear<Geometry, R128T128<1>>;
    if (tokens <= 1024) return linear<Geometry, R128T128<2>>;
    return linear<Geometry, R128T128<1>>;
}

void launch_a16(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t stream) {
    select_a16(x.ne[1])(x, w, y, stream);
}

Nvfp4A4Route select_a4(std::int32_t tokens) {
    if (tokens <= 16) return nvfp4_a4_mma_route<Geometry, T16R64>();
    if (tokens <= 128) return nvfp4_a4_mma_route<Geometry, T32R64>();
    if (tokens <= 192) return nvfp4_a4_mma_route<Geometry, T64R128>();
    if (tokens <= 384) return nvfp4_a4_mma_route<Geometry, T128R128Resident>();
    if (tokens <= 512) return nvfp4_a4_mma_route<Geometry, T128R128Pipelined>();
    return nvfp4_a4_mma_route<Geometry, T128R128Resident>();
}

bool uses_a4(std::int32_t, std::int32_t max_tokens) { return max_tokens >= 9; }
} // namespace

const Nvfp4LinearShape kNvfp4GlimmerN4096K6656{4096, 6656, launch_a16, launch_nvfp4_a4<select_a4>,
                                             uses_a4};
} // namespace ninfer::ops::detail
