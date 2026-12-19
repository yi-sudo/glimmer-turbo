#include "ops/linear/bias/nvfp4_mul/launch.cuh"
#include "ops/linear/glimmer_vision/glimmer_vision_shapes.h"
#include "ops/linear/kernels/nvfp4/nvfp4_instances.cuh"

namespace ninfer::ops::detail {
namespace {
// fc1: N8960 (70 * 128 rows) K1536 (3 * 512, 12 * 128).
constexpr int kK = 1536;
using DecodeOne  = Nvfp4ScheduleInstance<
     Nvfp4A16GemvSchedule<4, 2, 16, 4, Nvfp4ScaleAccess::StagedRaw, Nvfp4CodeCache::Default, 2>, kK>;
using Route0 = Nvfp4ScheduleInstance<Nvfp4SlicedInstance<8, 8, 2>, kK>;
using Route1 = Nvfp4ScheduleInstance<Nvfp4SlicedInstance<16, 4, 2>, kK>;
using Route2 = Nvfp4ScheduleInstance<Nvfp4SlicedInstance<32, 4, 2>, kK>;
using Route4 = Nvfp4ScheduleInstance<
    Nvfp4A16MmaSchedule<32, 32, 128, 16, 16, 2, 2, Cache::cg, Cache::cg,
                        Nvfp4MmaFragmentPipeline::PingPong, true>, kK>;
using Route5 = Nvfp4ScheduleInstance<
    Nvfp4A16MmaSchedule<64, 64, 128, 16, 32, 2, 2, Cache::cg, Cache::cg,
                        Nvfp4MmaFragmentPipeline::PingPong, true>, kK>;
using Route6 =
    Nvfp4ScheduleInstance<Nvfp4A16MmaSchedule<128, 128, 64, 32, 64, 2, 2, Cache::cg, Cache::cg,
                                              Nvfp4MmaFragmentPipeline::PingPong, true, 0>,
                          kK>;
} // namespace

std::optional<Nvfp4MulBiasRoute> glimmer_vision_nvfp4_mul_bias_route(int rows, int k, int tokens) {
    if (rows != 8960 || k != kK) return std::nullopt;
    if (tokens == 1) return Nvfp4MulBiasRoute{nvfp4_mul_bias_gemv<DecodeOne>, false};
    if (tokens <= 8) return Nvfp4MulBiasRoute{nvfp4_mul_bias_sliced<Route0>, true};
    if (tokens <= 16) return Nvfp4MulBiasRoute{nvfp4_mul_bias_sliced<Route1>, true};
    if (tokens <= 32) return Nvfp4MulBiasRoute{nvfp4_mul_bias_sliced<Route2>, true};
    if (tokens <= 96) return Nvfp4MulBiasRoute{nvfp4_mul_bias_mma<Route4>, true};
    if (tokens <= 192) return Nvfp4MulBiasRoute{nvfp4_mul_bias_mma<Route5>, true};
    return Nvfp4MulBiasRoute{nvfp4_mul_bias_mma<Route6>, true};
}

} // namespace ninfer::ops::detail
