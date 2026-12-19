#include "ops/linear/glimmer_vision/glimmer_vision_shapes.h"
#include "ops/linear/kernels/bf16/bf16_mma_epilogue.cuh"
#include "ops/linear/projection/bf16/bf16_launch.cuh"

namespace ninfer::ops::detail {
namespace {

// ---- N1536 K1176 (patch embedding; K tail 1176 = 18 * 64 + 24, as the Spark K1176 instance) ----
template <class Schedule>
using Tail1176 = Bf16KTailSchedule<Bf16ScheduleInstance<Schedule, 1176>>;
using PGemv    = Tail1176<Bf16A16GemvSchedule<4, 1, 1, 8, 4, Bf16ActivationAccess::Direct,
                                              Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1,
                                              1, 4, 2>>;
using PS8      = Tail1176<Bf16A16SlicedKMmaSchedule<16, 8, 4, 64, 2>>;
using PM32     = Tail1176<Bf16A16MmaSchedule<32, 32, 128, 16, 8, 2, 2, Cache::cg, Cache::cg,
                                             Bf16MmaFragmentPipeline::PingPong,
                                             Bf16MmaRaster::TokenFast>>;
using PT32     = Tail1176<Bf16A16TmaMmaSchedule<64, 32, 64, 32, 16, 3, 2>>;
using PT64     = Tail1176<Bf16A16TmaMmaSchedule<64, 64, 64, 32, 16, 3, 2>>;
using PMid128  = Tail1176<Bf16A16TmaMmaSchedule<64, 128, 64, 32, 32, 3, 1>>;
using PT128    = Tail1176<Bf16A16TmaMmaSchedule<128, 128, 64, 64, 32, 3, 1>>;
using PT256    = Tail1176<Bf16A16TmaMmaSchedule<128, 256, 64, 64, 64, 2, 1>>;

template <class Schedule>
void warp(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    launch_bf16_a16_tma_mma<Schedule>(
        bf16_a16_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), weight.n},
        Bf16MmaWarpStoreEpilogue{}, stream);
}

// ---- N4096 K6144 (adapter fc1) ----
template <class S>
using Static6144 = Bf16ScheduleInstance<S, 6144>;
using AGemv =
    Static6144<Bf16A16GemvSchedule<8, 4, 1, 8, 4, Bf16ActivationAccess::Direct,
                                   Bf16WeightCache::Default, Bf16PhaseOrder::RowSwizzled, 1, 1, 4,
                                   2>>;
using ASmall  = Static6144<Bf16A16SlicedKMmaSchedule<16, 32, 16, 32, 2, Cache::cg, Cache::cg, 1,
                                                     3, Bf16MmaRaster::TokenFast>>;
using AMedium = Static6144<Bf16A16SlicedKMmaSchedule<64, 32, 8, 32, 2, Cache::cg, Cache::cg, 1,
                                                     11, Bf16MmaRaster::TokenFast>>;
using AWide   = Static6144<Bf16A16SlicedKMmaSchedule<32, 64, 8, 32, 2, Cache::cg, Cache::cg, 1,
                                                     11, Bf16MmaRaster::TokenFast, true>>;
using ABulk   = Static6144<Bf16A16TmaMmaSchedule<128, 128, 64, 64, 32, 3, 1>>;

// ---- N6656 K4096 (vision projection; 6656 = 52 * 128) ----
template <class S>
using Static4096 = Bf16ScheduleInstance<S, 4096>;
using JGemv =
    Static4096<Bf16A16GemvSchedule<16, 4, 2, 4, 4, Bf16ActivationAccess::Direct,
                                   Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1, 1, 4,
                                   2>>;
using JMma32 = Static4096<Bf16A16MmaSchedule<32, 16, 128, 16, 8, 3, 2, Cache::cg, Cache::cg,
                                             Bf16MmaFragmentPipeline::PingPong,
                                             Bf16MmaRaster::TokenFast>>;
using JT64   = Static4096<Bf16A16TmaMmaSchedule<64, 64, 64, 32, 16, 3, 2, Bf16MmaRaster::RowFast,
                                                1, 3>>;
using JBulk  = Static4096<Bf16A16TmaMmaSchedule<128, 128, 64, 64, 32, 2, 1,
                                                Bf16MmaRaster::Grouped, 4, 2>>;

} // namespace

Bf16Launch select_bf16_glimmer_vision_n1536_k1176(std::int32_t tokens) {
    if (tokens <= 1) return launch_bf16_gemv<PGemv>;
    if (tokens <= 16) return launch_bf16_sliced_k_mma<PS8>;
    if (tokens <= 32) return launch_bf16_mma<PM32>;
    if (tokens <= 128) return launch_bf16_tma_mma<PT32>;
    if (tokens <= 192) return launch_bf16_tma_mma<PT64>;
    if (tokens <= 256) return warp<PMid128>;
    if (tokens <= 512) return warp<PT128>;
    return warp<PT256>;
}

Bf16Launch select_bf16_glimmer_vision_n4096_k6144(std::int32_t tokens) {
    if (tokens == 1) return launch_bf16_gemv<AGemv>;
    if (tokens <= 64) return launch_bf16_sliced_k_mma<ASmall>;
    if (tokens <= 96) return launch_bf16_sliced_k_mma<AMedium>;
    if (tokens <= 128) return launch_bf16_sliced_k_mma<AWide>;
    return warp<ABulk>;
}

Bf16Launch select_bf16_glimmer_vision_n6656_k4096(std::int32_t tokens) {
    if (tokens == 1) return launch_bf16_gemv<JGemv>;
    if (tokens <= 32) return launch_bf16_mma<JMma32>;
    if (tokens <= 320) return launch_bf16_tma_mma<JT64, Bf16MmaWarpStoreEpilogue>;
    return launch_bf16_tma_mma<JBulk, Bf16MmaWarpStoreEpilogue>;
}

} // namespace ninfer::ops::detail
