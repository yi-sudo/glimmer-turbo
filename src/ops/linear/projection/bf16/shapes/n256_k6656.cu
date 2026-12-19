// Glimmer DFlash-2 selector hidden projection [256,6656] (BF16, unquantized). Schedules copied from
// n256_k5120 and re-instantiated at K=6656; untuned. The T<=76 sliced-K schedule is changed from
// 16 K-warps (kBlockK 1024, which does not divide 6656 = 13 * 512) to 8 K-warps (kBlockK 512).
#include "ops/linear/kernels/bf16/bf16_instances.cuh"
#include "ops/linear/projection/bf16/bf16_shapes.h"
#include "ops/linear/projection/bf16/bf16_launch.cuh"

namespace ninfer::ops::detail {
Bf16Launch select_bf16_n256_k6656(std::int32_t tokens) {
    if (tokens <= 76)
        return launch_bf16_sliced_k_mma<
            Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 8, 8>, 6656>>;
    if (tokens <= 160)
        return launch_bf16_sliced_k_mma<
            Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 16, 8>, 6656>>;
    if (tokens <= 640) return launch_bf16_mma<Bf16ScheduleInstance<Bf16A16MmaR32T32K256S3, 6656>>;
    if (tokens <= 1024) return launch_bf16_mma<Bf16ScheduleInstance<Bf16A16MmaR32T32K128S3, 6656>>;
    if (tokens <= 1280)
        return launch_bf16_tma_mma<Bf16ScheduleInstance<Bf16A16TmaR64T32K64S3, 6656>>;
    return launch_bf16_tma_mma<Bf16ScheduleInstance<Bf16A16TmaR64T64K128S2, 6656>>;
}
} // namespace ninfer::ops::detail
