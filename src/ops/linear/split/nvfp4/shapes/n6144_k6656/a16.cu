// Glimmer DFlash-2 drafter q/k/v split, [6144,6656] -> {4096,1024,1024}. A16 schedules copied
// from split/nvfp4/shapes/n14336_k5120/a16.cu, re-instantiated at K=6656 (untuned).
#include "ops/linear/split/nvfp4/shapes/n6144_k6656/launch.h"
#include "core/weight.h"
#include "core/device.h"
#include "ops/linear/kernels/nvfp4/nvfp4_schedule.cuh"
#include "ops/linear/kernels/nvfp4/nvfp4_template_launch.cuh"
#include <cuda_bf16.h>
#include <cstdint>
#include "ops/linear/kernels/nvfp4/nvfp4_instances.cuh"
#include "ops/linear/projection/nvfp4/glimmer/a16_split_routes.cuh"

namespace ninfer::ops::detail::linear_split::nvfp4_n6144_k6656 {
namespace {

void launch_decode(const Tensor& x, const Weight& weight, std::span<const Tensor> outputs,
                   cudaStream_t stream) {
    using Geometry = Nvfp4Geometry<6144, 6656>;
    using Schedule =
        Nvfp4A16GemvSchedule<8, 2, 16, 4, Nvfp4ScaleAccess::StagedRaw, Nvfp4CodeCache::Default, 2>;
    static_assert((4096 % 128) == 0);
    static_assert((1024 % 128) == 0);

    const LinearBf16SegmentedOutput<4096, 1024, 1024> output{
        static_cast<__nv_bfloat16*>(outputs[0].data),
        static_cast<__nv_bfloat16*>(outputs[1].data),
        static_cast<__nv_bfloat16*>(outputs[2].data),
    };
    launch_nvfp4_a16_gemv<Nvfp4ScheduleInstance<Schedule, Geometry::kInputRows>>(
        nvfp4_a16_operands(x, weight), output, LinearIdentityEpilogue{}, stream);
}

void launch_small(const Tensor& x, const Weight& weight, std::span<const Tensor> outputs,
                  cudaStream_t stream) {
    using Schedule = Nvfp4A16SimtSchedule<8, 1, 2, 16, 2, 1, Nvfp4SimtActivationAccess::SharedPhase,
                                          Nvfp4ScaleAccess::Direct, Nvfp4CodeCache::Default, 1,
                                          Nvfp4SimtBlockOrder::RowsContiguous, 1>;
    launch_nvfp4_a16_simt<Nvfp4ScheduleInstance<Schedule, 6656, 2, true>>(
        nvfp4_a16_operands(x, weight),
        LinearBf16SegmentedOutput<4096, 1024, 1024>{
            static_cast<__nv_bfloat16*>(outputs[0].data),
            static_cast<__nv_bfloat16*>(outputs[1].data),
            static_cast<__nv_bfloat16*>(outputs[2].data)},
        LinearIdentityEpilogue{}, stream);
}

} // namespace

void launch_a16(const Tensor& x, const Weight& weight, std::span<const Tensor> outputs,
                cudaStream_t stream) {
    const int tokens = x.ne[1];
    if (tokens == 1) {
        launch_decode(x, weight, outputs, stream);
        return;
    }
    if (tokens <= 2) {
        launch_small(x, weight, outputs, stream);
        return;
    }
    const auto p      = nvfp4_a16_operands(x, weight);
    const auto output = LinearBf16SegmentedOutput<4096, 1024, 1024>{
        static_cast<__nv_bfloat16*>(outputs[0].data), static_cast<__nv_bfloat16*>(outputs[1].data),
        static_cast<__nv_bfloat16*>(outputs[2].data)};
    const auto epilogue = LinearIdentityEpilogue{};
    if (tokens <= 8) {
        launch_nvfp4_a16_sliced_k_mma<Nvfp4ScheduleInstance<Nvfp4SlicedInstance<8, 8, 2>, 6656>>(
            p, output, epilogue, stream);
        return;
    }
    if (tokens <= 16) {
        launch_nvfp4_a16_sliced_k_mma<Nvfp4ScheduleInstance<Nvfp4SlicedInstance<16, 8, 2>, 6656>>(
            p, output, epilogue, stream);
        return;
    }
    if (tokens <= 256) {
        // Batched drafting: the split-K MMA (17..256 columns).
        using namespace glimmer_a16;
        const auto split = [&]<class Schedule>() {
            launch_nvfp4_a16_split_mma<Nvfp4ScheduleInstance<Schedule, 6656>>(p, output, epilogue,
                                                                             stream);
        };
        // Drafter routes from the K8 sweep (split bench, graph, cold L2): BK128 split-3 tiles.
        using T64K128S3  = Nvfp4A16SplitMmaSchedule<128, 64, 4, 2, 3, 3, 1, 128>;
        using T128K128S3 = Nvfp4A16SplitMmaSchedule<128, 128, 4, 2, 2, 3, 1, 128>;
        if (tokens <= 32)
            split.template operator()<R128T32<2>>();
        else if (tokens <= 64 || (tokens > 128 && tokens <= 192))
            split.template operator()<T64K128S3>();
        else
            split.template operator()<T128K128S3>();
        return;
    }
    {
        launch_nvfp4_a16_mma<
            Nvfp4ScheduleInstance<Nvfp4A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>, 6656>>(
            p, output, epilogue, stream);
        return;
    }
}

} // namespace ninfer::ops::detail::linear_split::nvfp4_n6144_k6656
