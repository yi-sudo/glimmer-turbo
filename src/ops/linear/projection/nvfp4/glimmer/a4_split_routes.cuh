#pragma once
// Glimmer W4A4 projection routes on the pipelined / split-K NVFP4 A4 MMA (medium token extents:
// batched DFlash-2 verification and short prefill chunks). Named schedules shared by the Glimmer
// MLP shape registrations.
#include "ops/linear/kernels/nvfp4/nvfp4_a4_split_mma.cuh"
#include "ops/linear/projection/nvfp4/nvfp4_launch.cuh"

namespace ninfer::ops::detail::glimmer_a4 {
// <tokens, rows, BK, warps over tokens, warps over rows, stages, K splits (cluster size),
//  min CTAs/SM>
template <int Tokens, int Rows, int BlockK, int WarpsTokens, int WarpsRows, int Stages,
          int Splits = 1, int MinBlocks = 1>
using Schedule = Nvfp4A4SplitMmaSchedule<Tokens, Rows, BlockK, WarpsTokens, WarpsRows, Stages,
                                         Splits, MinBlocks>;

template <class Geometry, class Schedule>
void linear(const Weight& w, Tensor& y, Nvfp4A4Workspace workspace, int tokens,
            cudaStream_t stream) {
    launch_nvfp4_a4_split_mma<Nvfp4ScheduleInstance<Schedule, Geometry::kInputRows>>(
        nvfp4_a4_operands(w, workspace, tokens, Nvfp4ScaleLayout::RowMajor),
        LinearBf16Output{static_cast<__nv_bfloat16*>(y.data), w.n}, LinearIdentityEpilogue{},
        stream);
}

template <class Geometry, class Schedule>
constexpr Nvfp4A4Route route() {
    return {linear<Geometry, Schedule>, Nvfp4ScaleLayout::RowMajor};
}
} // namespace ninfer::ops::detail::glimmer_a4
