#pragma once
// Glimmer W4A16 projection routes on the split-K NVFP4 MMA (17..256 columns: batched decode and
// DFlash-2 verification). Named schedules shared by the Glimmer shape registrations.
#include "ops/linear/kernels/nvfp4/nvfp4_a16_split_mma.cuh"
#include "ops/linear/projection/nvfp4/nvfp4_launch.cuh"

namespace ninfer::ops::detail::glimmer_a16 {
// <rows, tokens, warp rows, warp tokens, stages, K splits (cluster size), min CTAs/SM, BK>
template <int Splits>
using R128T32 = Nvfp4A16SplitMmaSchedule<128, 32, 4, 2, 3, Splits, 1, 128>;
template <int Splits>
using R128T64 = Nvfp4A16SplitMmaSchedule<128, 64, 4, 2, 3, Splits, 1, 128>;
template <int Splits>
using R128T128 = Nvfp4A16SplitMmaSchedule<128, 128, 4, 2, 2, Splits, 1, 128>;
using R64T16S8 = Nvfp4A16SplitMmaSchedule<64, 16, 4, 1, 4, 8, 1, 64>;
template <int Splits>
using R64T32   = Nvfp4A16SplitMmaSchedule<64, 32, 4, 1, 4, Splits, 1, 64>;
using R64T64S4 = Nvfp4A16SplitMmaSchedule<64, 64, 4, 1, 4, 4, 1, 64>;
// Token tiles sized to the verify-row ranges of DFlash-2 rounds (adaptive drafts give 65..112
// rows): a 64- or 128-wide tile spends up to half of its MMAs on zero-filled columns there.
// Four warps stacked along rows (each warp holds every token of the tile), BK 64, four stages.
template <int Tokens, int Splits>
using R128Tn = Nvfp4A16SplitMmaSchedule<128, Tokens, 4, 1, 4, Splits, 1, 64>;
template <int Splits>
using R128T96 = Nvfp4A16SplitMmaSchedule<128, 96, 4, 2, 4, Splits, 1, 64>;
template <int Splits>
using R128T128K64 = Nvfp4A16SplitMmaSchedule<128, 128, 4, 2, 4, Splits, 1, 64>;
template <int Splits>
using R128T128K64W4 = Nvfp4A16SplitMmaSchedule<128, 128, 4, 1, 3, Splits, 1, 64>;
// Output head: BK 128, one CTA per row tile and token tile.
template <int Tokens, int Stages>
using HeadTn = Nvfp4A16SplitMmaSchedule<128, Tokens, 4, 1, Stages, 1, 1, 128>;

template <class Geometry, class Schedule>
void linear(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t stream) {
    launch_nvfp4_a16_split_mma<Nvfp4ScheduleInstance<Schedule, Geometry::kInputRows>>(
        nvfp4_a16_operands(x, w), LinearBf16Output{static_cast<__nv_bfloat16*>(y.data), w.n},
        LinearIdentityEpilogue{}, stream);
}
} // namespace ninfer::ops::detail::glimmer_a16
