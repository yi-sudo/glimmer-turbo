// Glimmer 1.5 / DFlash-2 shared output head: NVFP4 [202112, 6656] (the 202048-token vocabulary
// padded to a multiple of 128 rows; rows >= 202048 never participate), A16, top-16 candidates.
// There is no NVFP4 top-k producer of its own: this reuses the NVFP4 A16 MMA contraction with the
// existing top-k panel epilogue (the same composition the FP8 "large" route uses). Schedules are
// copied from the NVFP4 swiglu/linear MMA instances and are not tuned. Every column extent uses
// the MMA route; there is no sliced-K small-T producer.
#include "ops/linear/topk/dispatch.h"
#include "ops/linear/topk/epilogue.cuh"
#include "ops/linear/kernels/nvfp4/nvfp4_template_launch.cuh"

namespace ninfer::ops::detail {
namespace {
template <class Schedule>
void run(const Tensor& hidden, const Weight& head, const Tensor* map,
         const LinearTopKWorkspace& workspace, cudaStream_t stream) {
    const TopKHeadOutput out{static_cast<std::uint64_t*>(workspace.partial_keys.data),
                             map ? static_cast<const int*>(map->data) : nullptr,
                             workspace.producer_groups, workspace.row_begin,
                             kLinearTopKGlimmerValidRows};
    launch_nvfp4_a16_mma<Nvfp4ScheduleInstance<Schedule, kLinearTopKGlimmerHidden>>(
        nvfp4_a16_operands(hidden, head), out, TopKPanelEpilogue<64, true>{}, stream);
}

using T32  = Nvfp4A16MmaSchedule<64, 32, 128, 32, 16, 1, 3>;
using T64  = Nvfp4A16MmaSchedule<64, 64, 64, 64, 16, 2, 2>;
using T128 = Nvfp4A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>;
} // namespace

LinearTopKPlan select_topk_nvfp4_n202112_k6656(int columns) {
    // Small extents keep every row in one window; wider ones bound the candidate scratch.
    const int window = columns <= 32 ? 0 : 32768;
    if (columns <= 32) return {run<T32>, T32::kBlockRows, window};
    if (columns <= 64) return {run<T64>, T64::kBlockRows, window};
    return {run<T128>, T128::kBlockRows, window};
}
} // namespace ninfer::ops::detail
