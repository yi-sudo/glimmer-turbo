// Non-RDC translation unit (like nvfp4_a4_tma.cu): the TMA kernel's register allocation stays local.
#include "ops/linear/projection/nvfp4/glimmer/a4_tma_prefill.h"
#include "ops/linear/kernels/nvfp4/nvfp4_a4_tma.cuh"

namespace ninfer::ops::detail::glimmer_a4_prefill {
namespace {
template <int K>
using Schedule = Nvfp4ScheduleInstance<
    Nvfp4A4TmaMmaSchedule<256, 3, 1, CU_TENSOR_MAP_L2_PROMOTION_L2_128B>, K>;

template <int K>
void launch(const Weight& weight, Tensor& out, Nvfp4A4Workspace scratch, int tokens,
            cudaStream_t stream) {
    launch_nvfp4_a4_tma_mma<Schedule<K>>(
        nvfp4_a4_operands(weight, scratch, tokens, Nvfp4ScaleLayout::Tiled256),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), weight.n},
        LinearIdentityEpilogue{}, stream);
}
} // namespace

void gate_up(const Weight& weight, Tensor& out, Nvfp4A4Workspace scratch, int tokens,
             cudaStream_t stream) {
    launch<6656>(weight, out, scratch, tokens, stream);
}

void down(const Weight& weight, Tensor& out, Nvfp4A4Workspace scratch, int tokens,
          cudaStream_t stream) {
    launch<19968>(weight, out, scratch, tokens, stream);
}
} // namespace ninfer::ops::detail::glimmer_a4_prefill
