// Glimmer 1.5 DFlash-2 drafter: Q8 projections of the dynamic grouped conv add (o_proj
// [6656,4096] and down_proj [6656,19968]) at 17..512 columns, on the split-K W8A16 MMA.
#include "ops/dynamic_grouped_conv/add/glimmer_q8.h"
#include "core/device.h"
#include "ops/linear/kernels/q8/q8_a16_split_mma.cuh"
#include "ops/linear/kernels/q8/q8_launch.h"

#include <stdexcept>

namespace ninfer::ops::detail::dynamic_grouped_conv::add {
namespace {
// <rows, tokens, warp rows, warp tokens, BK, stages, K splits (cluster size), min CTAs/SM>
template <int Rows, int Tokens, int WR, int WT, int BK, int St, int Sp, int Mb = 1>
using Q = Q8A16SplitMmaSchedule<Rows, Tokens, WR, WT, BK, St, Sp, Mb>;

template <class Schedule>
void run(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    launch_q8_a16_split_mma<Schedule>(
        q8_linear_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
        LinearIdentityEpilogue{}, stream);
    CUDA_CHECK(cudaGetLastError());
}

// Routes chosen with the official conv-add bench (cold L2, CUDA graph); see the K8 record.
Q8Launch select(int input_rows, int columns) {
    if (columns <= 32) return run<Q<128, 32, 8, 1, 128, 3, 3>>;
    if (columns <= 48) return run<Q<128, 48, 8, 1, 128, 3, 3>>;
    if (columns <= 64)
        return input_rows == 4096 ? run<Q<128, 64, 8, 1, 128, 3, 2>>
                                  : run<Q<64, 64, 4, 1, 128, 4, 3>>;
    if (columns <= 96) return run<Q<128, 96, 8, 1, 128, 2, 3>>;
    return run<Q<128, 128, 8, 1, 128, 2, 3>>;
}
} // namespace

bool glimmer_q8_split_route(int hidden, int input_rows, int columns) {
    if (hidden != 6656 || columns < 17 || columns > 512) return false;
    if (input_rows == 19968) return true;
    // o_proj: 129..192 columns stay on the previous route (faster there in the K8 sweep).
    return input_rows == 4096 && (columns <= 128 || columns > 192);
}

void launch_glimmer_q8_split(const Tensor& x, const Weight& weight, Tensor& out,
                             cudaStream_t stream) {
    select(x.ne[0], x.ne[1])(x, weight, out, stream);
}
} // namespace ninfer::ops::detail::dynamic_grouped_conv::add
