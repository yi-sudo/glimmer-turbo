#include "ops/linear/glimmer_vision/glimmer_vision_shapes.h"

#include "ops/linear/kernels/bf16/bf16_bias_vector_epilogue.cuh"
#include "ops/linear/kernels/bf16/bf16_mma_epilogue.cuh"
#include "ops/linear/kernels/fp8/native_a16.cuh"
#include "ops/linear/kernels/fp8/native_a16_sliced_k.cuh"

#include <array>
#include <limits>

namespace ninfer::ops::detail {
namespace {

template <class S, int K>
using Static = NativeFp8ScheduleInstance<S, K>;

template <class S, int K>
void sliced(const Tensor& x, const Weight& w, const Tensor& bias, Tensor& y, Mxfp8A8Workspace,
            cudaStream_t stream) {
    launch_native_fp8_a16_sliced_k<Static<S, K>>(
        mxfp8_a16_operands(x, w), LinearBf16Output{static_cast<__nv_bfloat16*>(y.data), w.n},
        LinearBiasEpilogue{static_cast<const __nv_bfloat16*>(bias.data)}, stream);
}

template <class S, int K>
void a16(const Tensor& x, const Weight& w, const Tensor& bias, Tensor& y, Mxfp8A8Workspace,
         cudaStream_t stream) {
    launch_native_fp8_a16_mma<Static<S, K>>(
        mxfp8_a16_operands(x, w), LinearBf16Output{static_cast<__nv_bfloat16*>(y.data), w.n},
        LinearBiasEpilogue{static_cast<const __nv_bfloat16*>(bias.data)}, stream);
}

constexpr int kAllTokens = std::numeric_limits<int>::max();

// K1536: 1536 = 3 * 512, so every sliced-K block size divides K.
constexpr std::array<Mxfp8BiasRoute, 5> kRoutes1536{{
    {8, sliced<NativeFp8A16SlicedKSchedule<32, 8, 4, 128, 2>, 1536>, false},
    {32, sliced<NativeFp8A16SlicedKSchedule<16, 16, 2, 128, 2>, 1536>, false},
    {256, a16<NativeFp8MmaSchedule<32, 32, 128, 16, 16, 2>, 1536>, false},
    {512, a16<NativeFp8MmaSchedule<64, 64, 128, 32, 16, 2>, 1536>, false},
    {kAllTokens, a16<NativeFp8MmaSchedule<64, 128, 128, 32, 32, 2>, 1536>, false},
}};

// K8960 = 70 * 128 = 35 * 256: only 2-warp K slicing (block K 256) divides K.
constexpr std::array<Mxfp8BiasRoute, 5> kRoutes8960{{
    {8, sliced<NativeFp8A16SlicedKSchedule<32, 8, 2, 128, 2>, 8960>, false},
    {32, sliced<NativeFp8A16SlicedKSchedule<16, 16, 2, 128, 2>, 8960>, false},
    {256, a16<NativeFp8MmaSchedule<32, 32, 128, 16, 16, 2>, 8960>, false},
    {512, a16<NativeFp8MmaSchedule<64, 64, 128, 32, 16, 2>, 8960>, false},
    {kAllTokens, a16<NativeFp8MmaSchedule<64, 128, 128, 32, 32, 2>, 8960>, false},
}};

} // namespace

const Mxfp8BiasShape kMxfp8BiasGlimmerVisionN1536K1536{1536, 1536, kRoutes1536, kRoutes1536};
const Mxfp8BiasShape kMxfp8BiasGlimmerVisionN1536K8960{1536, 8960, kRoutes8960, kRoutes8960};

const Mxfp8BiasShape* glimmer_vision_mxfp8_bias_shape(int rows, int k) {
    if (rows == 1536 && k == 1536) return &kMxfp8BiasGlimmerVisionN1536K1536;
    if (rows == 1536 && k == 8960) return &kMxfp8BiasGlimmerVisionN1536K8960;
    return nullptr;
}

} // namespace ninfer::ops::detail
