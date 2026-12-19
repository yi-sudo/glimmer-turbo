// Glimmer 1.5 / DFlash-2 drafter MLP: NVFP4 gate_up [2*19968, 6656] fused SwiGLU (FP64 oracle).
#include "ops/linear/swiglu/runner.h"
#include <array>
using namespace ninfer;
using namespace ninfer::test::linear_swiglu;
int main(int argc, char** argv) {
    Suite suite;
    constexpr std::array a16_tokens{1, 2, 4, 8, 16, 33, 60, 200, 2048};
    constexpr std::array a4_tokens{1, 16, 60, 200, 2048};
    constexpr std::array graph_tokens{1, 16};
    add_profile(suite, {QType::NVFP4, 39936, 6656, 19968, 9801U, ops::LinearPolicy::A16Only}, a16_tokens, graph_tokens);
    // A4 (not what the drafter runs: its MLP is W4A16): the dense token sees ~0.10 relative
    // noise per A4 projection (see drafter_linear_projection), compounded by two projections and the
    // product, so the K=5120-calibrated 0.16 limits are doubled (a real fault is O(1)).
    add_profile(suite, {QType::NVFP4, 39936, 6656, 19968, 9803U, ops::LinearPolicy::AllowA4, 0.0f, 2.0},
                a4_tokens);
    return suite.main(argc, argv);
}
