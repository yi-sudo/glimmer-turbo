// Glimmer 1.5 / DFlash-2 drafter MLP gate_up SwiGLU at 17..256 columns (split-K MMA, FP64 oracle).
#include "ops/linear/swiglu/runner.h"
#include <array>
using namespace ninfer;
using namespace ninfer::test::linear_swiglu;
int main(int argc, char** argv) {
    Suite suite;
    constexpr std::array a16_tokens{17, 24, 32, 33, 64, 65, 112, 128, 129, 200, 256};
    constexpr std::array graph_tokens{112};
    add_profile(suite, {QType::NVFP4, 39936, 6656, 19968, 9811U, ops::LinearPolicy::A16Only}, a16_tokens, graph_tokens);
    return suite.main(argc, argv);
}
