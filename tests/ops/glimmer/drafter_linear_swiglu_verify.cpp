// Glimmer 1.5 / DFlash-2 drafter MLP gate_up SwiGLU at the token-tile-sized drafting extents
// (33..128 columns): both sides of every route boundary, FP64 oracle, graph replay per new route.
#include "ops/linear/swiglu/runner.h"
#include <array>
using namespace ninfer;
using namespace ninfer::test::linear_swiglu;
int main(int argc, char** argv) {
    Suite suite;
    constexpr std::array a16_tokens{33, 40, 48, 49, 64, 65, 72, 80, 81, 88, 96, 97, 104, 112, 113, 128};
    constexpr std::array graph_tokens{48, 80, 96, 112};
    add_profile(suite, {QType::NVFP4, 39936, 6656, 19968, 9812U, ops::LinearPolicy::A16Only}, a16_tokens, graph_tokens);
    return suite.main(argc, argv);
}
