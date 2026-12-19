// Glimmer 1.5 smoke probes: fused gate/up SwiGLU, gate_up [2*19968, 6656].
#include "ops/linear/swiglu/runner.h"
#include <array>
using namespace ninfer;
using namespace ninfer::test::linear_swiglu;
int main(int argc, char** argv) {
    Suite suite;
    constexpr std::array tokens{1, 16, 2048};
    add_profile(suite, {QType::NVFP4, 39936, 6656, 19968, 9301U, ops::LinearPolicy::A16Only}, tokens);
    add_profile(suite, {QType::NVFP4, 39936, 6656, 19968, 9303U, ops::LinearPolicy::AllowA4}, tokens);
    add_profile(suite, {QType::BF16, 39936, 6656, 19968, 9305U, ops::LinearPolicy::A16Only}, tokens);
    add_profile(suite, {QType::FP8_E4M3FN_ROW_BF16, 39936, 6656, 19968, 9307U, ops::LinearPolicy::A16Only}, tokens);
    add_profile(suite, {QType::FP8_E4M3FN_ROW_BF16, 39936, 6656, 19968, 9309U, ops::LinearPolicy::AllowA8}, tokens);
    return suite.main(argc, argv);
}
