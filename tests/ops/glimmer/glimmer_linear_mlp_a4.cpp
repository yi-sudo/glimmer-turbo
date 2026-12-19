// Glimmer 1.5 text MLP projections (gate / up [19968, 6656] and down [6656, 19968]) on the W4A4
// (AllowA4) policy at every token extent the A4 routes split on: batched decode, DFlash-2
// verification and prompt-prefill chunks. FP64 oracle through the repo projection runner; graph
// replay points at a verification and a prefill extent per shape.
#include "ops/linear/projection/runner.h"

#include <initializer_list>
#include <utility>
#include <vector>

using namespace ninfer;
using namespace ninfer::test::linear;
using namespace ninfer::test::linear_weights;

namespace {
std::vector<Invocation> calls(std::initializer_list<int> tokens,
                              std::initializer_list<int> graph_tokens) {
    std::vector<Invocation> out;
    for (int t : tokens) out.push_back({t, CallForm::Policy, ops::LinearPolicy::AllowA4});
    for (int t : graph_tokens)
        out.push_back({t, CallForm::Policy, ops::LinearPolicy::AllowA4, true});
    return out;
}
} // namespace

int main(int argc, char** argv) {
    Suite suite;
    std::uint32_t seed = 9950;
    static std::vector<std::vector<Invocation>> keep;
    for (auto [n, k] : {std::pair{19968, 6656}, std::pair{6656, 19968}}) {
        keep.push_back(calls({9, 16, 17, 24, 32, 33, 48, 64, 65, 80, 96, 97, 112, 128, 129, 160,
                              192, 193, 224, 256, 257, 300, 384, 385, 512, 513, 777, 1024, 2048},
                             {128, 256, 1024}));
        add_shape(suite, QType::NVFP4, ActivationRecipe::Hashed, make_nvfp4_weight,
                  {n, k, seed++, Comparison::Sampled, false, keep.back()});
    }
    return suite.main(argc, argv);
}
