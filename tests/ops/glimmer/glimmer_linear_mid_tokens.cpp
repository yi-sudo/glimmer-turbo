// Glimmer 1.5 NVFP4 W4A16 projections at the token extents of batched decode and DFlash-2
// verification (17..256 columns) and prompt-prefill chunks (up to 2048 columns), where the split-K MMA routes are selected. FP64 oracle through
// the repo projection runner; one graph-replay point per shape.
#include "ops/linear/projection/runner.h"

#include <initializer_list>
#include <utility>
#include <vector>

using namespace ninfer;
using namespace ninfer::test::linear;
using namespace ninfer::test::linear_weights;

namespace {
std::vector<Invocation> calls(std::initializer_list<int> tokens, int graph_tokens) {
    std::vector<Invocation> out;
    for (int t : tokens) out.push_back({t, CallForm::Policy, ops::LinearPolicy::A16Only});
    out.push_back({graph_tokens, CallForm::Policy, ops::LinearPolicy::A16Only, true});
    return out;
}
} // namespace

int main(int argc, char** argv) {
    Suite suite;
    std::uint32_t seed = 9900;
    static std::vector<std::vector<Invocation>> keep;
    // Target attention projections (q, gate / k, v / o) and the DFlash-2 drafter projections.
    for (auto [n, k] : {std::pair{4096, 6656}, std::pair{256, 6656}, std::pair{6656, 4096},
                        std::pair{1024, 6656}, std::pair{6656, 33280}}) {
        keep.push_back(calls({9, 16, 17, 24, 32, 33, 48, 64, 65, 96, 112, 128, 129, 160, 200, 256},
                             128));
        add_shape(suite, QType::NVFP4, ActivationRecipe::Hashed, make_nvfp4_weight,
                  {n, k, seed++, Comparison::Sampled, false, keep.back()});
    }
    // Target attention projections at prompt-prefill chunk extents.
    for (auto [n, k] : {std::pair{4096, 6656}, std::pair{256, 6656}, std::pair{6656, 4096}}) {
        keep.push_back(calls({257, 300, 512, 513, 777, 1024, 1025, 1500, 2048}, 1024));
        add_shape(suite, QType::NVFP4, ActivationRecipe::Hashed, make_nvfp4_weight,
                  {n, k, seed++, Comparison::Sampled, false, keep.back()});
    }
    // Output head (202048 vocabulary rows padded to 202112).
    keep.push_back(calls({16, 17, 64, 112, 128, 129, 256}, 128));
    add_shape(suite, QType::NVFP4, ActivationRecipe::Hashed, make_nvfp4_weight,
              {202112, 6656, seed++, Comparison::Sampled, false, keep.back()});
    return suite.main(argc, argv);
}
