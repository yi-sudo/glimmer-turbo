// DFlash-2 drafter linear shapes (Glimmer 1.5): FP64-oracle checks through the repo projection runner.
//   NVFP4 [6656,33280]  feature projection fc (5 target taps x 6656), A16 (and A4 for the quantizer K)
//   NVFP4 [1024,6656]   context K / V projection (8 KV heads x 128)
//   BF16  [256,6656]    candidate-selector hidden projection (selector_rank 256, unquantized)
#include "ops/linear/projection/runner.h"

#include <utility>
#include <vector>

using namespace ninfer;
using namespace ninfer::test::linear;
using namespace ninfer::test::linear_weights;

namespace {
std::vector<Invocation> calls(ops::LinearPolicy policy, std::initializer_list<int> tokens) {
    std::vector<Invocation> out;
    for (int t : tokens) out.push_back({t, CallForm::Policy, policy});
    return out;
}
} // namespace

int main(int argc, char** argv) {
    Suite suite;
    std::uint32_t seed = 9700;
    static std::vector<std::vector<Invocation>> keep;
    for (auto [n, k] : {std::pair{6656, 33280}, std::pair{1024, 6656}}) {
        keep.push_back(calls(ops::LinearPolicy::A16Only, {1, 16, 2048}));
        add_shape(suite, QType::NVFP4, ActivationRecipe::Hashed, make_nvfp4_weight,
                  {n, k, seed++, Comparison::Sampled, false, keep.back()});
        keep.push_back(calls(ops::LinearPolicy::AllowA4, {1, 16, 2048}));
        add_shape(suite, QType::NVFP4, ActivationRecipe::Hashed, make_nvfp4_weight,
                  {n, k, seed++, Comparison::Sampled, false, keep.back()});
    }
    keep.push_back(calls(ops::LinearPolicy::A16Only, {1, 16, 60, 2048}));
    add_shape(suite, QType::BF16, ActivationRecipe::Hashed, make_bf16_weight,
              {256, 6656, seed++, Comparison::Sampled, false, keep.back()});
    return suite.main(argc, argv);
}
