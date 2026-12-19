// Glimmer 1.5 smoke probes: linear projection with Glimmer shapes.
#include "ops/linear/projection/runner.h"

#include <utility>
#include <vector>

using namespace ninfer;
using namespace ninfer::test::linear;
using namespace ninfer::test::linear_weights;

namespace {
constexpr std::pair<int, int> kShapes[] = {
    {4096, 6656}, {256, 6656}, {6656, 4096}, {19968, 6656}, {6656, 19968}, {202048, 6656},
    // NVFP4 requires N%128==0; 202112 is the 128-row padded vocabulary (probe only).
    {202112, 6656},
};

std::vector<Invocation> calls(ops::LinearPolicy policy, bool lm_head) {
    std::vector<Invocation> out;
    for (int t : {1, 16, 2048}) {
        if (lm_head && t == 2048) continue; // logits only needed for decode/verify columns
        out.push_back({t, CallForm::Policy, policy});
    }
    return out;
}
} // namespace

int main(int argc, char** argv) {
    Suite suite;
    std::uint32_t seed = 9100;
    for (auto [n, k] : kShapes) {
        const bool lm_head = n >= 200000;
        // NVFP4 W4A16 and W4A4
        if (n % 128 == 0) {
            static std::vector<std::vector<Invocation>> keep;
            keep.push_back(calls(ops::LinearPolicy::A16Only, lm_head));
            add_shape(suite, QType::NVFP4, ActivationRecipe::Hashed, make_nvfp4_weight,
                      {n, k, seed++, Comparison::Sampled, false, keep.back()});
            keep.push_back(calls(ops::LinearPolicy::AllowA4, lm_head));
            add_shape(suite, QType::NVFP4, ActivationRecipe::Hashed, make_nvfp4_weight,
                      {n, k, seed++, Comparison::Sampled, false, keep.back()});
        }
        if (n == 202112) continue;
        static std::vector<std::vector<Invocation>> keep2;
        keep2.push_back(calls(ops::LinearPolicy::A16Only, lm_head));
        add_shape(suite, QType::BF16, ActivationRecipe::Hashed, make_bf16_weight,
                  {n, k, seed++, Comparison::Sampled, false, keep2.back()});
        add_shape(suite, QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::Hashed, make_fp8_weight,
                  {n, k, seed++, Comparison::Sampled, false, keep2.back()});
        keep2.push_back(calls(ops::LinearPolicy::AllowA8, lm_head));
        add_shape(suite, QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::Hashed, make_fp8_weight,
                  {n, k, seed++, Comparison::Sampled, false, keep2.back()});
    }
    return suite.main(argc, argv);
}
