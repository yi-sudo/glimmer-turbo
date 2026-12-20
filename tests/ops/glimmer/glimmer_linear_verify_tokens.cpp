// Glimmer 1.5 NVFP4 W4A16 projections at DFlash-2 verification extents (33..256 columns) for the
// token-tile-sized routes: q / gate [4096, 6656], o [6656, 4096] and the output head
// [202112, 6656]. Every route boundary is probed on both sides. FP64 oracle through the repo
// projection runner; graph replay at one extent of every new route.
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
    for (int t : tokens) out.push_back({t, CallForm::Policy, ops::LinearPolicy::A16Only});
    for (int t : graph_tokens)
        out.push_back({t, CallForm::Policy, ops::LinearPolicy::A16Only, true});
    return out;
}
} // namespace

int main(int argc, char** argv) {
    Suite suite;
    std::uint32_t seed = 9970;
    static std::vector<std::vector<Invocation>> keep;
    for (auto [n, k] : {std::pair{4096, 6656}, std::pair{6656, 4096}}) {
        keep.push_back(calls({33, 40, 48, 49, 56, 64, 65, 72, 80, 81, 88, 96, 97, 104, 112, 113, 120,
                              128, 129, 160, 192, 193, 256},
                             {48, 64, 80, 96, 128, 160}));
        add_shape(suite, QType::NVFP4, ActivationRecipe::Hashed, make_nvfp4_weight,
                  {n, k, seed++, Comparison::Sampled, false, keep.back()});
    }
    keep.push_back(calls({65, 72, 80, 81, 96, 97, 104, 112, 113, 128}, {80, 96, 112}));
    add_shape(suite, QType::NVFP4, ActivationRecipe::Hashed, make_nvfp4_weight,
              {202112, 6656, seed++, Comparison::Sampled, false, keep.back()});
    return suite.main(argc, argv);
}
