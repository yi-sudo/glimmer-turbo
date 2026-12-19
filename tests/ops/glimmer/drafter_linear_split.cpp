// DFlash-2 drafter fused q/k/v: one NVFP4 [6144,6656] parent split into q(4096), k(1024), v(1024).
#include "ops/linear/split/runner.h"
#include "ninfer/ops/linear_split.h"
using namespace ninfer;
using namespace ninfer::test;
using namespace ninfer::test::linear_split;
int main(int argc, char** argv) {
    Suite suite;
    constexpr ReductionCriterion a16{1.0 / 256.0, 1.0 / 256.0, 2.0 / 256.0};
    const std::vector<int> segments{4096, 1024, 1024};
    const std::vector<Region> regions{{0, 4096}, {4096, 1024}, {5120, 1024}};
    quantized_weight::PatternedWeightOptions options{.weight_scale = 0.125F, .input_scale = 3.5F};
    Profile profile{6656, {{QType::NVFP4, 6144, 9601U, options}}, segments, regions, a16, 1.0 / 256.0,
                    Binding::Nvfp4Inputs};
    std::vector<Invocation> calls;
    for (int t : {1, 2, 8, 16, 60, 2048}) calls.push_back({.t = t, .input_seed = 9603U, .sample_rows = 31});
    add_profile(suite, profile, std::move(calls));
    return suite.main(argc, argv);
}
