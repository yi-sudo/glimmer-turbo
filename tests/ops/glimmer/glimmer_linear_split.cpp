// Glimmer 1.5 smoke probes: one [8704,6656] parent split into q(4096), k(256), v(256), gate(4096).
#include "ops/linear/split/runner.h"
#include "ninfer/ops/linear_split.h"
using namespace ninfer;
using namespace ninfer::test;
using namespace ninfer::test::linear_split;
int main(int argc, char** argv) {
    Suite suite;
    using Policy = ops::LinearPolicy;
    constexpr ReductionCriterion a16{1.0 / 256.0, 1.0 / 256.0, 2.0 / 256.0};
    const std::vector<int> segments{4096, 256, 256, 4096};
    const std::vector<Region> regions{{0, 4096}, {4096, 256}, {4352, 256}, {4608, 4096}};
    struct F { QType type; Binding binding; };
    for (auto [type, binding] : {F{QType::NVFP4, Binding::Nvfp4Inputs}, F{QType::BF16, Binding::Direct},
                                 F{QType::FP8_E4M3FN_ROW_BF16, Binding::ProjectionInputs}}) {
        quantized_weight::PatternedWeightOptions options{};
        if (type == QType::NVFP4) options = {.weight_scale = 0.125F, .input_scale = 3.5F};
        Profile profile{6656, {{type, 8704, 9401U, options}}, segments, regions, a16, 1.0 / 256.0, binding};
        std::vector<Invocation> calls;
        for (int t : {1, 16, 2048}) calls.push_back({.t = t, .input_seed = 9403U, .sample_rows = 31});
        if (type == QType::NVFP4)
            for (int t : {1, 16, 2048})
                calls.push_back({.t = t, .policy = Policy::AllowA4, .input_seed = 9403U, .sample_rows = 31});
        add_profile(suite, profile, std::move(calls));
    }
    return suite.main(argc, argv);
}
