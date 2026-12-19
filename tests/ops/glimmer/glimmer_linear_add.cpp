// Glimmer 1.5 smoke probes: residual += W x for o_proj [6656,4096] and down [6656,19968].
#include "ops/linear/add/runner.h"
#include <array>
using namespace ninfer;
using namespace ninfer::test::linear_add;
int main(int argc, char** argv) {
    Suite suite;
    static const std::array a16{Invocation{.tokens = 1, .policy = ops::LinearPolicy::A16Only},
                                Invocation{.tokens = 16, .policy = ops::LinearPolicy::A16Only},
                                Invocation{.tokens = 2048, .policy = ops::LinearPolicy::A16Only}};
    static const std::array a4{Invocation{.tokens = 1, .policy = ops::LinearPolicy::AllowA4},
                               Invocation{.tokens = 16, .policy = ops::LinearPolicy::AllowA4},
                               Invocation{.tokens = 2048, .policy = ops::LinearPolicy::AllowA4}};
    static const std::array a8{Invocation{.tokens = 1, .policy = ops::LinearPolicy::AllowA8},
                               Invocation{.tokens = 16, .policy = ops::LinearPolicy::AllowA8},
                               Invocation{.tokens = 2048, .policy = ops::LinearPolicy::AllowA8}};
    std::uint32_t seed = 9501;
    for (int k : {4096, 19968}) {
        const auto add = [&](QType q, std::span<const Invocation> inv) {
            add_cases(suite, q, InvocationCase{.n = 6656, .k = k, .seed = seed++, .invocations = inv,
                                               .fixture = FixturePattern::Hashed,
                                               .rows = Samples::Uniform32, .columns = Samples::BoundarySeven});
        };
        add(QType::NVFP4, a16);
        add(QType::NVFP4, a4);
        add(QType::BF16, a16);
        add(QType::FP8_E4M3FN_ROW_BF16, a16);
        add(QType::FP8_E4M3FN_ROW_BF16, a8);
    }
    return suite.main(argc, argv);
}
