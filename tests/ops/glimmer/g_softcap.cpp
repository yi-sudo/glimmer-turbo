#include "ops/elementwise/logit_softcap.cpp"
void add_glimmer_softcap(OpSuite& suite) {
    for (int t : {1, 16}) {
        suite.add("glimmer/logit_softcap/bf16/V202048xT" + std::to_string(t),
                  [=] { return run<bf16>(202048 * t, 20.f, false, false, false); });
        suite.add("glimmer/logit_softcap/fp32/V202048xT" + std::to_string(t),
                  [=] { return run<std::uint32_t>(202048 * t, 20.f, true, false, false); });
    }
}
