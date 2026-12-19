#include "ops/rope/rmsnorm_rope.cpp"
void add_glimmer_rope(ninfer::test::OpSuite& suite) {
    constexpr Profile kGlimmer{32, 2, 1.e-5F, 500000.F};
    constexpr Profile kDrafter{32, 8, 1.e-5F, 500000.F};
    for (int width : {1, 2, 16})
        for (int batch : {1, 4})
            suite.add("glimmer/rmsnorm_rope/pair/q32k2/W" + std::to_string(width) + "/B" + std::to_string(batch),
                      [=] { return run_pair_case(width, batch, 262000, 0x9000U + width + batch, false, kGlimmer); });
    for (int t : {1, 16, 2048})
        suite.add("glimmer/rmsnorm_rope/single/k2/T" + std::to_string(t),
                  [=] { return run_single_case(t, 262000, 0x9100U + t, false, kGlimmer); });
    for (int batch : {1, 4})
        suite.add("glimmer/rmsnorm_rope/drafter/pair/q32k8/W16/B" + std::to_string(batch),
                  [=] { return run_pair_case(16, batch, 262000, 0x9200U + batch, false, kDrafter); });
}
