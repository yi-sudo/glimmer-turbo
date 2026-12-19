#include "ops/normalization/rmsnorm.cpp"
void add_glimmer_rmsnorm(ninfer::test::OpSuite& suite) {
    using namespace ninfer::test::norm;
    struct E { const char* name; bool offset; float eps; };
    // input/pre-ff norms (1+w, 1e-5), post norms (1+w, 1e-8), final norm (w, 1e-5)
    for (auto e : {E{"in_preff_1pw_eps1e-5", true, 1e-5F}, E{"post_1pw_eps1e-8", true, 1e-8F},
                   E{"final_w_eps1e-5", false, 1e-5F}})
        for (int t : {1, 16, 2048})
            suite.add(std::string("glimmer/rmsnorm/D6656/") + e.name + "/T" + std::to_string(t),
                      [=] { return run_case("glimmer rmsnorm D6656", {6656, 1, t}, e.offset,
                                            7000U + t, 4.F, 0, false, 0, false, e.eps); });
    // weightless per-head Q/K norm on NoPE global layers (weight=ones uses plain gain)
    for (int heads : {32, 2})
        for (int t : {1, 16, 2048})
            suite.add("glimmer/rmsnorm/qk_head/D128/H" + std::to_string(heads) + "/T" + std::to_string(t),
                      [=] { return run_case("glimmer qk rmsnorm", {128, heads, t}, false,
                                            7100U + t, 4.F, 0, false, 0, false, 1e-5F); });
}
