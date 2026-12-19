#include "ops/elementwise/residual_add.cpp"
void add_glimmer_resadd(ninfer::test::OpSuite& suite) {
    for (int t : {1, 16, 2048})
        suite.add("glimmer/residual_add/D6656/T" + std::to_string(t),
                  [=] { return run_case("glimmer residual_add", 6656, t, 7200U + t); });
}
