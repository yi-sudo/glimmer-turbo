#include "ops/normalization/fused.cpp"
void add_glimmer_fused(ninfer::test::OpSuite& suite) {
    for (int m : {1, 16, 2048}) {
        suite.add("glimmer/residual_add_rmsnorm/D6656/M" + std::to_string(m),
                  [=] { return run(false, 6656, m, false, false, false); });
        suite.add("glimmer/residual_add_rmsnorm/D6656/M" + std::to_string(m) + "/inplace",
                  [=] { return run(false, 6656, m, true, false, false); });
    }
}
