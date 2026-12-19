#include "ops/elementwise/sigmoid_mul.cpp"
void add_glimmer_sigmoid(ninfer::test::OpSuite& suite) {
    for (int t : {1, 16, 2048})
        suite.add("glimmer/sigmoid_mul/attn_gate_4096/T" + std::to_string(t),
                  [=] { return run_case("glimmer sigmoid_mul", 4096, t, 7300U + t); });
}
