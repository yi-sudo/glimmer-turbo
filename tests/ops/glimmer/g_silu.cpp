// Unfused SwiGLU activation fallback: silu(gate) * up over Glimmer intermediate 19968.
#include "ops/elementwise/silu_mul.cpp"
void add_glimmer_silu(ninfer::test::OpSuite& suite) {
    for (int t : {1, 16, 2048})
        suite.add("glimmer/silu_mul/mlp_19968/T" + std::to_string(t),
                  [=] { return run_contiguous_case("glimmer silu_mul", 19968, t, 7400U + t); },
                  {{"execution", "eager"}});
}
