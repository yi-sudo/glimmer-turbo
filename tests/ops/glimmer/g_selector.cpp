#include "ops/glimmer/selector_impl.inc"
void add_glimmer_selector(ninfer::test::OpSuite& suite) {
    for (int steps : {1, 15})
        suite.add("glimmer/candidate_selector/V202048/k" + std::to_string(steps),
                  [=] { return Fixture(steps).run(); });
}
