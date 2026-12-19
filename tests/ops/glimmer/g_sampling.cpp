#include "ops/sampling/vocabulary.cpp"
void add_glimmer_sampling(ninfer::test::OpSuite& suite) {
    for (bool dense : {true, false})
        suite.add("glimmer/vocabulary_raw_greedy/V202048/r1/b4/dense" + std::to_string(dense),
                  [=] { return raw_greedy_contract(202048, 1, 4, dense); });
    for (auto [t, b] : {std::pair{1, 1}, std::pair{1, 4}, std::pair{16, 1}, std::pair{16, 4}})
        for (int cap : {1, 20})
            suite.add("glimmer/vocabulary_candidates/V202048/t" + std::to_string(t) + "/b" +
                          std::to_string(b) + "/r1/k" + std::to_string(cap),
                      [=] { return extraction(202048, t, b, 1, cap, true); });
}
