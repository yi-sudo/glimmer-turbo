#include "ops/glimmer/swa_impl.inc"
void add_glimmer_swa(OpSuite& suite) {
    // Glimmer local layers: causal SWA, D128, (Hq,Hkv)=(32,2), window 2048 (group 16).
    for (int width : {1, 16})
        for (int batch : {1, 4})
            for (int context : {0, 100, 4095})
                suite.add("glimmer/causal_swa/q32k2/W2048/T" + std::to_string(width) + "/B" +
                              std::to_string(batch) + "/ctx" + std::to_string(context),
                          [=] {
                              g_causal_group = 16;
                              Cache cache(2048, false, 2);
                              const auto bucket = ops::select_context_bucket(context + width);
                              return run_case(cache, width, batch, context, bucket, Prefix::Full, false) +
                                     cache.verify();
                          });
    // Control: the registered (16,2) profile with the same harness.
    suite.add("glimmer/causal_swa/control_q16k2/W2048/T16/B4/ctx4095", [] {
        g_causal_group = 8;
        Cache cache(2048, false, 2);
        return run_case(cache, 16, 4, 4095, ops::select_context_bucket(4095 + 16), Prefix::Full, false) +
               cache.verify();
    });
    // DFlash-2 drafter: non-causal SWA (32,8), window 2048, block width 16.
    for (int width : {1, 16})
        for (int batch : {1, 4})
            for (int context : {100, 4095})
                suite.add("glimmer/drafter_swa/q32k8/W2048/T" + std::to_string(width) + "/B" +
                              std::to_string(batch) + "/ctx" + std::to_string(context),
                          [=] {
                              Cache cache(2048, false, 8);
                              const auto bucket = ops::select_context_bucket(context + width);
                              return run_case(cache, width, batch, context, bucket, Prefix::Full, false) +
                                     cache.verify();
                          });
}
