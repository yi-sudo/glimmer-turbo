// API-gate probes: call the real public entry (or its capacity/profile query) with Glimmer
// geometry. These carry NO numeric check; they only record whether the public gate admits the
// profile. Labelled "gate" in the report.
#include "core/paged_kv_cache.h"
#include "ninfer/ops/context_kv_materialize.h"
#include "ninfer/ops/dynamic_grouped_conv.h"
#include "ninfer/ops/kv_cache_append.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_pair.h"
#include "ninfer/ops/linear_swiglu.h"
#include "ninfer/ops/linear_split.h"
#include "ninfer/ops/linear_add.h"
#include "ninfer/ops/sliding_window_attention.h"
#include "ninfer/ops/softmax_attention.h"
#include "ops/op_tester.h"

#include <cmath>
#include <functional>
#include <iostream>

using namespace ninfer;
using namespace ninfer::test;
using ninfer::ops::ContextBucket;
using ninfer::ops::ContextBucketRange;

namespace {
int gate(const std::string& name, const std::function<void()>& call) {
    try {
        call();
        std::cout << "GATE_ADMITS " << name << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << name << ": unexpected exception: " << e.what() << '\n';
        return 1;
    }
}
constexpr float kScale128 = 0.08838834764831845F;
} // namespace

void add_glimmer_api(OpSuite& suite) {
    const ops::AttentionHeadGeometry g{128, 32, 2};
    suite.add("glimmer/gate/causal_softmax_attention/append/D128q32k2/T1", [=] {
        return gate("causal_softmax_attention D128 (32,2) T=1", [&] {
            const auto dev = cuda_environment().context.device();
            DeviceBuffer q(dev, 128 * 32 * 2), k(dev, 128 * 2 * 2), v(dev, 128 * 2 * 2),
                o(dev, 128 * 32 * 2), p(dev, 4), r(dev, 4), ws(dev, 1 << 20);
            Tensor tq(q.span(), DType::BF16, {128, 32, 1, 1}), tk(k.span(), DType::BF16, {128, 2, 1, 1}),
                tv(v.span(), DType::BF16, {128, 2, 1, 1}), to(o.span(), DType::BF16, {128, 32, 1, 1}),
                tp(p.span(), DType::I32, {1, 1}), tr(r.span(), DType::I32, {1});
            MemoryArena arena(ws.span());
            PagedKVBatchLayerView cache{};
            cache.head_dim = 128;
            cache.num_kv_heads = 2;
            ops::causal_softmax_attention(tq, tk, tv, tp, Tensor{}, tr, g, kScale128, cache,
                                          ContextBucket::K8, arena, to,
                                          cuda_environment().default_execution);
        });
    });
    suite.add("glimmer/gate/causal_softmax_attention/workspace_query/D128q32k2", [=] {
        return gate("causal_softmax_attention_workspace_capacity_bytes D128 (32,2)", [&] {
            (void)ops::causal_softmax_attention_workspace_capacity_bytes(
                g, KvCacheStorage::BFloat16, ContextBucketRange{ContextBucket::K8}, 1, 1, 16,
                cuda_environment().default_execution.multiprocessor_count());
        });
    });
    suite.add("glimmer/gate/causal_softmax_attention/ragged_prefill_query/D128q32k2/T2048", [=] {
        return gate("causal_softmax_attention_ragged_workspace_capacity_bytes D128 (32,2)", [&] {
            (void)ops::causal_softmax_attention_ragged_workspace_capacity_bytes(
                g, KvCacheStorage::BFloat16, ContextBucketRange{ContextBucket::K8}, 2048, 2048, 1, 1,
                cuda_environment().default_execution.multiprocessor_count());
        });
    });
    suite.add("glimmer/gate/kv_cache_append/paged/D128k2/T16", [=] {
        return gate("kv_cache_append paged D128 Hkv2", [&] {
            const auto dev = cuda_environment().context.device();
            DeviceBuffer k(dev, 128 * 2 * 16 * 2), v(dev, 128 * 2 * 16 * 2), p(dev, 64);
            Tensor tk(k.span(), DType::BF16, {128, 2, 16}), tv(v.span(), DType::BF16, {128, 2, 16}),
                tp(p.span(), DType::I32, {16});
            PagedKVLayerView cache{};
            cache.head_dim = 128;
            cache.num_kv_heads = 2;
            ops::kv_cache_append(tk, tv, tp, cache, cuda_environment().default_execution);
        });
    });
    for (int q : {16, 32})
        suite.add("glimmer/gate/causal_sliding_window_attention/prefill_query/D128q" + std::to_string(q) + "k2/T2048", [=] {
            return gate("causal_sliding_window_attention_workspace_capacity_bytes T=2048 q" + std::to_string(q), [&] {
                (void)ops::causal_sliding_window_attention_workspace_capacity_bytes(
                    {128, q, 2}, 2048, ContextBucketRange{ContextBucket::K8}, 1, 2048, 2048);
            });
        });
    for (auto [qt, name] : {std::pair{QType::NVFP4, "nvfp4"}, std::pair{QType::BF16, "bf16"},
                            std::pair{QType::Q8_G32_FP16, "q8"}})
        suite.add(std::string("glimmer/gate/context_kv_materialize/H6656_D128_k8_cap2048/") + name, [=] {
            return gate(std::string("context_kv_materialize query H6656 ") + name, [&] {
                (void)ops::context_kv_materialize_workspace_capacity_bytes(
                    {6656, 128, 8, 2048, qt, 1e-5F, 500000.F}, 1, 1, 16);
            });
        });
    suite.add("glimmer/gate/rmsnorm_dynamic_grouped_conv_prepare/H6656/W16", [=] {
        return gate("rmsnorm_dynamic_grouped_conv_prepare query H6656", [&] {
            (void)ops::rmsnorm_dynamic_grouped_conv_prepare_workspace_capacity_bytes(6656, 2, 16, 1, 4);
        });
    });
    for (int c : {4096, 19968})
        suite.add("glimmer/gate/linear_dynamic_grouped_conv_add/H6656_C" + std::to_string(c), [=] {
            return gate("linear_dynamic_grouped_conv_add query H6656 C" + std::to_string(c), [&] {
                (void)ops::linear_dynamic_grouped_conv_add_workspace_capacity_bytes(6656, c, 2, 16, 1, 4);
            });
        });
    suite.add("glimmer/gate/linear_pair/nvfp4/4096x6656", [=] {
        return gate("linear_pair_workspace_capacity_bytes NVFP4 [4096,6656] pair", [&] {
            const ops::LinearProfile p{QType::NVFP4, 4096, 6656, ops::LinearPolicy::A16Only,
                                       QuantLayout::BlockScaleK16M128x4};
            (void)ops::linear_pair_workspace_capacity_bytes(p, p, 1, 16);
        });
    });
    suite.add("glimmer/gate/linear_pair/bf16/4096x6656", [=] {
        return gate("linear_pair_workspace_capacity_bytes BF16 [4096,6656] pair", [&] {
            const ops::LinearProfile p{QType::BF16, 4096, 6656};
            (void)ops::linear_pair_workspace_capacity_bytes(p, p, 1, 16);
        });
    });
    suite.add("glimmer/gate/linear/nvfp4/lm_head_N202048_unpadded", [=] {
        return gate("linear NVFP4 [202048,6656] (unpadded vocab)", [&] {
            (void)ops::linear_workspace_capacity_bytes(QType::NVFP4, 202048, 6656,
                                                       ops::LinearPolicy::A16Only, 1, 16);
        });
    });
    // DFlash-2 drafter projections (NVFP4 W4A16): fc 5*6656 -> 6656, kv 6656 -> 1024.
    for (auto [n, k] : {std::pair{6656, 33280}, std::pair{1024, 6656}, std::pair{2048, 6656},
                        std::pair{5120, 6656}})
        suite.add("glimmer/gate/linear/nvfp4/drafter/" + std::to_string(n) + "x" + std::to_string(k), [=] {
            return gate("linear NVFP4 drafter [" + std::to_string(n) + "," + std::to_string(k) + "]", [&] {
                (void)ops::linear_workspace_capacity_bytes(QType::NVFP4, n, k,
                                                           ops::LinearPolicy::A16Only, 1, 16);
            });
        });
}
