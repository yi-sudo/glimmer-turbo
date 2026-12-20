// K10: the fused Glimmer decode projections (ninfer/ops/glimmer_decode_linear.h) must be
// bit-identical to the separate ops::linear (+ silu_mul) calls they replace, at every column count
// they accept (3..16), and decline (return false) outside it.
#include "ninfer/ops/glimmer_decode_linear.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/silu_mul.h"
#include "ops/linear/weights.h"
#include "ops/op_tester.h"

#include <cstring>
#include <iostream>
#include <memory>
#include <random>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;
using namespace ninfer::test::linear_weights;

namespace {
struct DeviceWeight {
    quantized_weight::PackedWeight packed;
    std::unique_ptr<DeviceBuffer> storage;
    Weight weight;
};

DeviceWeight make(int n, int k, std::uint32_t seed) {
    DeviceWeight d;
    d.packed  = make_nvfp4_weight(n, k, seed);
    d.storage = std::make_unique<DeviceBuffer>(cuda_environment().context.device(),
                                               d.packed.payload.size());
    d.storage->copy_from_host(d.packed.payload.data(), d.packed.payload.size());
    d.weight = d.packed.device_weight(d.storage->span());
    return d;
}

std::uint16_t bf16(float value) {
    std::uint32_t bits;
    std::memcpy(&bits, &value, 4);
    return static_cast<std::uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
}

std::vector<std::uint16_t> host(const DeviceBuffer& d, std::size_t n) {
    std::vector<std::uint16_t> v(n);
    d.copy_to_host(v.data(), n * 2);
    return v;
}
} // namespace

int main() {
    const auto dev  = cuda_environment().context.device();
    const auto exec = cuda_environment().default_execution;
    constexpr int K = 6656, N = 19968;
    auto q = make(4096, K, 11), kk = make(256, K, 12), g = make(4096, K, 13), v = make(256, K, 14);
    auto gate = make(N, K, 15), up = make(N, K, 16);
    DeviceBuffer x_device(dev, std::size_t(K) * 20 * 2);
    std::vector<std::unique_ptr<DeviceBuffer>> fused, separate;
    for (int i = 0; i < 4; ++i) {
        fused.push_back(std::make_unique<DeviceBuffer>(dev, std::size_t(4096) * 20 * 2));
        separate.push_back(std::make_unique<DeviceBuffer>(dev, std::size_t(4096) * 20 * 2));
    }
    DeviceBuffer gate_out(dev, std::size_t(N) * 20 * 2), up_out(dev, std::size_t(N) * 20 * 2),
        act_separate(dev, std::size_t(N) * 20 * 2), act_fused(dev, std::size_t(N) * 20 * 2);
    DeviceBuffer ws(dev, std::size_t(64) << 20);
    std::mt19937 rng(7);
    std::normal_distribution<float> normal(0.F, 1.F);
    int failures = 0, checks = 0;
    for (auto policy : {ops::LinearPolicy::A16Only, ops::LinearPolicy::AllowA4}) {
        for (int t = 1; t <= 20; ++t) {
            std::vector<std::uint16_t> x(std::size_t(K) * t);
            for (auto& e : x) e = bf16(normal(rng));
            x_device.copy_from_host(x.data(), x.size() * 2);
            Tensor tx(x_device.span(), DType::BF16, {K, t});
            const bool a16 = policy == ops::LinearPolicy::A16Only || t <= 8;
            const bool expect = t >= 3 && t <= 16 && a16;
            // Attention projection.
            const DeviceWeight* ws4[] = {&q, &kk, &g, &v};
            const int rows[]          = {4096, 256, 4096, 256};
            std::vector<Tensor> fo, so;
            for (int i = 0; i < 4; ++i) {
                fo.emplace_back(fused[i]->span(), DType::BF16, std::initializer_list<int>{rows[i], t});
                so.emplace_back(separate[i]->span(), DType::BF16, std::initializer_list<int>{rows[i], t});
            }
            const Weight* weights[]            = {&q.weight, &kk.weight, &g.weight, &v.weight};
            const ops::LinearPolicy policies[] = {policy, policy, policy, policy};
            Tensor* outs[]                     = {&fo[0], &fo[1], &fo[2], &fo[3]};
            const bool took = ops::glimmer_attention_projection(tx, weights, policies, outs, exec);
            for (int i = 0; i < 4; ++i) {
                MemoryArena arena(ws.span());
                ops::linear(tx, ws4[i]->weight, so[i], policy, arena, exec);
            }
            cuda_synchronize();
            ++checks;
            int bad = took != expect;
            if (took)
                for (int i = 0; i < 4; ++i)
                    bad += host(*fused[i], std::size_t(rows[i]) * t) !=
                           host(*separate[i], std::size_t(rows[i]) * t);
            if (bad) {
                ++failures;
                std::cout << "FAIL attention projection T=" << t << " policy "
                          << int(policy) << " took=" << took << " expected=" << expect
                          << " mismatched outputs=" << bad - (took != expect) << '\n';
            }
            // Gate/up/silu.
            Tensor tg(gate_out.span(), DType::BF16, {N, t}), tu(up_out.span(), DType::BF16, {N, t}),
                ta(act_separate.span(), DType::BF16, {N, t}), tf(act_fused.span(), DType::BF16, {N, t});
            const bool took2 =
                ops::glimmer_gate_up_silu(tx, gate.weight, policy, up.weight, policy, tf, exec);
            {
                MemoryArena arena(ws.span());
                ops::linear(tx, gate.weight, tg, policy, arena, exec);
            }
            {
                MemoryArena arena(ws.span());
                ops::linear(tx, up.weight, tu, policy, arena, exec);
            }
            ops::silu_mul(tg, tu, ta, exec);
            cuda_synchronize();
            ++checks;
            int bad2 = took2 != expect;
            if (took2) bad2 += host(act_fused, std::size_t(N) * t) != host(act_separate, std::size_t(N) * t);
            if (bad2) {
                ++failures;
                std::cout << "FAIL gate/up/silu T=" << t << " policy " << int(policy)
                          << " took=" << took2 << " expected=" << expect << '\n';
            }
        }
    }
    std::cout << "glimmer fused decode projections: " << checks - failures << "/" << checks
              << " passed\n";
    return failures ? 1 : 0;
}
