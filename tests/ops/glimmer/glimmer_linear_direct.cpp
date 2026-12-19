// Direct execution-entry gate probes for the Linear family with Glimmer shapes.
// Every call uses a valid represented weight; activations are zero. NO numeric check here:
// the numeric checks are in glimmer_linear_{projection,swiglu,split,add}.
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_add.h"
#include "ninfer/ops/linear_pair.h"
#include "ninfer/ops/linear_split.h"
#include "ninfer/ops/linear_swiglu.h"
#include "ops/linear/weights.h"
#include "ops/op_tester.h"

#include <functional>
#include <iostream>
#include <memory>

using namespace ninfer;
using namespace ninfer::test;
using namespace ninfer::test::linear_weights;

namespace {
struct DeviceWeight {
    quantized_weight::PackedWeight packed;
    std::unique_ptr<DeviceBuffer> storage;
    Weight weight;
};
DeviceWeight make(QType q, int n, int k, std::uint32_t seed) {
    DeviceWeight d;
    d.packed = q == QType::NVFP4 ? make_nvfp4_weight(n, k, seed)
             : q == QType::BF16  ? make_bf16_weight(n, k, seed)
                                 : make_fp8_weight(n, k, seed);
    d.storage = std::make_unique<DeviceBuffer>(cuda_environment().context.device(), d.packed.payload.size());
    d.storage->copy_from_host(d.packed.payload.data(), d.packed.payload.size());
    d.weight = d.packed.device_weight(d.storage->span());
    return d;
}
const char* fmt(QType q) { return q == QType::NVFP4 ? "nvfp4" : q == QType::BF16 ? "bf16" : "fp8"; }
const char* pol(ops::LinearPolicy p) {
    return p == ops::LinearPolicy::A16Only ? "a16" : p == ops::LinearPolicy::AllowA8 ? "a8" : "a4";
}
std::vector<ops::LinearPolicy> policies(QType q) {
    if (q == QType::NVFP4) return {ops::LinearPolicy::A16Only, ops::LinearPolicy::AllowA4};
    if (q == QType::FP8_E4M3FN_ROW_BF16) return {ops::LinearPolicy::A16Only, ops::LinearPolicy::AllowA8};
    return {ops::LinearPolicy::A16Only};
}
int probe(const std::string& id, const std::function<void()>& call) {
    try {
        call();
        cuda_synchronize();
        std::cout << "PROBE " << id << " GATE_ADMITS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cout << "PROBE " << id << " THROW " << e.what() << '\n';
        return 1;
    }
}
} // namespace

int main() {
    const auto dev  = cuda_environment().context.device();
    const auto exec = cuda_environment().default_execution;
    DeviceBuffer x(dev, std::size_t(19968) * 2048 * 2), out(dev, std::size_t(202112) * 16 * 2 + (std::size_t(39936) * 2048 * 2));
    x.fill(0);
    DeviceBuffer ws(dev, std::size_t(256) << 20);
    int fails = 0;
    const QType formats[] = {QType::NVFP4, QType::BF16, QType::FP8_E4M3FN_ROW_BF16};
    const std::pair<int, int> shapes[] = {{4096, 6656}, {256, 6656}, {6656, 4096}, {19968, 6656},
                                          {6656, 19968}, {202048, 6656}};
    for (auto q : formats)
        for (auto [n, k] : shapes) {
            const bool lm = n == 202048;
            auto w = make(q, (lm && q == QType::NVFP4) ? 202112 : n, k, 11);
            if (lm && q == QType::NVFP4) { // real vocabulary rows on a 128-padded backing
                w.weight.n = w.weight.shape[0] = w.weight.padded_shape[0] = 202048;
            }
            for (auto p : policies(q))
                for (int t : {1, 16, 2048}) {
                    if (lm && t == 2048) continue;
                    MemoryArena arena(ws.span());
                    Tensor tx(x.span(), DType::BF16, {k, t}), to(out.span(), DType::BF16, {n, t});
                    fails += probe(std::string("linear/") + fmt(q) + "/" + std::to_string(n) + "x" +
                                       std::to_string(k) + "/" + pol(p) + "/T" + std::to_string(t),
                                   [&] { ops::linear(tx, w.weight, to, p, arena, exec); });
                }
        }
    for (auto q : formats) {
        auto w = make(q, 39936, 6656, 12);
        for (auto p : policies(q))
            for (int t : {1, 16, 2048}) {
                MemoryArena arena(ws.span());
                Tensor tx(x.span(), DType::BF16, {6656, t}), to(out.span(), DType::BF16, {19968, t});
                fails += probe(std::string("linear_swiglu/") + fmt(q) + "/39936x6656/" + pol(p) + "/T" +
                                   std::to_string(t),
                               [&] { ops::linear_swiglu(tx, w.weight, to, p, arena, exec); });
            }
    }
    for (auto q : formats)
        for (int k : {4096, 19968}) {
            auto w = make(q, 6656, k, 13);
            for (auto p : policies(q))
                for (int t : {1, 16, 2048}) {
                    MemoryArena arena(ws.span());
                    Tensor tx(x.span(), DType::BF16, {k, t}), to(out.span(), DType::BF16, {6656, t});
                    fails += probe(std::string("linear_add/") + fmt(q) + "/6656x" + std::to_string(k) + "/" +
                                       pol(p) + "/T" + std::to_string(t),
                                   [&] { ops::linear_add(tx, w.weight, to, p, arena, exec); });
                }
        }
    for (auto q : formats) {
        auto w = make(q, 8704, 6656, 14);
        for (int t : {1, 16, 2048}) {
            auto* base = static_cast<std::byte*>(out.data());
            const std::size_t b = std::size_t(t) * 2;
            std::vector<Tensor> outs{Tensor(base, dev, DType::BF16, {4096, t}),
                                     Tensor(base + 4096 * b, dev, DType::BF16, {256, t}),
                                     Tensor(base + 4352 * b, dev, DType::BF16, {256, t}),
                                     Tensor(base + 4608 * b, dev, DType::BF16, {4096, t})};
            Tensor tx(x.span(), DType::BF16, {6656, t});
            fails += probe(std::string("linear_split/") + fmt(q) + "/8704x6656[4096,256,256,4096]/a16/T" +
                               std::to_string(t),
                           [&] { ops::linear_split(tx, w.weight, outs, exec); });
        }
    }
    for (auto q : formats) {
        auto w0 = make(q, 256, 6656, 15), w1 = make(q, 256, 6656, 16);
        for (int t : {1, 16, 2048}) {
            auto* base = static_cast<std::byte*>(out.data());
            Tensor tx(x.span(), DType::BF16, {6656, t});
            Tensor o0(base, dev, DType::BF16, {256, t}), o1(base + std::size_t(256) * t * 2, dev, DType::BF16, {256, t});
            fails += probe(std::string("linear_pair/") + fmt(q) + "/k,v 256x6656/a16/T" + std::to_string(t),
                           [&] { ops::linear_pair(tx, tx, w0.weight, w1.weight, o0, o1, exec); });
        }
    }
    std::cout << "linear direct probes with THROW: " << fails << '\n';
    return 0;
}
