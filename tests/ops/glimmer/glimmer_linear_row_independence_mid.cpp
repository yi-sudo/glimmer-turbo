// Row-independence probe for the Glimmer NVFP4 W4A16 routes at 17..256 columns and attention prefill chunks (split-K MMA),
// including the output head and the DFlash-2 drafter projections.
//
// For every Glimmer projection shape, policy and token count T, column j of the output must depend
// only on column j of the input: replacing another input column must leave column j bit-identical,
// and permuting the input columns must permute the output columns bit-exactly. A violation means a
// request's logits depend on the other requests of its batch.
#include "ninfer/ops/linear.h"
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

void fill_column(std::vector<std::uint16_t>& x, int k, int column, std::mt19937& rng) {
    std::normal_distribution<float> normal(0.F, 1.F);
    for (int i = 0; i < k; ++i) x[std::size_t(column) * k + i] = bf16(normal(rng));
}

} // namespace

int main() {
    const auto dev  = cuda_environment().context.device();
    const auto exec = cuda_environment().default_execution;
    const std::pair<int, int> shapes[] = {{4096, 6656}, {256, 6656},   {6656, 4096},
                                          {1024, 6656}, {6656, 33280}, {202112, 6656}};
    const int tokens[]                 = {17, 24, 33, 48, 64, 100, 112, 128, 129, 160, 256};
    // Prefill chunk extents for the target attention projections (k <= 6656, n <= 6656).
    const int prefill_tokens[] = {300, 512, 1024, 2048};
    DeviceBuffer x_device(dev, std::max(std::size_t(33280) * 256, std::size_t(6656) * 2048) * 2);
    DeviceBuffer y_device(dev, std::max(std::size_t(202112) * 256, std::size_t(6656) * 2048) * 2);
    DeviceBuffer ws(dev, std::size_t(256) << 20);
    int failures = 0, checks = 0;
    for (auto [n, k] : shapes) {
        auto w = make(n, k, 21 + n + k);
        for (auto policy : {ops::LinearPolicy::A16Only}) {
            std::vector<int> extents(std::begin(tokens), std::end(tokens));
            if ((n == 4096 || n == 256) ? k == 6656 : (n == 6656 && k == 4096))
                extents.insert(extents.end(), std::begin(prefill_tokens), std::end(prefill_tokens));
            for (int t : extents) {
                std::mt19937 rng(1000 + t);
                std::vector<std::uint16_t> x(std::size_t(k) * t);
                for (int c = 0; c < t; ++c) fill_column(x, k, c, rng);
                const auto run = [&](const std::vector<std::uint16_t>& input) {
                    x_device.copy_from_host(input.data(), input.size() * 2);
                    MemoryArena arena(ws.span());
                    Tensor tx(x_device.span(), DType::BF16, {k, t});
                    Tensor ty(y_device.span(), DType::BF16, {n, t});
                    ops::linear(tx, w.weight, ty, policy, arena, exec);
                    cuda_synchronize();
                    std::vector<std::uint16_t> y(std::size_t(n) * t);
                    y_device.copy_to_host(y.data(), y.size() * 2);
                    return y;
                };
                const auto base = run(x);
                // 1. Replace column 0 (and the last column): every other column is unchanged.
                auto changed = x;
                fill_column(changed, k, 0, rng);
                fill_column(changed, k, t - 1, rng);
                const auto other = run(changed);
                int bad_columns  = 0;
                for (int c = 1; c < t - 1; ++c)
                    bad_columns += std::memcmp(&base[std::size_t(c) * n], &other[std::size_t(c) * n],
                                               std::size_t(n) * 2) != 0;
                // 2. Reverse the column order: outputs are reversed bit-exactly.
                std::vector<std::uint16_t> reversed(x.size());
                for (int c = 0; c < t; ++c)
                    std::memcpy(&reversed[std::size_t(c) * k], &x[std::size_t(t - 1 - c) * k],
                                std::size_t(k) * 2);
                const auto flipped = run(reversed);
                int bad_order      = 0;
                for (int c = 0; c < t; ++c)
                    bad_order += std::memcmp(&base[std::size_t(c) * n],
                                             &flipped[std::size_t(t - 1 - c) * n],
                                             std::size_t(n) * 2) != 0;
                ++checks;
                if (bad_columns || bad_order) {
                    ++failures;
                    std::cout << "FAIL linear " << n << "x" << k << " "
                              << (policy == ops::LinearPolicy::A16Only ? "a16" : "a4") << " T=" << t
                              << ": columns changed by other columns " << bad_columns
                              << ", columns changed by position " << bad_order << '\n';
                }
            }
        }
    }
    std::cout << "row independence: " << checks - failures << "/" << checks << " passed\n";
    return failures ? 1 : 0;
}
