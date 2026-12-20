// K10: dump a hash of ops::linear outputs for the Glimmer target shapes at 1..16 columns, so two runs
// with different K10_VARIANT settings can be compared for bit identity. Usage: k10_bitcmp > out.txt
#include "ninfer/ops/linear.h"
#include "ops/linear/weights.h"
#include "ops/op_tester.h"
#include "ops/common/quant/nvfp4.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;
using namespace ninfer::test::linear_weights;

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const auto dev  = cuda_environment().context.device();
    const auto exec = cuda_environment().default_execution;
    const std::pair<int, int> shapes[] = {{19968, 6656}, {6656, 19968}, {4096, 6656},
                                          {256, 6656},   {6656, 4096},  {202112, 6656}};
    DeviceBuffer x_device(dev, std::size_t(19968) * 16 * 2);
    DeviceBuffer y_device(dev, std::size_t(202112) * 16 * 2);
    DeviceBuffer ws(dev, std::size_t(256) << 20);
    std::mt19937 rng(1234);
    std::normal_distribution<float> normal(0.F, 1.F);
    for (auto [n, k] : shapes) {
        auto packed = make_nvfp4_weight(n, k, 77 + n + k);
        auto storage = std::make_unique<DeviceBuffer>(dev, packed.payload.size());
        storage->copy_from_host(packed.payload.data(), packed.payload.size());
        Weight w = packed.device_weight(storage->span());
        for (int t = 1; t <= 16; ++t) {
            std::vector<std::uint16_t> x(std::size_t(k) * t);
            for (auto& v : x) {
                // Wide dynamic range so FP32 sums are inexact and any change of summation order
                // shows up in the BF16 outputs.
                float f = std::ldexp(normal(rng), int(rng() % 21) - 16);
                std::uint32_t b;
                std::memcpy(&b, &f, 4);
                v = static_cast<std::uint16_t>((b + 0x7FFFu + ((b >> 16) & 1u)) >> 16);
            }
            x_device.copy_from_host(x.data(), x.size() * 2);
            Tensor xt(x_device.span(), DType::BF16, {k, t});
            Tensor yt(y_device.span(), DType::BF16, {n, t});
            MemoryArena arena(ws.span());
            ops::linear(xt, w, yt, ops::LinearPolicy::A16Only, arena, exec);
            cuda_synchronize();
            std::vector<std::uint16_t> y(std::size_t(n) * t);
            y_device.copy_to_host(y.data(), y.size() * 2);
            std::uint64_t h = 1469598103934665603ULL;
            for (auto v : y) h = (h ^ v) * 1099511628211ULL;
            if (const char* dump = std::getenv("K10_DUMP")) {
                int dn = 0, dk = 0, dt = 0;
                if (std::sscanf(dump, "%d,%d,%d", &dn, &dk, &dt) == 3 && dn == n && dk == k && dt == t) {
                    // FP64 reference (dequant * x) for every row at every column; report rows that
                    // are farther from it than 1/128 relative.
                    // Decode the packed NVFP4 payload: codes low nibble first, E4M3 G16 scales in
                    // the BlockScaleK16M128x4 plane, matrix divisor weight_scale.
                    std::vector<float> dq(std::size_t(n) * k);
                    const auto* pc = packed.payload.data();
                    const auto* ps = packed.payload.data() + packed.scale_plane_offset;
                    for (int r = 0; r < n; ++r)
                        for (int i = 0; i < k; ++i) {
                            const std::uint8_t byte = pc[std::size_t(r) * (k / 2) + i / 2];
                            const unsigned code     = (i & 1) ? byte >> 4 : byte & 15;
                            const unsigned sc = ps[ninfer::ops::common::nvfp4_scale_byte_offset(r, i / 16, k)];
                            dq[std::size_t(r) * k + i] =
                                ninfer::ops::common::nvfp4_tables.fp32[sc][code] / w.weight_scale;
                        }
                    double worst = 0;
                    int worst_row = -1, worst_col = -1;
                    for (int c = 0; c < t; ++c)
                        for (int r = 0; r < n; ++r) {
                            double ref = 0;
                            for (int i = 0; i < k; ++i) {
                                std::uint32_t xb = std::uint32_t(x[std::size_t(c) * k + i]) << 16;
                                float xf;
                                std::memcpy(&xf, &xb, 4);
                                ref += double(dq[std::size_t(r) * k + i]) * xf;
                            }
                            std::uint32_t yb = std::uint32_t(y[std::size_t(c) * n + r]) << 16;
                            float yf;
                            std::memcpy(&yf, &yb, 4);
                            const double err = std::abs(yf - ref) / (std::abs(ref) + 1e-3);
                            if (err > worst) worst = err, worst_row = r, worst_col = c;
                            if (r % 8 == 0 && r < 32 && c == 6)
                                std::printf("ref r%d c%d gpu %.6g ref %.6g\n", r, c, yf, ref);
                        }
                    std::printf("worst rel err %.3g at row %d col %d\n", worst, worst_row, worst_col);
                    if (FILE* f = std::fopen("k10_dump.bin", "wb")) {
                        std::fwrite(y.data(), 2, y.size(), f);
                        std::fwrite(x.data(), 2, x.size(), f);
                        std::fclose(f);
                    }
                }
            }
            std::printf("%d %d %d %016llx\n", n, k, t, static_cast<unsigned long long>(h));
        }
    }
    return 0;
}
