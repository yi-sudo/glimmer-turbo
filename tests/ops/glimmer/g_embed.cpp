#include "ops/embedding/embedding.cpp"
namespace {
// Full-size Glimmer BF16 table [202048,6656] (2.7 GB): exercises >2^31-byte row offsets.
int glimmer_dense(int rows, int dimension, int tokens, float scale = 0.0F) {
    std::vector<std::uint16_t> table(static_cast<std::size_t>(rows) * dimension);
    parallel_rows(rows, table.size(), [&](int first, int last) {
        for (std::int32_t row = first; row < last; ++row)
            for (std::int32_t d = 0; d < dimension; ++d)
                table[static_cast<std::size_t>(row) * dimension + d] = std::uint16_t(
                    ((std::uint32_t(row) * 1664525u + std::uint32_t(d) * 1013904223u) >> 8) & 0x7f7f);
    });
    std::vector<std::int32_t> ids(tokens);
    for (int i = 0; i < tokens; ++i)
        ids[i] = i % 5 == 0 ? rows - 1 : int((std::int64_t(i) * 99991 + 7) % rows);
    std::vector<std::uint16_t> expected(static_cast<std::size_t>(dimension) * ids.size());
    for (std::size_t t = 0; t < ids.size(); ++t)
        std::copy_n(table.data() + static_cast<std::size_t>(ids[t]) * dimension, dimension,
                    expected.data() + t * dimension);
    // Scaled gather: one FP32 product of the represented BF16 value, then BF16 RNE.
    if (scale != 0.0F)
        for (auto& value : expected) value = f32_to_bf16(bf16_to_f32(value) * scale);
    DeviceBuffer device_table(cuda_environment().context.device(), table.size() * 2);
    device_table.copy_from_host(table.data(), table.size() * 2);
    GuardedDeviceBuffer device_ids(ids.size() * 4);
    device_ids.copy_from_host(ids.data(), ids.size() * 4);
    GuardedDeviceBuffer output(expected.size() * 2);
    output.fill(0x7d);
    Weight weight{};
    weight.qtype = QType::BF16;
    weight.layout = QuantLayout::Contiguous;
    weight.device = device_table.device();
    weight.payload = device_table.data();
    weight.payload_bytes = table.size() * 2;
    weight.qdata = device_table.data();
    weight.ndim = 2;
    weight.shape[0] = weight.padded_shape[0] = weight.n = rows;
    weight.shape[1] = weight.padded_shape[1] = weight.k = dimension;
    Tensor input(device_ids.span(), DType::I32, {tokens});
    Tensor result(output.span(), DType::BF16, {dimension, tokens});
    if (scale != 0.0F)
        ops::embedding_scaled(input, weight, scale, result,
                              cuda_environment().context.execution_view());
    else
        ops::embedding(input, weight, result, cuda_environment().context.execution_view());
    cuda_synchronize();
    int failures = verify_exact("glimmer embedding BF16",
                                guarded_to_host<std::uint16_t>(output, expected.size()), expected);
    return failures + output.verify_guards("glimmer embedding output");
}
} // namespace
void add_glimmer_embedding(ninfer::test::OpSuite& suite) {
    for (int t : {1, 16, 2048})
        suite.add("glimmer/embedding/bf16/V202048/D6656/T" + std::to_string(t),
                  [=] { return glimmer_dense(202048, 6656, t); });
    // DFlash-2 drafter: raw table times token_embedding_multiplier (and scale 1 == plain gather).
    for (float scale : {0.0010695684468373656F, 1.0F})
        for (int t : {1, 16, 240})
            suite.add("glimmer/embedding/bf16_scaled/V8192/D6656/T" + std::to_string(t) +
                          (scale == 1.0F ? "/unit" : "/multiplier"),
                      [=] { return glimmer_dense(8192, 6656, t, scale); });
    // FP8-row (FP8_E4M3FN_ROW_BF16) at the real Glimmer table shape [202048, 6656] (1.35 GB).
    // Rows 0, 1, 42, 12345, 100000, 202047 plus a spread; T=176 and T=177 straddle the
    // 13-block / 8-block launch switch; T=2048 repeats the id list.
    for (int t : {1, 16, 176, 177, 2048})
        suite.add("glimmer/embedding/fp8row/V202048/D6656/T" + std::to_string(t), [=] {
            const std::vector<std::int32_t> pool{0, 1, 42, 12345, 100000, 202047, 65536, 151643,
                                                 202046, 7, 131071, 42};
            std::vector<std::int32_t> ids(t);
            for (int i = 0; i < t; ++i) ids[i] = pool[i % pool.size()];
            Fp8Table table{6656, 202048, ids};
            return run_quantized_case("glimmer fp8 embedding", table, ids, 6656);
        }, {{"format", "fp8"}});
    for (int t : {1, 16, 2048})
        suite.add("glimmer/embedding/q8g32/D6656/T" + std::to_string(t), [=] {
            Q8Table table{6656};
            return run_quantized_case("glimmer q8 embedding", table, repeated_ids(t), 6656);
        });
}
