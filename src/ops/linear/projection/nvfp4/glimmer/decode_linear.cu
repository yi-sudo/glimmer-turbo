// Glimmer target decode projections for 1..16 columns (see ninfer/ops/glimmer_decode_linear.h).
#include "ninfer/ops/glimmer_decode_linear.h"

#include "ops/common/host/operands.h"
#include "ops/linear/projection/nvfp4/glimmer/c1_rowtile.cuh"

#include <stdexcept>

namespace ninfer::ops {
namespace {
namespace c1 = detail::glimmer_c1;
constexpr int kHidden = 6656;

// NVFP4 routes switch to A4 from 9 columns for an AllowA4 Use (nvfp4 projection shapes' uses_a4).
bool a16_route(LinearPolicy policy, int tokens) {
    return policy == LinearPolicy::A16Only || tokens <= 8;
}

bool plain_bf16(const Tensor& t, int rows, int tokens) {
    return t.dtype == DType::BF16 && t.is_contiguous() && t.ne[0] == rows && t.ne[1] == tokens &&
           t.ne[2] == 1 && t.ne[3] == 1 && t.data;
}

bool nvfp4(const Weight& w, int n) {
    return w.qtype == QType::NVFP4 && w.layout == QuantLayout::BlockScaleK16M128x4 && w.n == n &&
           w.k == kHidden;
}

template <class S8, class S16, class Source>
void launch(const Tensor& x, int blocks8, int blocks16, const Source& source, cudaStream_t stream) {
    const auto* input = static_cast<const __nv_bfloat16*>(x.data);
    if (x.ne[1] <= 8)
        c1::launch_rowtile<S8, kHidden>(input, x.ne[1], blocks8, source, stream);
    else
        c1::launch_rowtile<S16, kHidden>(input, x.ne[1], blocks16, source, stream);
}
} // namespace

bool glimmer_attention_projection(const Tensor& x, std::span<const Weight* const> weights,
                                  std::span<const LinearPolicy> policies,
                                  std::span<Tensor* const> outputs, CudaExecutionView execution) {
    // 2 row tiles per CTA: q/gate 128 CTAs each, k/v 8 each (272 in all).
    using S8  = c1::RowTileSchedule<2, 8, 8, 2>;
    using S16 = c1::RowTileSchedule<2, 8, 16, 2>;
    constexpr int kRows = S8::kBlockRows;
    const int tokens    = x.ne[1];
    if (weights.size() != 4 || policies.size() != 4 || outputs.size() != 4) return false;
    if (tokens < 3 || tokens > 16 || !plain_bf16(x, kHidden, tokens)) return false;
    c1::GroupedSource<4> source{};
    int blocks = 0;
    for (int i = 0; i < 4; ++i) {
        const Weight& w = *weights[i];
        if (!nvfp4(w, w.n) || w.n % kRows || !a16_route(policies[i], tokens) ||
            !plain_bf16(*outputs[i], w.n, tokens) || outputs[i]->data == x.data)
            return false;
        common::validate_nvfp4_weight(w, "glimmer attention projection");
        source.codes[i]  = static_cast<const std::uint8_t*>(w.qdata);
        source.scales[i] = static_cast<const std::uint8_t*>(w.scales);
        source.alpha[i]  = 1.0f / w.weight_scale;
        source.out[i]    = static_cast<__nv_bfloat16*>(outputs[i]->data);
        source.rows[i]   = w.n;
        blocks += w.n / kRows;
        source.block_end[i] = blocks;
    }
    launch<S8, S16>(x, blocks, blocks, source, execution.stream());
    return true;
}

bool glimmer_gate_up_silu(const Tensor& x, const Weight& gate, LinearPolicy gate_policy,
                          const Weight& up, LinearPolicy up_policy, Tensor& out,
                          CudaExecutionView execution) {
    // 4 row tiles per CTA: 32 gate rows and the same 32 up rows (624 CTAs).
    using S8          = c1::RowTileSchedule<4, 8, 8, 2>;
    using S16         = c1::RowTileSchedule<4, 8, 16, 2>;
    constexpr int kN  = 19968;
    const int tokens  = x.ne[1];
    if (tokens < 3 || tokens > 16 || !plain_bf16(x, kHidden, tokens)) return false;
    if (!nvfp4(gate, kN) || !nvfp4(up, kN) || !a16_route(gate_policy, tokens) ||
        !a16_route(up_policy, tokens) || !plain_bf16(out, kN, tokens) || out.data == x.data)
        return false;
    common::validate_nvfp4_weight(gate, "glimmer gate/up");
    common::validate_nvfp4_weight(up, "glimmer gate/up");
    const c1::SwiGluSource source{static_cast<const std::uint8_t*>(gate.qdata),
                                  static_cast<const std::uint8_t*>(gate.scales),
                                  static_cast<const std::uint8_t*>(up.qdata),
                                  static_cast<const std::uint8_t*>(up.scales),
                                  1.0f / gate.weight_scale,
                                  1.0f / up.weight_scale,
                                  static_cast<__nv_bfloat16*>(out.data),
                                  kN};
    constexpr int kBlocks = kN / (S8::kBlockRows / 2);
    launch<S8, S16>(x, kBlocks, kBlocks, source, execution.stream());
    return true;
}
} // namespace ninfer::ops
