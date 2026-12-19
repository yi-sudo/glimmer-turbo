#pragma once

#include "models/common/qwen/vision/parameters.h"

#include "models/glimmer/execution/dense_mlp.h"
#include "models/glimmer/model.h"
#include "ninfer/ops/weight_input.h"

#include <array>
#include <memory>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

namespace ninfer::models::glimmer::execution {

using LinearParameters = ops::SingleProjectionWeight;

// GLIMMER-TODO(ops): the artifact stores the text matrices as nvfp4_mul (FP32 multipliers, as
// ModelOpt), but the RTX NVFP4 linear routes exist only for the divisor form `nvfp4` (nvfp4_mul has
// DGX Spark routes only). Both forms share codes, E4M3 block scales and the block_scale_k16_m128x4
// layout, so the text model views an nvfp4_mul matrix as `nvfp4` with weight divisor 1/m and
// activation divisor 1/g (cold, host-side view; no device copy). The kernels then use alpha =
// 1/(1/m) and x*(1/g): one extra FP32 reciprocal rounding each (<= 1 ulp). Remove once nvfp4_mul
// has RTX routes (or the converter emits `nvfp4`).
[[nodiscard]] inline LinearParameters as_divisor_nvfp4(LinearParameters p) {
    if (p.weight.qtype != QType::NVFP4_MUL) return p;
    p.weight.qtype        = QType::NVFP4;
    p.weight.weight_scale = 1.0F / p.weight.weight_scale;
    p.weight.input_scale  = 1.0F / p.weight.input_scale;
    return p;
}

[[nodiscard]] inline std::int32_t dimension(std::uint64_t value) {
    if (value > std::uint64_t(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error("model dimension exceeds the Tensor integer domain");
    }
    return static_cast<std::int32_t>(value);
}

// Unfused projections: the fused linear_split / linear_swiglu ops have no Glimmer geometry.
struct AttentionParameters {
    LinearParameters query, key, gate, value;
    Tensor query_norm, key_norm;
    LinearParameters output;
};

struct BlockParameters {
    Tensor input_norm, post_attention_norm, pre_feedforward_norm, post_feedforward_norm;
    AttentionParameters attention;
    TextDenseParameters ffn;
};

struct TextParameters {
    // token_embedding: unpadded_vocab_size rows; output_head: vocab_size (padded) rows.
    Weight token_embedding;
    Tensor embed_norm;
    LinearParameters output_head;
    Tensor final_norm;
    std::vector<BlockParameters> layers;
};

struct DynamicConvParameters {
    Tensor base_kernel;
    LinearParameters kernel_projection;
};

struct DraftBlockParameters {
    Tensor input_norm, post_attention_norm;
    LinearParameters query_key_value, context_key, context_value;
    Tensor query_norm, key_norm;
    LinearParameters output;
    DenseParameters mlp;
    std::optional<DynamicConvParameters> attention_conv, mlp_conv;
};

struct SelectorParameters {
    LinearParameters hidden_projection;
    Tensor predecessor_codebook, successor_codebook;
};

struct DraftParameters {
    LinearParameters feature_projection;
    Tensor context_norm, final_norm;
    std::vector<DraftBlockParameters> layers;
    std::optional<SelectorParameters> selector;
    LinearParameters output_head;
};

struct ProposalParameters {
    LinearParameters head;
    std::optional<Tensor> token_ids;
    std::uint32_t rows = 0;
};

// Cold native preparation for the fixed model implementation. This owner is stable before
// startup sizing, execution, or Graph capture; all weight addresses borrow the source ModelShard.
// Shape-dependent kernel selection and scratch remain with the calling implementation and Op.
class Parameters {
public:
    explicit Parameters(const ModelShard& source, std::shared_ptr<const ModelProfile> profile);
    Parameters(const Parameters&)            = delete;
    Parameters& operator=(const Parameters&) = delete;
    Parameters(Parameters&&)                 = delete;
    Parameters& operator=(Parameters&&)      = delete;

    const ModelShard& model;
    const std::shared_ptr<const ModelProfile> profile;
    TextParameters text;
    std::optional<qwen::VisionParameters> vision;
    std::optional<DraftParameters> draft;
    std::optional<ProposalParameters> proposal;
};

} // namespace ninfer::models::glimmer::execution
