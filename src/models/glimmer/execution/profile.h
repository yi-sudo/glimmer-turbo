#pragma once

#include "models/common/qwen/vision/parameters.h"

#include "models/glimmer/config.h"
#include "models/load_options.h"
#include "ninfer/ops/context_kv_materialize.h"

#include <array>
#include <memory>
#include <optional>
#include <vector>

namespace ninfer::models::glimmer {
class ModelDefinition;

namespace execution {

// Profile side of as_divisor_nvfp4 (parameters.h): text nvfp4_mul matrices run as `nvfp4`.
[[nodiscard]] inline ops::LinearProfile as_divisor_nvfp4(ops::LinearProfile p) {
    if (p.qtype == QType::NVFP4_MUL) p.qtype = QType::NVFP4;
    return p;
}

struct DenseProfile {
    ops::LinearProfile gate_up, down;
};

// The text model runs unfused projections (the fused split/SwiGLU ops have no Glimmer geometry).
struct AttentionProfile {
    ops::LinearProfile query, key, gate, value;
    ops::LinearProfile output;
};

struct TextDenseProfile {
    ops::LinearProfile gate, up, down;
};

struct BlockProfile {
    AttentionProfile attention;
    TextDenseProfile ffn;
};

struct TextProfile {
    ops::LinearProfile output_head;
    std::vector<BlockProfile> layers;
};

struct DraftBlockProfile {
    ops::LinearProfile output;
    DenseProfile mlp;
};

struct SelectorProfile {
    ops::LinearProfile hidden_projection;
};

struct DraftProfile {
    ops::LinearProfile feature_projection, output_head;
    std::optional<ops::ContextKVMaterializeProfile> context_materialization;
    std::vector<DraftBlockProfile> layers;
    std::optional<SelectorProfile> selector;
};

struct ProposalProfile {
    ops::LinearProfile head;
    std::uint32_t rows;
};

// Immutable execution geometry. Contains no allocation or execution addresses.
struct ModelProfile {
    Config config;
    models::LoadOptions options;
    std::uint32_t public_tokens;
    std::uint32_t control_token_limit = 0;
    TextProfile text;
    std::optional<qwen::VisionProfile> vision;
    std::optional<DraftProfile> draft;
    std::optional<ProposalProfile> proposal;
};

[[nodiscard]] std::shared_ptr<const ModelProfile> describe_model(const ModelDefinition&);

} // namespace execution
} // namespace ninfer::models::glimmer
