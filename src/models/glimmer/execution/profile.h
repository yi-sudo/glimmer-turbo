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

struct DenseProfile {
    ops::LinearProfile gate_up, down;
};

struct AttentionProfile {
    ops::ProjectionProfile projection;
    std::array<std::int32_t, 4> projection_rows;
    ops::LinearProfile output;
};

struct BlockProfile {
    AttentionProfile attention;
    DenseProfile ffn;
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
