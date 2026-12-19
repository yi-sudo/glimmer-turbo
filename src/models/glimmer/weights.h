#pragma once

#include "models/common/qwen/vision/parameters.h"

#include "core/weight_bank.h"
#include "models/common/dflash/weights.h"
#include "models/common/weights.h"
#include "ninfer/ops/linear.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace ninfer::models::glimmer {

// q/k norms are weightless in the source; the artifact carries all-ones direct gains.
struct AttentionWeights {
    WeightId query, key, gate, value;
    WeightId query_norm, key_norm, output;
};

// Four norms per layer (sandwich): input/pre_feedforward before each branch, post_attention/
// post_feedforward on the branch output before the residual add. All consumed as gain 1+w.
struct BlockWeights {
    WeightId input_norm, post_attention_norm, pre_feedforward_norm, post_feedforward_norm;
    AttentionWeights attention;
    DenseWeights ffn;
};

struct TextWeights {
    // token_embedding has unpadded_vocab_size rows, output_head has vocab_size (padded) rows.
    WeightId token_embedding, embed_norm, output_head, final_norm;
    WeightUseId output_head_use;
    std::vector<BlockWeights> layers;
};

struct ProposalWeights {
    WeightId head;
    std::optional<WeightId> token_ids;
    std::uint32_t rows = 0;
    std::vector<std::int32_t> global_token_ids;
};

// Handles refer to the frozen model's weight array. No artifact ID lookup is needed in execution.
struct ModelWeights {
    TextWeights text;
    std::optional<qwen::VisionWeights> vision;
    std::optional<dflash::Weights> draft;
    std::optional<ProposalWeights> proposal;
};

} // namespace ninfer::models::glimmer
