#pragma once

#include "models/common/dflash/config.h"
#include "models/common/qwen/vision/parameters.h"
#include "models/load_options.h"
#include "models/registry.h"

#include <cstdint>
#include <optional>
#include <vector>

namespace ninfer::artifact {
struct Directory;
}

namespace ninfer::models::glimmer {

// Contract: ~/projects/glimmer-port/notes/artifact-contract.md (text component config).
enum class AttentionKind { Sliding, Full };

struct AttentionConfig {
    std::uint32_t num_attention_heads = 0;
    std::uint32_t num_key_value_heads = 0;
    std::uint32_t head_dim            = 0;

    [[nodiscard]] std::uint64_t query_width() const noexcept {
        return std::uint64_t(num_attention_heads) * head_dim;
    }

    [[nodiscard]] std::uint64_t key_width() const noexcept {
        return std::uint64_t(num_key_value_heads) * head_dim;
    }
};

struct DenseConfig {
    std::uint32_t intermediate_size = 0;
};

struct TextConfig {
    Architecture architecture = Architecture::Glimmer;
    std::uint32_t hidden_size = 0;
    // Rows of the output head: a multiple of 128 (NVFP4 requirement), >= unpadded_vocab_size.
    std::uint32_t vocab_size = 0;
    // True vocabulary: token_embedding rows, sampling domain, selector codebook rows.
    std::uint32_t unpadded_vocab_size       = 0;
    std::uint32_t num_hidden_layers         = 0;
    std::uint32_t max_position_embeddings   = 0;
    bool tie_word_embeddings                = false;
    float rms_norm_eps                      = 0;
    float post_norm_eps                     = 0;
    AttentionConfig attention;
    DenseConfig ffn;
    std::uint32_t sliding_window = 0;
    std::vector<AttentionKind> layer_types;
    // Index of each layer among the layers of its own kind (sliding 0..38, full 0..12).
    std::vector<std::uint32_t> compact_layer_indices;
    // Per-layer rope flag (layer_rope_theta != 0 in the source). Full layers are NoPE.
    std::vector<bool> layer_uses_rope;
    std::uint32_t sliding_layers = 0;
    std::uint32_t full_layers    = 0;
    float rope_theta             = 0;
    float qk_scale_factor        = 0;
    float output_multiplier      = 0;
    float final_logit_softcapping = 0;
    // FP32 factors removed from unscaled BF16 vocabulary tables by the converter (default 1).
    float token_embedding_multiplier = 1;
    float output_head_multiplier     = 1;
};

struct Config {
    TextConfig text;
    // Always empty: Glimmer vision is deferred and parse_config rejects `vision` loading.
    std::optional<qwen::VisionConfig> vision;
    std::optional<dflash::Config> draft;
};

[[nodiscard]] ModelSamplingDefaults default_sampling(Architecture architecture);

[[nodiscard]] Config parse_config(const artifact::Directory& directory, const LoadOptions& options);

} // namespace ninfer::models::glimmer
