#pragma once

// Muse Glimmer 1.5 vision component: configuration. This directory is self-contained apart from
// models/common; it deliberately includes nothing from the rest of models/glimmer.
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models::glimmer::vision {

[[nodiscard]] inline std::int32_t extent(std::uint64_t value) {
    if (value > std::uint64_t(std::numeric_limits<std::int32_t>::max()))
        throw std::overflow_error("Glimmer Vision tensor extent is outside int32");
    return static_cast<std::int32_t>(value);
}

[[nodiscard]] inline std::int32_t dimension(std::uint64_t value) {
    if (!value) throw std::overflow_error("Glimmer Vision tensor extent is zero");
    return extent(value);
}

// ViT-G/14 tower + 2x2 pixel-shuffle adapter. Field names follow the converter's vision config
// (HF `vision_config` keys); derived quantities are methods.
struct VisionConfig {
    std::uint32_t depth           = 0; // num_hidden_layers (50)
    std::uint32_t hidden          = 0; // hidden_size (1536)
    std::uint32_t heads           = 0; // num_attention_heads (16)
    std::uint32_t head_dim        = 0; // hidden / heads (96)
    std::uint32_t intermediate    = 0; // intermediate_size (8960)
    std::uint32_t patch_size      = 0; // 14
    std::uint32_t temporal_patch  = 0; // patch_temporal (2)
    std::uint32_t merge_size      = 0; // 2
    std::uint32_t posemb_grid     = 0; // pos_emb_height == pos_emb_width (32)
    std::uint32_t window_patches  = 0; // window edge in patches = window_size_pixels / patch_size (32)
    std::uint32_t merger_hidden   = 0; // projector_hidden_size (4096)
    std::uint32_t text_hidden     = 0; // output_width (6656)
    float norm_epsilon            = 0; // LayerNorm eps (1e-5)
    float output_norm_epsilon     = 0; // text rms_norm_eps: weightless RMSNorm after the projection
    float rope_theta              = 0; // 10000, axial 2-D
    // vision_config.use_ij_pos_encoding. true (Glimmer 1.5): the learned position table is sampled at the
    // natural (row, column). false (Glimmer 1.0): the reference's transposed lookup (see geometry.h).
    bool use_ij_pos_encoding = true;
    std::vector<bool> full_layer; // per layer: true = full attention, false = windowed

    [[nodiscard]] std::uint64_t patch_width() const noexcept {
        return std::uint64_t(temporal_patch) * 3 * patch_size * patch_size; // 1176
    }

    [[nodiscard]] std::uint64_t patches_per_feature() const noexcept {
        return std::uint64_t(merge_size) * merge_size; // 4
    }

    [[nodiscard]] std::uint64_t merge_width() const noexcept {
        return patches_per_feature() * hidden; // 6144
    }
};

// Parse the converter's `vision` companion config (HF vision_config keys plus window_size_pixels,
// out_hidden_size, projector_hidden_size, output_width). `text_rms_eps` is the text model's
// rms_norm_eps. Throws std::invalid_argument on a missing or inconsistent field.
[[nodiscard]] VisionConfig parse_vision_config(std::string_view json, float text_rms_eps);

// Glimmer 1.5 30B values, for tests and tools.
[[nodiscard]] VisionConfig default_vision_config();

} // namespace ninfer::models::glimmer::vision
