#include "models/glimmer/vision/config.h"

#include <nlohmann/json.hpp>

namespace ninfer::models::glimmer::vision {
namespace {

std::uint32_t positive(const nlohmann::json& j, const char* key) {
    if (!j.contains(key) || !j[key].is_number_integer() || j[key].get<std::int64_t>() <= 0)
        throw std::invalid_argument(std::string("Glimmer Vision config: invalid ") + key);
    return j[key].get<std::uint32_t>();
}

} // namespace

VisionConfig parse_vision_config(std::string_view text, float text_rms_eps) {
    const auto j = nlohmann::json::parse(text);
    VisionConfig c;
    c.depth          = positive(j, "num_hidden_layers");
    c.hidden         = positive(j, "hidden_size");
    c.heads          = positive(j, "num_attention_heads");
    c.intermediate   = positive(j, "intermediate_size");
    c.patch_size     = positive(j, "patch_size");
    c.temporal_patch = positive(j, "patch_temporal");
    c.merge_size     = positive(j, "merge_size");
    c.merger_hidden  = positive(j, "projector_hidden_size");
    c.text_hidden    = positive(j, "output_width");
    const auto grid_h = positive(j, "pos_emb_height"), grid_w = positive(j, "pos_emb_width");
    if (grid_h != grid_w)
        throw std::invalid_argument("Glimmer Vision config: position grid must be square");
    c.posemb_grid = grid_h;
    if (c.hidden % c.heads)
        throw std::invalid_argument("Glimmer Vision config: heads must divide the width");
    c.head_dim = c.hidden / c.heads;
    if (c.head_dim % 4)
        throw std::invalid_argument("Glimmer Vision config: axial 2-D RoPE needs head_dim % 4 == 0");
    const auto window = positive(j, "window_size_pixels");
    if (window % c.patch_size)
        throw std::invalid_argument("Glimmer Vision config: window is not a patch multiple");
    c.window_patches = window / c.patch_size;
    if (positive(j, "out_hidden_size") != c.merge_width())
        throw std::invalid_argument("Glimmer Vision config: out_hidden_size != merge^2 * width");
    // The engine reinterprets block-ordered tokens as [4*hidden, features] (column j*hidden + d), so
    // the converter must have permuted vision/merger/fc1's checkpoint columns (d*4 + j) and declare
    // it. The checkpoint's own order ("channel_major") is refused instead of silently mis-merging.
    if (j.value("merger_input_order", std::string()) != "token_major")
        throw std::invalid_argument(
            "Glimmer Vision config: merger_input_order must be token_major (converter permutes "
            "merger/fc1 columns d*4+j -> j*hidden+d)");
    if (!j.contains("layer_norm_eps") || !j["layer_norm_eps"].is_number() ||
        j["layer_norm_eps"].get<double>() <= 0)
        throw std::invalid_argument("Glimmer Vision config: invalid layer_norm_eps");
    c.norm_epsilon = j["layer_norm_eps"].get<float>();
    if (!j.contains("rope_parameters") || !j["rope_parameters"].contains("rope_theta") ||
        j["rope_parameters"].value("rope_type", std::string()) != "axial")
        throw std::invalid_argument("Glimmer Vision config: expected axial rope_parameters");
    c.rope_theta = j["rope_parameters"]["rope_theta"].get<float>();
    // Required: Glimmer 1.0 and 1.5 differ here, so a missing key is an error rather than a guess.
    if (!j.contains("use_ij_pos_encoding") || !j["use_ij_pos_encoding"].is_boolean())
        throw std::invalid_argument("Glimmer Vision config: use_ij_pos_encoding (boolean) is required");
    c.use_ij_pos_encoding = j["use_ij_pos_encoding"].get<bool>();
    if (!(text_rms_eps > 0))
        throw std::invalid_argument("Glimmer Vision config: invalid text rms_norm_eps");
    c.output_norm_epsilon = text_rms_eps;
    if (!j.contains("layer_types") || !j["layer_types"].is_array() ||
        j["layer_types"].size() != c.depth)
        throw std::invalid_argument("Glimmer Vision config: layer_types must cover every layer");
    for (const auto& kind : j["layer_types"]) {
        const auto s = kind.get<std::string>();
        if (s != "window_attention" && s != "full_attention")
            throw std::invalid_argument("Glimmer Vision config: unknown layer type " + s);
        c.full_layer.push_back(s == "full_attention");
    }
    return c;
}

VisionConfig default_vision_config() {
    VisionConfig c;
    c.depth          = 50;
    c.hidden         = 1536;
    c.heads          = 16;
    c.head_dim       = 96;
    c.intermediate   = 8960;
    c.patch_size     = 14;
    c.temporal_patch = 2;
    c.merge_size     = 2;
    c.posemb_grid    = 32;
    c.window_patches = 32;
    c.merger_hidden  = 4096;
    c.text_hidden    = 6656;
    c.norm_epsilon        = 1e-5F;
    c.output_norm_epsilon = 1e-5F;
    c.rope_theta          = 10000.0F;
    c.use_ij_pos_encoding = true;
    c.full_layer.assign(c.depth, false);
    for (std::uint32_t i = 3; i < c.depth; i += 4) c.full_layer[i] = true;
    c.full_layer[c.depth - 1] = true;
    return c;
}

} // namespace ninfer::models::glimmer::vision
