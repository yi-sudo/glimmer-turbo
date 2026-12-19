#include "models/common/bindings.h"
#include "models/glimmer/vision/weights.h"

#include <string>

namespace ninfer::models::glimmer::vision {

VisionWeights bind_vision(Bindings& b, const VisionConfig& c) {
    const std::uint64_t h = c.hidden, inter = c.intermediate;
    const auto matrix = [&](const std::string& name, std::uint64_t rows, std::uint64_t cols,
                            const std::string& use) { return b.parameter(name, {rows, cols}, {use}); };
    const auto vector = [&](const std::string& name, std::uint64_t n) {
        return b.direct(name, {n}, QType::BF16);
    };

    VisionWeights out;
    out.patch_embedding = matrix("vision/patch_embedding", h, c.patch_width(), "vision/patch_input");
    out.position_embedding =
        b.direct("vision/position_embedding", {std::uint64_t(c.posemb_grid) * c.posemb_grid, h},
                 QType::BF16);
    out.pre_norm_weight  = vector("vision/pre_norm_weight", h);
    out.pre_norm_bias    = vector("vision/pre_norm_bias", h);
    out.post_norm_weight = vector("vision/post_norm_weight", h);
    out.post_norm_bias   = vector("vision/post_norm_bias", h);

    out.layers.reserve(c.depth);
    for (std::uint32_t i = 0; i < c.depth; ++i) {
        const auto p = "vision/layers/" + std::to_string(i) + "/";
        VisionLayerWeights l;
        l.norm1_weight = vector(p + "norm1_weight", h);
        l.norm1_bias   = vector(p + "norm1_bias", h);
        l.norm2_weight = vector(p + "norm2_weight", h);
        l.norm2_bias   = vector(p + "norm2_bias", h);
        l.query        = matrix(p + "attention/query", h, h, p + "attention_input");
        l.key          = matrix(p + "attention/key", h, h, p + "attention_input");
        l.value        = matrix(p + "attention/value", h, h, p + "attention_input");
        l.query_bias   = vector(p + "attention/query_bias", h);
        l.key_bias     = vector(p + "attention/key_bias", h);
        l.value_bias   = vector(p + "attention/value_bias", h);
        l.output       = matrix(p + "attention/output", h, h, p + "attention_output");
        l.output_bias  = vector(p + "attention/output_bias", h);
        l.fc1          = matrix(p + "mlp/fc1", inter, h, p + "mlp_input");
        l.fc1_bias     = vector(p + "mlp/fc1_bias", inter);
        l.fc2          = matrix(p + "mlp/fc2", h, inter, p + "mlp_activation");
        l.fc2_bias     = vector(p + "mlp/fc2_bias", h);
        out.layers.push_back(l);
    }

    // The converter stores merger/fc1 with its 6144 input columns already permuted to token-major
    // order (column j * hidden + d holds the checkpoint's column d * merge^2 + j).
    out.merger_fc1  = matrix("vision/merger/fc1", c.merger_hidden, c.merge_width(), "vision/merger/input");
    out.merger_fc2  = matrix("vision/merger/fc2", c.merger_hidden, c.merger_hidden, "vision/merger/activation");
    out.projection  = matrix("vision/merger/projection", c.text_hidden, c.merger_hidden,
                             "vision/merger/projection_input");
    out.output_norm_weight = vector("vision/output_norm_weight", c.text_hidden);
    return out;
}

} // namespace ninfer::models::glimmer::vision
