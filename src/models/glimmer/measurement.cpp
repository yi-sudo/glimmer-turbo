#include "models/glimmer/measurement.h"

#include "models/common/frontend/digest.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <map>
#include <vector>

namespace ninfer::models::glimmer {

std::string prefill_signature(const ModelDefinition& model, std::uint32_t chunk) {
    using Json         = nlohmann::json;
    const auto& config = model.config();
    const auto& t      = config.text;
    Json facts{{"implementation", "glimmer-prefill-1"},
               {"architecture", architecture_name(t.architecture)},
               {"hidden_size", t.hidden_size},
               {"vocab_size", t.vocab_size},
               {"public_token_count", model.resources().text.public_token_count},
               {"num_hidden_layers", t.num_hidden_layers},
               {"rms_norm_eps", t.rms_norm_eps},
               {"layer_types", t.layer_types}};
    facts["chunk"]         = chunk;
    facts["unpadded_vocab"] = t.unpadded_vocab_size;
    facts["post_norm_eps"]  = t.post_norm_eps;
    facts["sliding_window"] = t.sliding_window;
    facts["layer_uses_rope"] = t.layer_uses_rope;
    facts["attention"]      = {t.attention.num_attention_heads, t.attention.num_key_value_heads,
                               t.attention.head_dim};
    facts["rope_theta"]     = t.rope_theta;
    facts["scales"]         = {t.qk_scale_factor, t.output_multiplier, t.final_logit_softcapping,
                               t.token_embedding_multiplier, t.output_head_multiplier};
    facts["ffn"]            = {t.ffn.intermediate_size};
    if (config.vision) {
        const auto& v   = *config.vision;
        facts["vision"] = {
            v.depth,      v.hidden_size,         v.intermediate_size,  v.num_heads,
            v.patch_size, v.temporal_patch_size, v.spatial_merge_size, v.num_position_embeddings};
    }
    std::vector<const BoundWeight*> weights;
    // PrefillWork prices primary Text/Vision reconstruction. The coefficients were measured
    // for that work; optional draft/proposal calls do not change the baseline's applicability.
    for (const auto& weight : model.weight_data()) {
        if (weight.name.starts_with("text/") || weight.name.starts_with("vision/")) {
            weights.push_back(&weight);
        }
    }
    std::sort(weights.begin(), weights.end(),
              [](const auto* a, const auto* b) { return a->name < b->name; });
    std::map<const WeightParent*, std::size_t> parents;
    auto& inventory = facts["weights"] = Json::array();
    for (const auto* weight : weights) {
        Json item{{"role", weight->name},
                  {"shape", weight->view.shape},
                  {"parts", Json::array()},
                  {"uses", Json::array()}};
        for (const auto& part : weight->view.parts) {
            const auto [it, inserted] = parents.emplace(part.parent, parents.size());
            const auto& geometry      = part.parent->geometry;
            item["parts"].push_back({it->second, part.begin, part.end, geometry.format,
                                     geometry.layout, geometry.shape, geometry.padded_columns,
                                     geometry.group_size});
        }
        for (const auto& use : weight->uses) {
            if (!use.input.starts_with("text/") && !use.input.starts_with("vision/")) { continue; }
            item["uses"].push_back({use.input, use.policy, bool(use.calibration)});
        }
        inventory.push_back(std::move(item));
    }
    return models::frontend::sha256_hex(models::frontend::sha256(facts.dump()));
}

} // namespace ninfer::models::glimmer
