#include "models/glimmer/config.h"

#include "artifact/schema.h"

#include <cmath>
#include <limits>
#include <string>

namespace ninfer::models::glimmer {
namespace {

using artifact::ArtifactError;
using artifact::Json;
using artifact::require_members;

std::uint32_t integer(const Json& value, std::string_view label, bool positive = true) {
    const auto n = artifact::require_u64(value, label, positive);
    if (n > std::numeric_limits<std::uint32_t>::max()) {
        throw ArtifactError(std::string(label) + ": config dimension exceeds u32");
    }
    return static_cast<std::uint32_t>(n);
}

std::uint32_t dimension(const Json& config, const char* name) {
    return integer(config.at(name), name);
}

float positive_float(const Json& config, const char* name) {
    const auto& value = config.at(name);
    if (!value.is_number()) { throw ArtifactError(std::string(name) + " must be a real value"); }
    const float result = value.get<float>();
    if (!std::isfinite(result) || result <= 0) {
        throw ArtifactError(std::string(name) + " must be positive finite FP32");
    }
    return result;
}

std::string architecture(const Json& config) {
    const auto& names = config.at("architectures");
    if (!names.is_array() || names.size() != 1) {
        throw ArtifactError("architectures must name one implementation");
    }
    return artifact::require_id(names[0], "architecture");
}

AttentionConfig attention(const Json& value) {
    AttentionConfig out{dimension(value, "num_attention_heads"),
                        dimension(value, "num_key_value_heads"), dimension(value, "head_dim")};
    if (out.num_attention_heads % out.num_key_value_heads) {
        throw ArtifactError("attention query heads must be divisible by KV heads");
    }
    if (out.head_dim % 2) { throw ArtifactError("attention head dimension must be even"); }
    return out;
}

TextConfig text(const Json& value) {
    require_members(
        value,
        {"architectures", "model_type", "hidden_size", "vocab_size", "unpadded_vocab_size",
         "num_hidden_layers", "max_position_embeddings", "tie_word_embeddings", "rms_norm_eps",
         "post_norm_eps", "num_attention_heads", "num_key_value_heads", "head_dim",
         "intermediate_size", "sliding_window", "layer_types", "layer_uses_rope",
         "rope_parameters", "qk_scale_factor", "output_multiplier", "final_logit_softcapping"},
        {"token_embedding_multiplier", "output_head_multiplier", "bos_token_id", "eos_token_id",
         "pad_token_id", "image_token_id", "video_token_id", "norm_semantics",
         "attention_output_gate", "logits"},
        "text config");
    TextConfig out;
    out.architecture = resolve_architecture(
        architecture(value), artifact::require_id(value.at("model_type"), "model_type"));
    if (out.architecture != Architecture::Glimmer) {
        throw ArtifactError("text config does not describe Glimmer");
    }
    out.hidden_size             = dimension(value, "hidden_size");
    out.vocab_size              = dimension(value, "vocab_size");
    out.unpadded_vocab_size     = dimension(value, "unpadded_vocab_size");
    out.num_hidden_layers       = dimension(value, "num_hidden_layers");
    out.max_position_embeddings = dimension(value, "max_position_embeddings");
    if (out.unpadded_vocab_size > out.vocab_size || out.vocab_size % 128) {
        throw ArtifactError(
            "vocab_size must be a multiple of 128 and not smaller than unpadded_vocab_size");
    }
    out.rms_norm_eps  = positive_float(value, "rms_norm_eps");
    out.post_norm_eps = positive_float(value, "post_norm_eps");
    if (!value.at("tie_word_embeddings").is_boolean() ||
        value.at("tie_word_embeddings").get<bool>()) {
        throw ArtifactError("tie_word_embeddings must be false");
    }
    out.attention                 = attention(value);
    out.ffn                       = DenseConfig{dimension(value, "intermediate_size")};
    out.sliding_window            = dimension(value, "sliding_window");
    out.qk_scale_factor           = positive_float(value, "qk_scale_factor");
    out.output_multiplier         = positive_float(value, "output_multiplier");
    out.final_logit_softcapping   = positive_float(value, "final_logit_softcapping");
    if (value.contains("token_embedding_multiplier"))
        out.token_embedding_multiplier = positive_float(value, "token_embedding_multiplier");
    if (value.contains("output_head_multiplier"))
        out.output_head_multiplier = positive_float(value, "output_head_multiplier");

    const auto& rope = value.at("rope_parameters");
    require_members(rope, {"rope_theta"}, {"rope_type"}, "text RoPE");
    if (rope.contains("rope_type") && rope.at("rope_type") != "default") {
        throw ArtifactError("text RoPE rope_type must be default");
    }
    out.rope_theta = positive_float(rope, "rope_theta");

    const auto& layers = value.at("layer_types");
    const auto& rotary = value.at("layer_uses_rope");
    if (!layers.is_array() || layers.size() != out.num_hidden_layers) {
        throw ArtifactError("layer_types must cover every text block");
    }
    if (!rotary.is_array() || rotary.size() != out.num_hidden_layers) {
        throw ArtifactError("layer_uses_rope must cover every text block");
    }
    for (std::size_t i = 0; i < layers.size(); ++i) {
        if (layers[i] == "sliding_attention") {
            out.layer_types.push_back(AttentionKind::Sliding);
            out.compact_layer_indices.push_back(out.sliding_layers++);
        } else if (layers[i] == "full_attention") {
            out.layer_types.push_back(AttentionKind::Full);
            out.compact_layer_indices.push_back(out.full_layers++);
        } else {
            throw ArtifactError("unknown text layer_type");
        }
        if (!rotary[i].is_boolean()) { throw ArtifactError("layer_uses_rope must hold booleans"); }
        out.layer_uses_rope.push_back(rotary[i].get<bool>());
    }
    return out;
}

} // namespace

Config parse_config(const artifact::Directory& directory, const LoadOptions& options) {
    try {
        if (options.purpose != EnginePurpose::Generation &&
            options.purpose != EnginePurpose::CausalScoring) {
            throw ArtifactError("unknown loading purpose");
        }
        if (options.purpose == EnginePurpose::CausalScoring &&
            (options.vision || options.speculative != SpeculativeBackend::None)) {
            throw ArtifactError("CausalScoring loads the Text backbone only");
        }
        if (options.mtp()) { throw ArtifactError("Glimmer has no MTP component"); }
        if (options.dspark()) { throw ArtifactError("Glimmer has no DSpark component"); }
        if (options.speculative != SpeculativeBackend::None &&
            options.speculative_component().empty()) {
            throw ArtifactError("unknown speculative backend");
        }
        if (options.proposal_head != ProposalHead::Full &&
            options.proposal_head != ProposalHead::Optimized) {
            throw ArtifactError("unknown proposal head selection");
        }
        Config out;
        out.text = text(directory.component("text").config);
        if (options.vision) {
            out.vision = vision::parse_vision_config(directory.component("vision").config.dump(),
                                                     out.text.rms_norm_eps);
            if (out.vision->text_hidden != out.text.hidden_size)
                throw ArtifactError("vision output_width differs from the text hidden_size");
        }
        if (options.speculative == SpeculativeBackend::DFlash ||
            options.speculative == SpeculativeBackend::DFlash2) {
            // Selector codebooks and the mask token live in the unpadded vocabulary.
            out.draft = dflash::parse_config(
                directory.component(options.speculative_component()),
                {out.text.hidden_size, out.text.unpadded_vocab_size, out.text.num_hidden_layers},
                options.dflash2());
        }
        return out;
    } catch (const std::exception& error) {
        throw ArtifactError(std::string("Glimmer config: ") + error.what());
    }
}

ModelSamplingDefaults default_sampling(Architecture) {
    // generation_config.json of the source checkpoint: T=1.0, top_p=0.95, top_k=64.
    ModelSamplingDefaults sampling;
    sampling.thinking     = {.temperature       = 1.0F,
                             .top_k             = 64,
                             .top_p             = 0.95F,
                             .min_p             = 0.0F,
                             .presence_penalty  = 0.0F,
                             .frequency_penalty = 0.0F};
    sampling.non_thinking = sampling.thinking;
    return sampling;
}

} // namespace ninfer::models::glimmer
