#include "models/glimmer/load/bindings.h"
#include "models/common/qwen/frontend/resources.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <string>

namespace ninfer::models::glimmer::loading {

qwen::FrontendResources bind_resources(artifact::Binder& binder, const Config& config) {
    const auto resource = [&](std::string_view component, std::string_view role) {
        const auto bytes = binder.resource_bytes(binder.resource(component, role));
        return std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    };
    qwen::FrontendResources out;
    out.text.tokenizer_json         = resource("text", "tokenizer.json");
    out.text.tokenizer_config_json  = resource("text", "tokenizer_config.json");
    out.text.chat_template_jinja    = resource("text", "chat_template.jinja");
    out.text.generation_config_json = resource("text", "generation_config.json");
    // GLIMMER-TODO(frontend): the Qwen placeholder frontend validates Qwen-specific tokenizer and
    // sampling resources and cannot parse the Glimmer chat template. Until glimmer/frontend is wired in, hand it a Qwen-shaped
    // tokenizer_config and a generation_config with top_k clamped to the Qwen limit of 20. Only the
    // raw-token path (Engine::prepare_tokens) is meaningful with this placeholder.
    static const std::string placeholder_tokenizer_config =
        R"({"add_bos_token":false,"add_prefix_space":false,"pad_token":"<|endoftext|>"})";
    static std::string placeholder_generation_config;
    {
        auto generation = nlohmann::json::parse(out.text.generation_config_json);
        if (generation.contains("top_k") && generation["top_k"].is_number_integer())
            generation["top_k"] = std::min<std::int64_t>(generation["top_k"].get<std::int64_t>(), 20);
        placeholder_generation_config = generation.dump();
    }
    out.text.tokenizer_config_json  = placeholder_tokenizer_config;
    out.text.chat_template_jinja =
        "{%- for message in messages %}{{ message.content }}{%- endfor %}";
    out.text.generation_config_json = placeholder_generation_config;
    if (config.vision) {
        out.preprocessor_config_json       = resource("vision", "preprocessor_config.json");
        out.video_preprocessor_config_json = resource("vision", "video_preprocessor_config.json");
    }
    std::optional<qwen::MediaGeometry> vision;
    if (config.vision) {
        const auto& v = *config.vision;
        vision        = {v.patch_size, v.temporal_patch_size, v.spatial_merge_size};
    }
    qwen::parse_resources(out, config.text.unpadded_vocab_size, vision);
    if (config.draft && config.draft->dflash2 &&
        config.draft->dflash2->selector_top_k > out.text.public_token_count) {
        throw artifact::ArtifactError("DFlash2 selector_top_k exceeds public token domain");
    }
    return out;
}

} // namespace ninfer::models::glimmer::loading
