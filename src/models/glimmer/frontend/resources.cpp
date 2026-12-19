#include "models/glimmer/frontend/resources.h"

#include "artifact/binder.h"
#include "artifact/schema.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace ninfer::models::glimmer {

std::uint32_t FrontendResources::control_token_limit() const {
    return static_cast<std::uint32_t>(std::max({
        text.control_tokens ? text.control_tokens->size() : std::size_t{0},
        control_to_user ? control_to_user->size() : std::size_t{0},
        control_to_header ? control_to_header->size() : std::size_t{0},
    }));
}

namespace {

TokenId require_single_token(const text::Tokenizer& tokenizer, std::string_view piece) {
    const auto ids = tokenizer.encode(piece);
    if (ids.size() != 1 || tokenizer.decode(ids) != piece) {
        throw artifact::ArtifactError("Glimmer tokenizer must expose single framing token: " +
                                      std::string(piece));
    }
    return ids.front();
}

std::shared_ptr<const std::vector<TokenId>>
control_suffix(const text::Tokenizer& tokenizer, const FramingTokens& framing,
               const std::vector<TokenId>& stops, std::string_view text, bool to_user) {
    auto ids = tokenizer.encode(text);
    const bool shaped =
        ids.size() >= 3 && ids[0] == framing.eom && ids[1] == framing.start &&
        ids[2] == framing.assistant && (!to_user || (ids.size() > 3 && ids.back() == framing.message));
    if (!shaped || tokenizer.decode(ids) != text) {
        throw artifact::ArtifactError("Glimmer tokenizer cannot present the thinking control suffix");
    }
    for (const TokenId id : ids) {
        if (std::find(stops.begin(), stops.end(), id) != stops.end()) {
            throw artifact::ArtifactError("Glimmer thinking control contains a terminal token");
        }
    }
    return std::make_shared<const std::vector<TokenId>>(std::move(ids));
}

} // namespace

void parse_resources(FrontendResources& resources, std::uint32_t embedding_rows) {
    models::frontend::parse_text_resources(resources.text, embedding_rows);
    const auto& tokenizer = *resources.text.tokenizer;

    FramingTokens framing;
    framing.start                 = require_single_token(tokenizer, kStart);
    framing.message               = require_single_token(tokenizer, kMessage);
    framing.eom                   = require_single_token(tokenizer, kEom);
    framing.eot                   = require_single_token(tokenizer, kEot);
    framing.end_of_text           = require_single_token(tokenizer, kEndOfText);
    framing.assistant             = require_single_token(tokenizer, kAssistantRole);
    framing.image_patch           = require_single_token(tokenizer, kImagePlaceholder);
    framing.video_patch           = require_single_token(tokenizer, kVideoPlaceholder);
    framing.image_start           = require_single_token(tokenizer, kImageStart);
    framing.image_end             = require_single_token(tokenizer, kImageEnd);
    framing.video_start           = require_single_token(tokenizer, kVideoStart);
    framing.video_end             = require_single_token(tokenizer, kVideoEnd);
    framing.video_frame_separator = require_single_token(tokenizer, kVideoFrameSeparator);
    resources.framing             = framing;

    const auto& stops = resources.text.stop_token_ids;
    // <|eom|> ends a message inside a turn, so only <|eot|> and <|end_of_text|> may stop.
    if (std::find(stops.begin(), stops.end(), framing.eom) != stops.end() ||
        std::find(stops.begin(), stops.end(), framing.eot) == stops.end()) {
        throw artifact::ArtifactError(
            "Glimmer generation_config eos_token_id must contain <|eot|> and not <|eom|>");
    }
    resources.control_to_user = control_suffix(
        tokenizer, framing, stops, "<|eom|><|start|>assistant to=user<|message|>", true);
    resources.control_to_header =
        control_suffix(tokenizer, framing, stops, "<|eom|><|start|>assistant", false);
    resources.text.control_tokens = resources.control_to_user;

    const auto generation =
        artifact::parse_json(resources.text.generation_config_json, "generation_config.json");
    SamplingPreset sampling;
    try {
        sampling.temperature = generation.value("temperature", 1.0F);
        sampling.top_p       = generation.value("top_p", sampling.top_p);
        if (const auto top_k = generation.find("top_k"); top_k != generation.end()) {
            if (!top_k->is_number_integer() || *top_k < std::numeric_limits<std::int32_t>::min() ||
                *top_k > std::numeric_limits<std::int32_t>::max())
                throw artifact::ArtifactError("generation_config.json top_k must fit int32");
            sampling.top_k = top_k->get<std::int32_t>();
        }
        sampling.min_p             = generation.value("min_p", sampling.min_p);
        sampling.presence_penalty  = generation.value("presence_penalty", sampling.presence_penalty);
        sampling.frequency_penalty = generation.value("frequency_penalty", sampling.frequency_penalty);
        if (!generation.value("do_sample", true)) sampling.temperature = 0.0F;
    } catch (const nlohmann::json::exception& error) {
        throw artifact::ArtifactError(std::string("invalid generation defaults: ") + error.what());
    }
    for (const float value : {sampling.temperature, sampling.top_p, sampling.min_p,
                              sampling.presence_penalty, sampling.frequency_penalty}) {
        if (!std::isfinite(value))
            throw artifact::ArtifactError("generation defaults must fit finite float values");
    }
    resources.sampling = sampling;
}

FrontendResources bind_resources(artifact::Binder& binder, std::uint32_t embedding_rows,
                                 bool vision) {
    const auto bytes = [&](std::string_view component, std::string_view role) {
        const auto data = binder.resource_bytes(binder.resource(component, role));
        return std::string_view(reinterpret_cast<const char*>(data.data()), data.size());
    };
    FrontendResources resources;
    resources.text.tokenizer_json         = bytes("text", "tokenizer.json");
    resources.text.tokenizer_config_json  = bytes("text", "tokenizer_config.json");
    resources.text.chat_template_jinja    = bytes("text", "chat_template.jinja");
    resources.text.generation_config_json = bytes("text", "generation_config.json");
    parse_resources(resources, embedding_rows);
    if (vision) {
        try {
            resources.processor = vision::parse_processor_config(bytes("vision", "processor_config.json"));
        } catch (const artifact::ArtifactError&) {
            throw;
        } catch (const std::exception& error) {
            throw artifact::ArtifactError(std::string("invalid Glimmer processor_config.json: ") +
                                          error.what());
        }
    }
    return resources;
}

} // namespace ninfer::models::glimmer
