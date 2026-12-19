#pragma once

#include "models/common/frontend/resources.h"
#include "models/glimmer/vision/image.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string_view>
#include <vector>

namespace ninfer::artifact {
class Binder;
}

namespace ninfer::models::glimmer {

inline constexpr std::string_view kStart               = "<|start|>";
inline constexpr std::string_view kMessage             = "<|message|>";
inline constexpr std::string_view kEom                 = "<|eom|>";
inline constexpr std::string_view kEot                 = "<|eot|>";
inline constexpr std::string_view kEndOfText           = "<|end_of_text|>";
inline constexpr std::string_view kImagePlaceholder    = "<|patch|>";
inline constexpr std::string_view kVideoPlaceholder    = "<|video|>";
inline constexpr std::string_view kImageStart          = "<|image_start|>";
inline constexpr std::string_view kImageEnd            = "<|image_end|>";
inline constexpr std::string_view kVideoStart          = "<|vid_start|>";
inline constexpr std::string_view kVideoEnd            = "<|vid_end|>";
inline constexpr std::string_view kVideoFrameSeparator = "<|vid_frame_separator|>";

// Text the model generates after the prompt's trailing "<|start|>assistant".
inline constexpr std::string_view kAssistantRole = "assistant";

// Framing is token-level (these ids are validated against the tokenizer at load); headers
// ("assistant to=NAME") and bodies are ordinary BPE text.
struct FramingTokens {
    TokenId start       = -1;
    TokenId message     = -1;
    TokenId eom         = -1;
    TokenId eot         = -1;
    TokenId end_of_text = -1;
    TokenId assistant   = -1;
    // Media placeholders the template emits and the processor expands.
    TokenId image_patch          = -1;
    TokenId video_patch          = -1;
    TokenId image_start          = -1;
    TokenId image_end            = -1;
    TokenId video_start          = -1;
    TokenId video_end            = -1;
    TokenId video_frame_separator = -1;
};

struct FrontendResources {
    models::frontend::TextResources text;
    SamplingPreset sampling;
    FramingTokens framing;
    // Thinking-budget cut-over suffixes. "to_user" closes the open message and starts the user
    // answer; "to_header" closes it and leaves the recipient to the model (used when tools may
    // still be called).
    std::shared_ptr<const std::vector<TokenId>> control_to_user;
    std::shared_ptr<const std::vector<TokenId>> control_to_header;
    // Image processor settings (vision component's processor_config.json); bound with vision only.
    std::optional<vision::ProcessorConfig> processor;

    [[nodiscard]] std::uint32_t control_token_limit() const;
};

void parse_resources(FrontendResources& resources, std::uint32_t embedding_rows);

// With `vision`, also binds and parses the vision component's processor_config.json.
FrontendResources bind_resources(artifact::Binder& binder, std::uint32_t embedding_rows,
                                 bool vision);

} // namespace ninfer::models::glimmer
