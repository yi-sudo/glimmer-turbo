#pragma once

#include "models/common/frontend/chat_template.h"
#include "models/common/frontend/prompt.h"
#include "ninfer/types.h"
#include "text/jinja.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models::glimmer {

// Where generation resumes relative to the rendered prompt.
enum class InitialState : std::uint8_t {
    // The prompt ends at "<|start|>assistant"; the model writes " to=RECIPIENT<|message|>...".
    Header,
    // A final assistant message was reopened inside its "to=user" body.
    Content,
    // A final reasoning-only assistant message was reopened inside its "to=self" body.
    Reasoning,
};

struct TextSource {
    std::uint32_t tag = 0;
    text::ByteSpan bytes;
};

struct MessageSources {
    std::optional<TextSource> content;
    std::vector<std::optional<TextSource>> parts;
    TextSource reasoning;
    std::vector<std::uint32_t> tool_calls;
};

struct MediaPlaceholder {
    std::size_t message = 0;
    std::size_t part    = 0;
    MediaKind kind      = MediaKind::Image;
    // The bare "<|patch|>" or "<|video|>" the template emitted for this part.
    text::ByteSpan bytes;
};

struct RenderedChat {
    text::TemplateOutput output;
    std::vector<MessageSources> messages;
    std::vector<std::uint32_t> tools;
    std::vector<MediaPlaceholder> media;
    InitialState initial_state = InitialState::Header;
    // The model has no off switch: requests that disable thinking are rendered with the lowest
    // reasoning strength and the model's reasoning is still routed as reasoning.
    bool thinking_enabled = true;
    // Rendered bytes of the reopened body when initial_state is not Header.
    std::string continuation_text;
};

struct RewriteByteSpec {
    models::frontend::RewriteCheckpointKind kind =
        models::frontend::RewriteCheckpointKind::ResponseReplay;
    std::size_t frontier = 0;
};

struct PromptBoundaries {
    std::vector<std::size_t> semantic;
    std::vector<std::size_t> structural;
    std::vector<std::optional<std::size_t>> markers;
    std::optional<RewriteByteSpec> rewrite;
};

struct TurnProbe {
    bool retains_response = true;
    text::TemplateOutput output;
};

struct PromptProbes {
    std::function<RenderedChat(const PromptCacheMarker&)> content_prefix;
    std::function<TurnProbe()> next_turn;
};

// First / last occurrence of a control marker (a token the template itself emitted rather than
// caller text) inside [begin, end), or std::string::npos.
std::size_t find_control(const text::TemplateOutput& output, std::string_view marker,
                         std::size_t begin, std::size_t end);
std::size_t rfind_control(const text::TemplateOutput& output, std::string_view marker);

PromptBoundaries resolve_prompt_boundaries(const RenderedChat& rendered,
                                           std::span<const ChatMessage> messages, bool continuation,
                                           std::span<const PromptCacheMarker> markers,
                                           const PromptProbes& probes);

} // namespace ninfer::models::glimmer
