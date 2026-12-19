#pragma once

#include "models/common/frontend/chat_template.h"
#include "models/glimmer/frontend/prompt_layout.h"
#include "models/glimmer/frontend/resources.h"

#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace ninfer::models::glimmer {

// Returns the kwargs JSON object with the template's `response_format` entry added for a
// JSON-schema constraint (the template prints it as a system-prompt hint; the model was trained
// with it). Constraints of other kinds, and schemas that are not JSON objects, leave the kwargs
// unchanged. The serving layer calls this before building PromptOptions.
[[nodiscard]] std::string
chat_template_kwargs_with_response_format(std::string_view kwargs_json,
                                          const std::optional<OutputConstraint>& constraint);

// The one reasoning-strength level the template will be rendered with.
enum class ReasoningLevel : std::uint8_t { Low, Medium, High, XHigh };

struct ReasoningRequest {
    // Absent: leave the template default (xhigh).
    std::optional<ReasoningLevel> level;
    // The request asked for thinking to be off. The model cannot do that, so it is rendered at
    // ReasoningLevel::Low and nothing else changes.
    bool disabled_by_request = false;
};

// Resolves every way a client can pick a reasoning strength or turn thinking off:
// PromptOptions.reasoning_effort, PromptOptions.enable_thinking, the server default for
// enable_thinking, and the kwargs `reasoning_effort`, `reasoning_strength` and `enable_thinking`.
// Throws ConflictingPromptOptions for contradictory requests and std::invalid_argument for
// unknown values.
[[nodiscard]] ReasoningRequest resolve_reasoning_request(const PromptOptions& options);

class CompiledChatTemplate {
public:
    explicit CompiledChatTemplate(models::frontend::ChatTemplate compiled)
        : compiled_(std::move(compiled)) {}

    [[nodiscard]] RenderedChat render(std::span<const ChatMessage> messages,
                                      const PromptOptions& options,
                                      const PreparationControl& control = {}) const;

    [[nodiscard]] RenderedChat render(std::span<const ChatMessage> messages,
                                      const PromptOptions& options,
                                      std::span<const PromptCacheMarker> markers,
                                      PromptBoundaries& boundaries,
                                      const PreparationControl& control = {}) const;

private:
    RenderedChat render_impl(std::span<const ChatMessage> messages, const PromptOptions& options,
                             std::span<const PromptCacheMarker> markers,
                             PromptBoundaries* boundaries, const PreparationControl& control) const;

    models::frontend::ChatTemplate compiled_;
};

} // namespace ninfer::models::glimmer
