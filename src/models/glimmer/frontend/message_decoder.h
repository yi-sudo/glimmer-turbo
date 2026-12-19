#pragma once

#include "models/common/frontend/output_session.h"
#include "models/common/qwen/frontend/tool_contract.h"
#include "models/glimmer/frontend/prompt_layout.h"
#include "models/glimmer/frontend/resources.h"

#include <cstddef>
#include <memory>

namespace ninfer::models::glimmer {

// Things the decoder tolerated or repaired. They never fail a request; tests and operators read
// them to see where the model strayed from its wire format.
struct FramingDiagnostics {
    // <|start|> arrived inside a message body (the model skipped <|eom|>).
    std::uint32_t implicit_message_ends = 0;
    // "to=NAME<|message|>" appeared right after a body and was read as a message header.
    std::uint32_t recovered_headers = 0;
    // A <|message|> that did not follow a message header.
    std::uint32_t stray_message_tokens = 0;
    // Header text that was not " to=NAME" and was published as content instead.
    std::uint32_t header_fallbacks = 0;
    // Text between messages, published as content.
    std::uint32_t unframed_text_tokens = 0;
    // Messages addressed to "developer", which are not shown.
    std::uint32_t dropped_messages = 0;
    // The model started a message for a role other than the assistant; the turn ended there.
    bool foreign_role = false;

    [[nodiscard]] friend bool operator==(const FramingDiagnostics&,
                                         const FramingDiagnostics&) noexcept = default;
};

// Token-framed decoder for Muse Glimmer output. The prompt ends at "<|start|>assistant"; the model
// then writes
//   " to=RECIPIENT" <|message|> BODY (<|eom|> <|start|> "assistant" ... | <|eot|>)
// Routing by recipient: "self" is reasoning; "user" and "commentary" are content; "developer" is
// dropped; a message without recipient is content; any other recipient is a tool call whose
// body is the ATEM markup
//   <atem:function_calls><atem:invoke name="N"><atem:parameter name="K">V</atem:parameter>...
// Framing is matched on token ids; headers and bodies are text and may be split anywhere.
class MessageDecoder final : public models::frontend::StructuredOutputDecoder {
public:
    MessageDecoder(FramingTokens framing, InitialState initial,
                   std::shared_ptr<const models::qwen::frontend::ToolCallOutputContract> tools,
                   std::size_t max_tool_name_length, bool preserve_special_tokens,
                   bool thinking_possible);
    ~MessageDecoder() override;

    [[nodiscard]] bool in_reasoning() const noexcept override;
    [[nodiscard]] bool may_enter_reasoning() const noexcept override;
    void begin_preview() override;
    [[nodiscard]] PreviewStep preview_token(TokenId token, std::string_view bytes, bool is_special,
                                            bool is_control) override;
    [[nodiscard]] models::frontend::PublishedOutput preview_finish(FinishReason reason) override;
    void commit_preview() noexcept override;
    void discard_preview() noexcept override;

    [[nodiscard]] std::vector<GeneratedToolCall> take_tool_calls() noexcept override;
    [[nodiscard]] ToolCallParseDiagnostics diagnostics() const noexcept override;
    [[nodiscard]] std::optional<models::frontend::ToolOutputError> error() const override;
    [[nodiscard]] ConstraintOutputBranch branch() const noexcept override;

    [[nodiscard]] FramingDiagnostics framing_diagnostics() const noexcept;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::models::glimmer
