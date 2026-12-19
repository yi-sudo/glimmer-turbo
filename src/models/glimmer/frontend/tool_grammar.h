#pragma once

#include "models/common/qwen/frontend/tool_contract.h"
#include "models/glimmer/frontend/prompt_layout.h"
#include "models/glimmer/frontend/resources.h"
#include "ninfer/types.h"
#include "text/grammar.h"

#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace ninfer::models::glimmer {

using ToolContract = models::qwen::frontend::ToolCallOutputContract;

// A function name the output grammar and decoder can carry: header text and attribute value.
[[nodiscard]] bool valid_tool_name(std::string_view name, std::size_t maximum);

// The template's attribute escaping: & " ' < > become entities.
[[nodiscard]] std::string escape_attribute(std::string_view value);

// Compiles the output grammar:
//   root := (" to=self" <|message|> TEXT <|eom|><|start|>assistant)*  terminal
//   terminal := " to=user" <|message|> BODY | CALL (<|eom|><|start|>assistant CALL)*
// with CALL the exact ATEM text the chat template renders. Header, markup and parameter
// whitespace are the template's, so generated tokens re-encode to the same prompt prefix.
[[nodiscard]] std::unique_ptr<text::GrammarSession>
compile_glimmer_grammar(text::GrammarCompiler& compiler, const FramingTokens& framing,
                        InitialState initial_state, std::string_view continuation,
                        const std::optional<OutputConstraint>& body,
                        const std::shared_ptr<const ToolContract>& tools,
                        bool thinking_budget_active);

} // namespace ninfer::models::glimmer
