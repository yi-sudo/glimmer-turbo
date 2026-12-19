#pragma once

#include "models/common/frontend/output_resources.h"
#include "models/common/frontend/output_session.h"
#include "models/glimmer/frontend/prompt_layout.h"
#include "models/glimmer/frontend/resources.h"
#include "models/glimmer/frontend/tool_grammar.h"

#include <memory>
#include <optional>
#include <string>

namespace ninfer::models::glimmer {

struct PreparedOutput {
    std::shared_ptr<const ToolContract> tools;
    InitialState initial_state = InitialState::Header;
    bool thinking_enabled      = true;
    // Rendered bytes of a reopened message body (InitialState::Content or Reasoning).
    std::string continuation_text;
};

class OutputResources {
public:
    OutputResources(const FrontendResources& resources, std::size_t grammar_cache_bytes);

    models::frontend::OutputResources text;
    FramingTokens framing;
    // Thinking-budget cut-over: close the message and answer, or close it and let the model pick
    // the recipient again (when a tool may still be called).
    std::shared_ptr<const models::frontend::ReasoningFormat> to_user;
    std::shared_ptr<const models::frontend::ReasoningFormat> to_header;
};

models::frontend::OutputSession
create_output_session(const OutputResources& resources, const PreparedOutput& prompt,
                      const StopPolicy& stop, OutputOptions output, ThinkingControlOptions thinking,
                      const std::optional<OutputConstraint>& constraint, const ToolChoice& choice);

} // namespace ninfer::models::glimmer
