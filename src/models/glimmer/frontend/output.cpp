#include "models/glimmer/frontend/output.h"

#include "models/glimmer/frontend/message_decoder.h"

#include <algorithm>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ninfer::models::glimmer {

OutputResources::OutputResources(const FrontendResources& resources, std::size_t cache_bytes)
    : text(resources.text, cache_bytes,
           std::vector<TokenId>{resources.framing.start, resources.framing.message,
                                resources.framing.eom, resources.framing.image_patch,
                                resources.framing.video_patch, resources.framing.image_start,
                                resources.framing.image_end, resources.framing.video_start,
                                resources.framing.video_end,
                                resources.framing.video_frame_separator}),
      framing(resources.framing) {
    if (!resources.control_to_user || resources.control_to_user->empty() ||
        !resources.control_to_header || resources.control_to_header->empty()) {
        throw std::invalid_argument("Glimmer thinking control tokens have not been prepared");
    }
    to_user = std::make_shared<const models::frontend::ReasoningFormat>(
        std::string(kEom), resources.control_to_user, false);
    to_header = std::make_shared<const models::frontend::ReasoningFormat>(
        std::string(kEom), resources.control_to_header, false);
}

models::frontend::OutputSession
create_output_session(const OutputResources& resources, const PreparedOutput& prompt,
                      const StopPolicy& stop, OutputOptions output, ThinkingControlOptions thinking,
                      const std::optional<OutputConstraint>& constraint, const ToolChoice& choice) {
    auto policy = resources.text.stop_policy(stop);
    if (output.raw) policy.publish_stop_token = true;

    auto tools = qwen::frontend::select_tool_call_contract(prompt.tools, choice);
    if (constraint && tools && tools->tools.empty()) tools.reset();
    const bool combined = constraint && tools && !tools->tools.empty();
    if (combined) {
        if (constraint->kind != OutputConstraintKind::JsonObject &&
            constraint->kind != OutputConstraintKind::JsonSchema) {
            throw RequestError(
                RequestErrorKind::UnsupportedOutputCombination,
                "active Glimmer tools can only be combined with JSON output constraints");
        }
        if (!tools->constrained) {
            auto selected         = std::make_shared<ToolContract>(*tools);
            selected->constrained = true;
            tools                 = std::move(selected);
        }
    }

    const bool tool_constraint = tools && tools->constrained;
    const bool tools_active    = tools && !tools->tools.empty();
    std::unique_ptr<text::GrammarSession> matcher;
    if (constraint || tool_constraint) {
        if (!stop.strings.empty()) {
            throw RequestError(RequestErrorKind::UnsupportedOutputCombination,
                               "output constraints require model EOS and cannot use custom stops",
                               constraint ? std::string{} : std::string("stop"));
        }
        if (resources.text.defaults.token_ids.empty() || !stop.token_ids.empty() ||
            !stop.include_model_defaults || stop.publish_stop_token || output.raw ||
            output.preserve_special_tokens) {
            throw RequestError(tool_constraint ? RequestErrorKind::InvalidToolConstraint
                                               : text::constraint_error_kind(constraint->kind),
                               "constraints require default EOS, text output, no custom stops, and "
                               "one output language");
        }
        if (tool_constraint) {
            for (const auto& tool : tools->tools) {
                if (!valid_tool_name(tool.name, output.tool_name_max_length)) {
                    throw RequestError(
                        RequestErrorKind::InvalidToolConstraint,
                        "tool name is outside the Glimmer output contract: " + tool.name,
                        "/" + std::to_string(tool.declaration_index) + "/name",
                        RequestErrorSource::Tools);
                }
            }
        }
        matcher = compile_glimmer_grammar(resources.text.grammars(), resources.framing,
                                          prompt.initial_state, prompt.continuation_text,
                                          constraint, tool_constraint ? tools : nullptr,
                                          thinking.budget.has_value());
    }

    std::unique_ptr<models::frontend::StructuredOutputDecoder> structured;
    if (!output.raw) {
        structured = std::make_unique<MessageDecoder>(
            resources.framing, prompt.initial_state,
            // Ordinary constrained text without active tools remains literal.
            (constraint && !combined) ? nullptr : std::move(tools), output.tool_name_max_length,
            output.preserve_special_tokens, prompt.thinking_enabled);
    }

    // With a callable tool, the cut-over must leave the recipient to the model.
    const auto reasoning_format = tools_active ? resources.to_header : resources.to_user;
    const bool starts_in_reasoning = prompt.initial_state == InitialState::Reasoning;

    return models::frontend::OutputSession(
        {.tokenizer           = resources.text.tokenizer,
         .reasoning           = reasoning_format,
         .stop                = std::move(policy),
         .presentation        = output,
         .starts_in_reasoning = starts_in_reasoning,
         .has_content_prefix  = !prompt.continuation_text.empty() &&
                               prompt.initial_state == InitialState::Content,
         .thinking            = thinking},
        /*body=*/nullptr, std::move(matcher), std::move(structured));
}

} // namespace ninfer::models::glimmer
