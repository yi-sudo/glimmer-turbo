#include "models/glimmer/frontend/tool_grammar.h"

#include "models/common/qwen/frontend/tool_format.h"
#include "text/json_schema.h"

#include "grammar_builder.h"
#include "grammar_functor.h"
#include "json_schema_converter.h"
#include "json_schema_converter_ext.h"
#include "json_string_grammar.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <optional>
#include <stdexcept>

namespace ninfer::models::glimmer {
namespace {
using Json = nlohmann::ordered_json;

constexpr std::string_view kParameterOpen  = "<atem:parameter name=\"";
constexpr std::string_view kParameterClose = "</atem:parameter>";

xgrammar::Grammar strict_arguments(const ToolContract::Tool& tool) {
    try {
        const std::string source = text::prepare_json_schema(tool.schema_json);
        return xgrammar::JSONSchemaToGrammar(
            source, false, std::nullopt, std::pair<std::string, std::string>{", ", ": "}, false,
            std::nullopt, false, xgrammar::JSONFormat::kAtemXML, {});
    } catch (const RequestError& error) {
        throw RequestError(error.kind(), "tool '" + tool.name + "': " + error.what(),
                           "/" + std::to_string(tool.declaration_index) + "/parameters" +
                               error.pointer(),
                           RequestErrorSource::Tools);
    } catch (const xgrammar::JSONSchemaCompileError& error) {
        const auto kind = error.kind == xgrammar::SchemaErrorType::kUnsupportedSchema
                              ? RequestErrorKind::UnsupportedJsonSchema
                          : error.kind == xgrammar::SchemaErrorType::kUnsatisfiableSchema
                              ? RequestErrorKind::UnsatisfiableJsonSchema
                              : RequestErrorKind::InvalidJsonSchema;
        throw RequestError(kind, "tool '" + tool.name + "': " + error.what(),
                           "/" + std::to_string(tool.declaration_index) + "/parameters" +
                               error.pointer,
                           RequestErrorSource::Tools);
    } catch (const xgrammar::LogFatalError& error) {
        throw RequestError(RequestErrorKind::InvalidToolConstraint,
                           "tool '" + tool.name + "': " + error.what(),
                           "/" + std::to_string(tool.declaration_index) + "/parameters",
                           RequestErrorSource::Tools);
    }
}

// Open parameter lists: declared JSON-typed names take a JSON value, every other name a raw
// string that cannot contain the closing tag.
class BasicArguments {
public:
    explicit BasicArguments(xgrammar::GrammarBuilder& builder) : builder_(builder) {
        const auto raw_value = xgrammar::SubGrammarAdder::Apply(
            &builder_,
            xgrammar::StringConstraints({}, 0, -1, {std::string(kParameterClose)}, false));
        xgrammar::XMLToolCallingConverter json_codec(std::nullopt, std::nullopt, true,
                                                     text::kMaxJsonWhitespace, nullptr,
                                                     xgrammar::JSONFormat::kAtemXML);
        const auto json =
            xgrammar::SubGrammarAdder::Apply(&builder_, json_codec.ConvertJSONValue());
        const auto value = [&](int32_t body) {
            return builder_.AddRuleWithHint(
                "parameter_value",
                builder_.AddSequence({builder_.AddRuleRef(body),
                                      builder_.AddByteString(std::string(kParameterClose) + "\n")}));
        };
        json_value_ = value(json);
        names_.emplace(builder_, "\">", value(raw_value), "<>\r\n\"", true);
    }

    int32_t rule(const ToolContract::Tool& tool) {
        std::vector<std::pair<std::string, int32_t>> cases;
        for (const auto& item : tool.parameters)
            if (models::qwen::frontend::valid_parameter_name(item.name) &&
                item.encoding == ToolContract::Encoding::JsonValue)
                cases.emplace_back(escape_attribute(item.name), json_value_);
        const auto parameter = builder_.AddSequence(
            {builder_.AddByteString(std::string(kParameterOpen)),
             builder_.AddRuleRef(names_->Add(cases))});
        return builder_.AddRuleWithHint("parameters",
                                        builder_.AddRepeatFromExpr("parameter", parameter, 0, -1));
    }

private:
    xgrammar::GrammarBuilder& builder_;
    int32_t json_value_ = -1;
    std::optional<xgrammar::StringDispatch> names_;
};

xgrammar::Grammar build_grammar(const text::GrammarCompiler& compiler, const FramingTokens& framing,
                                InitialState initial_state,
                                const std::optional<OutputConstraint>& body,
                                const std::shared_ptr<const ToolContract>& tools,
                                bool thinking_budget_active) {
    const bool has_tools     = tools && !tools->tools.empty();
    const bool tools_require = has_tools && tools->required;
    // Calls are always possible with tools; a final answer unless a call is required.
    const bool allow_final = !tools_require;
    // With a thinking budget the cut-over closes the reasoning message and the model resumes at
    // the recipient. One reasoning message keeps it from opening another and thinking again.
    const bool single_reasoning = thinking_budget_active;

    xgrammar::GrammarBuilder builder;
    const std::vector<int32_t> excluded = {
        framing.start,       framing.message,    framing.eom,        framing.eot,
        framing.end_of_text, framing.image_patch, framing.video_patch, framing.image_start,
        framing.image_end,   framing.video_start, framing.video_end,   framing.video_frame_separator};
    const auto token = [&](TokenId id) { return builder.AddTokenSet({id}); };
    const auto bytes = [&](std::string_view text) { return builder.AddByteString(std::string(text)); };

    const int32_t free_body = builder.AddRuleWithHint(
        "free_body", builder.AddRepeatFromExpr("free_token", builder.AddExcludeTokenSet(excluded), 0, -1));
    // End of a message that is followed by another one in the same turn.
    const int32_t next_message = builder.AddRuleWithHint(
        "next_message",
        builder.AddSequence({token(framing.eom), token(framing.start), bytes(kAssistantRole)}));
    const auto private_message = [&](std::string_view recipient) {
        return builder.AddSequence({bytes(" to=" + std::string(recipient)), token(framing.message),
                                    builder.AddRuleRef(free_body),
                                    builder.AddRuleRef(next_message)});
    };

    int32_t body_rule = -1;
    if (body)
        body_rule = xgrammar::SubGrammarAdder::Apply(&builder, compiler.build_constraint(*body));
    const auto final_body = [&]() {
        return body ? builder.AddRuleRef(body_rule) : builder.AddRuleRef(free_body);
    };

    // ---- tool calls
    int32_t calls = -1;
    if (has_tools) {
        std::optional<BasicArguments> basic;
        std::vector<int32_t> alternatives;
        for (const auto& tool : tools->tools) {
            int32_t arguments = -1;
            if (tool.strict) {
                arguments = xgrammar::SubGrammarAdder::Apply(&builder, strict_arguments(tool));
            } else {
                if (!basic) basic.emplace(builder);
                arguments = basic->rule(tool);
            }
            alternatives.push_back(builder.AddSequence(
                {bytes(" to=" + tool.name), token(framing.message),
                 bytes("<atem:function_calls>\n<atem:invoke name=\"" + escape_attribute(tool.name) +
                       "\">\n"),
                 builder.AddRuleRef(arguments), bytes("</atem:invoke>\n</atem:function_calls>")}));
        }
        const int32_t call = builder.AddRuleWithHint("call", builder.AddChoices(alternatives));
        if (tools->parallel) {
            const auto more = builder.AddSequence({builder.AddRuleRef(next_message), builder.AddRuleRef(call)});
            calls = builder.AddRuleWithHint(
                "calls", builder.AddSequence({builder.AddRuleRef(call),
                                              builder.AddRepeatFromExpr("more_calls", more, 0, -1)}));
        } else {
            calls = call;
        }
    }

    // ---- what may end the turn
    std::vector<int32_t> terminals;
    if (allow_final) {
        terminals.push_back(
            builder.AddSequence({bytes(" to=user"), token(framing.message), final_body()}));
    }
    if (has_tools) terminals.push_back(builder.AddRuleRef(calls));
    if (terminals.empty()) throw std::logic_error("Glimmer grammar has no terminal message");
    const int32_t terminal = builder.AddRuleWithHint("terminal", builder.AddChoices(terminals));

    // ---- messages that may precede it
    const bool commentary_allowed = has_tools;
    const auto repeat_messages = [&](std::vector<int32_t> alternatives, std::string_view name,
                                     int max) {
        return builder.AddRepeatFromExpr(std::string(name), builder.AddChoices(alternatives), 0, max);
    };
    // `self_used`: the reasoning message already happened (a reopened one).
    const auto build_prefix = [&](bool self_used) -> int32_t {
        if (!single_reasoning) {
            std::vector<int32_t> alternatives{private_message("self")};
            if (commentary_allowed) alternatives.push_back(private_message("commentary"));
            return repeat_messages(std::move(alternatives), "prefix_message", -1);
        }
        std::vector<int32_t> parts;
        if (commentary_allowed)
            parts.push_back(repeat_messages({private_message("commentary")}, "comment_head", -1));
        if (!self_used) parts.push_back(repeat_messages({private_message("self")}, "self_once", 1));
        if (commentary_allowed && !self_used)
            parts.push_back(repeat_messages({private_message("commentary")}, "comment_tail", -1));
        return parts.empty() ? builder.AddEmptyStr() : builder.AddSequence(parts);
    };

    int32_t root = -1;
    switch (initial_state) {
    case InitialState::Header:
        root = builder.AddSequence({build_prefix(false), builder.AddRuleRef(terminal)});
        break;
    case InitialState::Content:
        // A reopened answer: the rest of its body, nothing after it.
        root = final_body();
        break;
    case InitialState::Reasoning:
        root = builder.AddSequence({builder.AddRuleRef(free_body), builder.AddRuleRef(next_message),
                                    build_prefix(true), builder.AddRuleRef(terminal)});
        break;
    }
    return xgrammar::GrammarNormalizer::Apply(builder.Get(builder.AddRuleWithHint("root", root)));
}

} // namespace

bool valid_tool_name(std::string_view name, std::size_t maximum) {
    if (name.empty() || name.size() > maximum) return false;
    for (const unsigned char c : name) {
        if (c < 0x21U || c == 0x7fU || c == '<' || c == '>' || c == '|') return false;
    }
    return true;
}

std::string escape_attribute(std::string_view value) {
    std::string out;
    out.reserve(value.size());
    for (const char c : value) {
        switch (c) {
        case '&':
            out += "&amp;";
            break;
        case '"':
            out += "&quot;";
            break;
        case '\'':
            out += "&#39;";
            break;
        case '<':
            out += "&lt;";
            break;
        case '>':
            out += "&gt;";
            break;
        default:
            out.push_back(c);
        }
    }
    return out;
}

std::unique_ptr<text::GrammarSession>
compile_glimmer_grammar(text::GrammarCompiler& compiler, const FramingTokens& framing,
                        InitialState initial_state, std::string_view continuation,
                        const std::optional<OutputConstraint>& body,
                        const std::shared_ptr<const ToolContract>& tools,
                        bool thinking_budget_active) {
    Json identity{
        {"glimmer_grammar", 1},
        {"initial_state", static_cast<int>(initial_state)},
        {"framing",
         {framing.start, framing.message, framing.eom, framing.eot, framing.end_of_text,
          framing.image_patch, framing.video_patch, framing.image_start, framing.image_end,
          framing.video_start, framing.video_end, framing.video_frame_separator}},
        {"budget", thinking_budget_active},
    };
    if (body) {
        if (body->kind == OutputConstraintKind::Choice) {
            auto choices = body->choices;
            std::sort(choices.begin(), choices.end());
            choices.erase(std::unique(choices.begin(), choices.end()), choices.end());
            identity["body"] = {{"kind", static_cast<int>(body->kind)}, {"choices", std::move(choices)}};
        } else {
            identity["body"] = {{"kind", static_cast<int>(body->kind)}, {"source", body->source}};
        }
    }
    if (tools) {
        Json list = Json::array();
        for (const auto& tool : tools->tools) {
            Json entry{{"name", tool.name}, {"strict", tool.strict}};
            if (tool.strict) {
                entry["schema"]       = Json::parse(tool.schema_json);
                entry["source_index"] = tool.declaration_index;
            } else {
                entry["encodings"] = Json::array();
                for (const auto& parameter : tool.parameters)
                    if (models::qwen::frontend::valid_parameter_name(parameter.name))
                        entry["encodings"].push_back(
                            {parameter.name, static_cast<int>(parameter.encoding)});
            }
            list.push_back(std::move(entry));
        }
        identity["tools"] = {{"list", std::move(list)},
                             {"required", tools->required},
                             {"parallel", tools->parallel}};
    }

    // Only a reopened body can be constrained, so only it needs the continuation replayed.
    const std::string_view replay =
        (initial_state == InitialState::Content && body) ? continuation : std::string_view{};
    try {
        return compiler.compile_model(
            identity.dump(),
            [&] {
                return build_grammar(compiler, framing, initial_state, body, tools,
                                     thinking_budget_active);
            },
            /*reasoning_close=*/{}, replay);
    } catch (const RequestError&) {
        throw;
    } catch (const xgrammar::LogFatalError& error) {
        throw RequestError(body ? text::constraint_error_kind(body->kind)
                                : RequestErrorKind::InvalidToolConstraint,
                           error.what());
    } catch (const std::invalid_argument& error) {
        throw RequestError(body ? text::constraint_error_kind(body->kind)
                                : RequestErrorKind::InvalidToolConstraint,
                           error.what());
    }
}

} // namespace ninfer::models::glimmer
