#include "models/glimmer/frontend/chat_template.h"

#include "models/common/frontend/media_cache.h"
#include "models/common/frontend/tools.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace ninfer::models::glimmer {
namespace {
using Json = nlohmann::ordered_json;

constexpr std::string_view kGenerationPrompt = "<|start|>assistant";

// ---- reasoning strength -------------------------------------------------------------------

struct EffortName {
    ReasoningLevel level = ReasoningLevel::XHigh;
    bool off             = false;

    bool operator==(const EffortName&) const = default;
};

std::optional<EffortName> parse_effort(std::string_view name) {
    // Off forms and "minimal" render at the lowest strength the template defines.
    if (name == "none" || name == "off") return EffortName{ReasoningLevel::Low, true};
    if (name == "minimal" || name == "low") return EffortName{ReasoningLevel::Low, false};
    if (name == "medium") return EffortName{ReasoningLevel::Medium, false};
    if (name == "high") return EffortName{ReasoningLevel::High, false};
    if (name == "xhigh" || name == "max") return EffortName{ReasoningLevel::XHigh, false};
    return std::nullopt;
}

std::string_view level_name(ReasoningLevel level) {
    switch (level) {
    case ReasoningLevel::Low:
        return "low";
    case ReasoningLevel::Medium:
        return "medium";
    case ReasoningLevel::High:
        return "high";
    case ReasoningLevel::XHigh:
        return "xhigh";
    }
    return {};
}

Json parse_kwargs(const PromptOptions& options) {
    if (options.chat_template_kwargs_json.empty()) return Json::object();
    Json kwargs = Json::parse(options.chat_template_kwargs_json, nullptr, false);
    if (kwargs.is_discarded() || !kwargs.is_object())
        throw std::invalid_argument("chat_template_kwargs must be a JSON object");
    return kwargs;
}

// ---- template inputs ----------------------------------------------------------------------

std::string_view role_name(ChatRole role) {
    switch (role) {
    case ChatRole::System:
        return "system";
    case ChatRole::Developer:
        return "developer";
    case ChatRole::User:
        return "user";
    case ChatRole::Assistant:
        return "assistant";
    case ChatRole::Tool:
        return "tool";
    }
    throw std::invalid_argument("invalid chat role");
}

bool has_media(const ChatMessage& message) {
    return std::any_of(message.parts.begin(), message.parts.end(),
                       [](const auto& part) { return part.kind == MessagePartKind::Media; });
}

std::string_view part_type(MediaKind kind) {
    return kind == MediaKind::Video ? "video" : "image";
}

std::string_view placeholder(MediaKind kind) {
    return kind == MediaKind::Video ? kVideoPlaceholder : kImagePlaceholder;
}

struct NormalizedParams {
    Json context;
    bool preserve_thinking = true;
};

NormalizedParams template_parameters(const PromptOptions& options, const Json& tokens) {
    auto context = models::frontend::template_context(options.chat_template_kwargs_json, tokens);
    const auto request = resolve_reasoning_request(options);
    for (const char* key : {"enable_thinking", "preserve_thinking", "reasoning_effort",
                            "reasoning_strength", "add_vision_id", "current_date", "cutoff_date",
                            "deferred_render_mode"}) {
        if (context.contains(key) && context[key].is_null()) context.erase(key);
    }
    if (options.preserve_thinking)
        models::frontend::merge_template_option(context, "preserve_thinking",
                                                *options.preserve_thinking);
    if (options.add_vision_id) throw std::invalid_argument("Glimmer does not support add_vision_id");
    for (const char* key : {"preserve_thinking", "add_vision_id"}) {
        if (context.contains(key) && !context[key].is_boolean())
            throw std::invalid_argument(std::string(key) + " must be a boolean");
    }
    if (context.value("add_vision_id", false))
        throw std::invalid_argument("Glimmer does not support add_vision_id");
    for (const char* key : {"current_date", "cutoff_date", "deferred_render_mode"}) {
        if (context.contains(key) && !context[key].is_string())
            throw std::invalid_argument(std::string(key) + " must be a string");
    }
    bool preserve = true;
    if (context.contains("preserve_thinking"))
        preserve = context["preserve_thinking"].get<bool>();
    else if (options.defaults.preserve_thinking)
        preserve = *options.defaults.preserve_thinking;

    // The resolved request replaces every spelling the caller used.
    for (const char* key : {"enable_thinking", "reasoning_effort", "reasoning_strength",
                            "preserve_thinking", "add_vision_id"})
        context.erase(key);
    if (request.level) context["reasoning_effort"] = std::string(level_name(*request.level));
    context.update(tokens);
    return {.context = std::move(context), .preserve_thinking = preserve};
}

struct TemplateInput {
    Json context;
    std::vector<text::TemplateInputRegion> regions;
    std::vector<MessageSources> messages;
    std::vector<std::uint32_t> tools;
    std::unordered_set<std::string> call_ids;

    struct MediaSource {
        std::size_t message = 0;
        std::size_t part    = 0;
        std::string pointer;
        MediaKind kind    = MediaKind::Image;
        std::uint32_t tag = 0;
    };

    std::vector<MediaSource> media;

    std::uint32_t tag(std::string pointer) {
        const auto id = static_cast<std::uint32_t>(regions.size() + 1);
        regions.push_back({std::move(pointer), id});
        return id;
    }

    void append_message(const ChatMessage& message, bool keep_reasoning) {
        const bool media_present = has_media(message);
        if (message.role != ChatRole::Assistant &&
            (!message.reasoning_content.empty() || !message.tool_calls.empty()))
            throw std::invalid_argument("reasoning and tool calls require an assistant message");
        if (message.role != ChatRole::Tool &&
            (!message.tool_call_id.empty() || message.tool_result_is_error))
            throw std::invalid_argument("tool result fields require a tool message");
        if ((message.role == ChatRole::System || message.role == ChatRole::Developer ||
             message.role == ChatRole::Assistant) &&
            media_present)
            throw std::invalid_argument("Glimmer supports media only in user and tool messages");
        if (message.role == ChatRole::Tool) {
            // The template names a tool result after the call it answers. An id that matches no
            // earlier call would otherwise silently become the tool name.
            if (message.tool_call_id.empty())
                throw std::invalid_argument("tool message requires a tool_call_id");
            if (!call_ids.contains(message.tool_call_id))
                throw std::invalid_argument("tool message tool_call_id matches no earlier tool call: " +
                                            message.tool_call_id);
        }

        const auto pointer = "/messages/" + std::to_string(messages.size());
        Json value{{"role", role_name(message.role)}};
        MessageSources sources;
        sources.parts.resize(message.parts.size());

        if (!media_present) {
            std::string content;
            const auto id = tag(pointer + "/content");
            for (std::size_t i = 0; i < message.parts.size(); ++i) {
                const auto& part = message.parts[i];
                if (part.kind != MessagePartKind::Text)
                    throw std::invalid_argument("invalid message part kind");
                const auto begin = content.size();
                content += part.text;
                sources.parts[i] = TextSource{id, {begin, content.size()}};
            }
            sources.content  = TextSource{id, {0, content.size()}};
            value["content"] = std::move(content);
        } else {
            value["content"] = Json::array();
            for (std::size_t i = 0; i < message.parts.size(); ++i) {
                const auto& part = message.parts[i];
                const auto item  = pointer + "/content/" + std::to_string(value["content"].size());
                switch (part.kind) {
                case MessagePartKind::Text: {
                    const auto id = tag(item + "/text");
                    value["content"].push_back({{"type", "text"}, {"text", part.text}});
                    sources.parts[i] = TextSource{id, {0, part.text.size()}};
                    break;
                }
                case MessagePartKind::Media: {
                    const auto id = tag(item + "/type");
                    this->media.push_back({messages.size(), i, item, part.media.kind, id});
                    sources.parts[i] = TextSource{id, {0, 1}};
                    value["content"].push_back({{"type", part_type(part.media.kind)}});
                    break;
                }
                default:
                    throw std::invalid_argument("invalid message part kind");
                }
            }
        }

        if (message.role == ChatRole::Assistant && keep_reasoning &&
            !message.reasoning_content.empty()) {
            value["reasoning_content"] = message.reasoning_content;
            sources.reasoning          = {tag(pointer + "/reasoning_content"),
                                          {0, message.reasoning_content.size()}};
        }
        if (!message.tool_calls.empty()) {
            value["tool_calls"] = Json::array();
            for (std::size_t j = 0; j < message.tool_calls.size(); ++j) {
                const auto& call = message.tool_calls[j];
                if (call.name.empty())
                    throw std::invalid_argument("assistant tool call requires a function name");
                auto arguments = models::frontend::parse_tool_history_arguments(
                    call.arguments_json, call.name, messages.size(), j);
                sources.tool_calls.push_back(
                    tag(pointer + "/tool_calls/" + std::to_string(value["tool_calls"].size())));
                value["tool_calls"].push_back(
                    {{"id", call.id},
                     {"type", "function"},
                     {"function", {{"name", call.name}, {"arguments", std::move(arguments)}}}});
                if (!call.id.empty()) call_ids.insert(call.id);
            }
        }
        if (!message.tool_call_id.empty()) value["tool_call_id"] = message.tool_call_id;
        context["messages"].push_back(std::move(value));
        messages.push_back(std::move(sources));
    }
};

// ---- text surgery -------------------------------------------------------------------------

bool ends_with_control(const text::TemplateOutput& output, std::string_view marker) {
    if (output.text.size() < marker.size()) return false;
    const std::size_t pos = output.text.size() - marker.size();
    return std::string_view(output.text).substr(pos) == marker &&
           !text::overlaps(output.literal_spans, pos, output.text.size());
}

void truncate(text::TemplateOutput& output, std::size_t end) {
    output.text.resize(end);
    std::erase_if(output.regions, [&](const auto& region) { return region.begin > end; });
    for (auto& region : output.regions) region.end = std::min(region.end, end);
    std::erase_if(output.literal_spans, [&](auto span) { return span.begin >= end; });
    if (!output.literal_spans.empty())
        output.literal_spans.back().end = std::min(output.literal_spans.back().end, end);
    std::erase_if(output.boundary_mappings,
                  [&](const auto& mapping) { return mapping.offset > end; });
}

// The template emits a bare placeholder token per media part. Rendering the part as unique
// sentinel text finds where each one sits without depending on any source tracking.
void locate_media(RenderedChat& result, const TemplateInput& input,
                  const models::frontend::ChatTemplate& compiled,
                  text::TemplateRenderOptions execution) {
    if (input.media.empty()) return;
    auto context = input.context;
    std::vector<std::string> locators;
    locators.reserve(input.media.size());
    for (const auto& source : input.media) {
        locators.push_back("NInferMedia" + std::to_string(source.tag) + "End");
        context[Json::json_pointer(source.pointer)] =
            Json{{"type", "text"}, {"text", locators.back()}};
    }
    const auto probe = compiled.program.render(context, execution);

    struct Located {
        std::size_t source = 0;
        std::size_t begin  = 0;
    };
    std::vector<Located> located;
    for (std::size_t i = 0; i < input.media.size(); ++i) {
        const auto first = probe.text.find(locators[i]);
        if (first == std::string::npos || probe.text.find(locators[i], first + 1) != std::string::npos)
            throw std::invalid_argument("Glimmer template must emit each media item exactly once");
        located.push_back({i, first});
    }
    std::sort(located.begin(), located.end(),
              [](const auto& a, const auto& b) { return a.begin < b.begin; });

    std::string restored;
    std::size_t cursor = 0;
    std::vector<text::ByteSpan> spans(input.media.size());
    for (const auto& entry : located) {
        restored.append(probe.text, cursor, entry.begin - cursor);
        const auto token = placeholder(input.media[entry.source].kind);
        spans[entry.source] = {restored.size(), restored.size() + token.size()};
        restored.append(token);
        cursor = entry.begin + locators[entry.source].size();
    }
    restored.append(probe.text, cursor, std::string::npos);
    if (restored != result.output.text) {
        throw std::invalid_argument(
            "Glimmer template cannot map media placeholders to their input sources");
    }
    for (std::size_t i = 0; i < input.media.size(); ++i) {
        result.media.push_back(
            {input.media[i].message, input.media[i].part, input.media[i].kind, spans[i]});
    }
}

// The final assistant message was rendered closed. Reopen the body the model would continue.
void finish_continuation(RenderedChat& result) {
    auto& out         = result.output;
    const bool closed_eot = ends_with_control(out, kEot);
    if (!closed_eot && !ends_with_control(out, kEom)) {
        throw RequestError(RequestErrorKind::UnsupportedPromptContinuation,
                           "Glimmer continuation requires a closed final assistant message");
    }
    const std::size_t terminator = out.text.size() - (closed_eot ? kEot.size() : kEom.size());
    const auto start             = rfind_control(out, kStart);
    const auto message           = start == std::string::npos
                                       ? std::string::npos
                                       : find_control(out, kMessage, start, terminator);
    if (message == std::string::npos) {
        throw RequestError(RequestErrorKind::UnsupportedPromptContinuation,
                           "Glimmer continuation cannot find the final assistant message");
    }
    const auto header = std::string_view(out.text).substr(start + kStart.size(),
                                                          message - start - kStart.size());
    InitialState state;
    if (closed_eot && header == "assistant to=user")
        state = InitialState::Content;
    else if (!closed_eot && header == "assistant to=self")
        state = InitialState::Reasoning;
    else
        throw RequestError(RequestErrorKind::UnsupportedPromptContinuation,
                           "Glimmer continuation requires a final assistant answer or reasoning "
                           "message");
    result.continuation_text = out.text.substr(message + kMessage.size(),
                                               terminator - message - kMessage.size());
    truncate(out, terminator);
    result.initial_state = state;
}

RenderedChat render_input(const TemplateInput& input,
                          const models::frontend::ChatTemplate& compiled, bool continuation,
                          text::TemplateRenderOptions execution,
                          std::size_t* generation_begin = nullptr) {
    execution.regions = input.regions;
    RenderedChat result{.output   = compiled.program.render(input.context, execution),
                        .messages = input.messages,
                        .tools    = input.tools};
    locate_media(result, input, compiled, execution);
    std::size_t prefix_begin = result.output.text.size();
    if (continuation) {
        finish_continuation(result);
        prefix_begin = result.output.text.size();
    } else {
        if (!ends_with_control(result.output, kGenerationPrompt))
            throw std::invalid_argument("Glimmer template did not end with the generation prompt");
        prefix_begin = result.output.text.size() - kGenerationPrompt.size();
        result.initial_state = InitialState::Header;
    }
    if (generation_begin) *generation_begin = prefix_begin;
    return result;
}

} // namespace

std::string
chat_template_kwargs_with_response_format(std::string_view kwargs_json,
                                          const std::optional<OutputConstraint>& constraint) {
    if (!constraint || constraint->kind != OutputConstraintKind::JsonSchema)
        return std::string(kwargs_json);
    const auto schema = Json::parse(constraint->source, nullptr, false);
    if (schema.is_discarded() || !schema.is_object()) return std::string(kwargs_json);
    Json kwargs = kwargs_json.empty() ? Json::object() : Json::parse(kwargs_json);
    if (!kwargs.is_object()) throw std::invalid_argument("chat_template_kwargs must be an object");
    kwargs["response_format"] = {{"type", "json_schema"}, {"json_schema", {{"schema", schema}}}};
    return kwargs.dump();
}

ReasoningRequest resolve_reasoning_request(const PromptOptions& options) {
    const auto kwargs = parse_kwargs(options);
    std::optional<EffortName> effort;
    const auto offer = [&](const EffortName& value) {
        if (effort && *effort != value) {
            throw RequestError(RequestErrorKind::ConflictingPromptOptions,
                               "conflicting reasoning effort values", "reasoning_effort");
        }
        effort = value;
    };
    if (options.reasoning_effort) {
        const auto parsed = parse_effort(reasoning_effort_name(*options.reasoning_effort));
        if (!parsed) throw std::invalid_argument("invalid reasoning effort");
        offer(*parsed);
    }
    for (const char* key : {"reasoning_effort", "reasoning_strength"}) {
        const auto found = kwargs.find(key);
        if (found == kwargs.end() || found->is_null()) continue;
        const auto parsed = found->is_string() ? parse_effort(found->get_ref<const std::string&>())
                                               : std::nullopt;
        if (!parsed) {
            throw std::invalid_argument(
                std::string("Unsupported Glimmer ") + key +
                ": expected one of low, medium, high, xhigh (or none/minimal/max)");
        }
        offer(*parsed);
    }

    std::optional<bool> thinking = options.enable_thinking;
    if (const auto found = kwargs.find("enable_thinking");
        found != kwargs.end() && !found->is_null()) {
        if (!found->is_boolean()) throw std::invalid_argument("enable_thinking must be a boolean");
        if (thinking && *thinking != found->get<bool>()) {
            throw RequestError(RequestErrorKind::ConflictingPromptOptions,
                               "conflicting chat template parameter: enable_thinking",
                               "enable_thinking");
        }
        thinking = found->get<bool>();
    }

    ReasoningRequest request;
    if (effort) {
        const bool contradiction =
            thinking && ((*thinking && effort->off) ||
                         (!*thinking && !effort->off && effort->level != ReasoningLevel::Low));
        if (contradiction) {
            throw RequestError(RequestErrorKind::ConflictingPromptOptions,
                               "reasoning_effort conflicts with enable_thinking",
                               "reasoning_effort");
        }
        request.level               = effort->level;
        request.disabled_by_request = effort->off || (thinking && !*thinking);
        return request;
    }
    const bool off = thinking ? !*thinking
                              : (options.defaults.enable_thinking && !*options.defaults.enable_thinking);
    if (off) {
        request.level               = ReasoningLevel::Low;
        request.disabled_by_request = true;
    }
    return request;
}

RenderedChat CompiledChatTemplate::render(std::span<const ChatMessage> messages,
                                          const PromptOptions& options,
                                          const PreparationControl& control) const {
    return render_impl(messages, options, {}, nullptr, control);
}

RenderedChat CompiledChatTemplate::render(std::span<const ChatMessage> messages,
                                          const PromptOptions& options,
                                          std::span<const PromptCacheMarker> markers,
                                          PromptBoundaries& boundaries,
                                          const PreparationControl& control) const {
    return render_impl(messages, options, markers, &boundaries, control);
}

RenderedChat CompiledChatTemplate::render_impl(std::span<const ChatMessage> messages,
                                               const PromptOptions& options,
                                               std::span<const PromptCacheMarker> markers,
                                               PromptBoundaries* boundaries,
                                               const PreparationControl& control) const {
    models::frontend::check_preparation_control(control, "Glimmer chat template");
    if (messages.empty()) throw std::invalid_argument("chat requires at least one message");

    bool continuation = false;
    switch (options.continuation) {
    case PromptContinuationMode::NewAssistantTurn:
        break;
    case PromptContinuationMode::ContinueFinalAssistant:
        continuation = true;
        if (messages.back().role != ChatRole::Assistant || has_media(messages.back()) ||
            !messages.back().tool_calls.empty()) {
            throw RequestError(RequestErrorKind::UnsupportedPromptContinuation,
                               "Glimmer continuation requires a final text-only assistant message");
        }
        break;
    default:
        throw std::invalid_argument("invalid prompt continuation mode");
    }

    auto params = template_parameters(options, compiled_.special_tokens);
    std::size_t last_user = 0;
    bool saw_user         = false;
    for (std::size_t i = 0; i < messages.size(); ++i) {
        if (messages[i].role == ChatRole::User) {
            last_user = i;
            saw_user  = true;
        }
    }

    TemplateInput input{.context = std::move(params.context)};
    input.context["messages"]              = Json::array();
    input.context["add_generation_prompt"] = !continuation;
    for (std::size_t i = 0; i < messages.size(); ++i) {
        const bool keep_reasoning = params.preserve_thinking || !saw_user || i > last_user;
        input.append_message(messages[i], keep_reasoning);
    }

    if (!options.tool_jsons.empty()) {
        // Function tools only; namespace and deferred tools are a product-layer feature.
        (void)models::frontend::parse_tool_declarations(options.tool_jsons);
        input.context["tools"] = Json::array();
        for (const auto& source : options.tool_jsons) {
            auto tool = Json::parse(source);
            if (!tool.is_object())
                throw std::invalid_argument("tool declaration must be a JSON object");
            input.tools.push_back(input.tag("/tools/" + std::to_string(input.tools.size())));
            input.context["tools"].push_back(std::move(tool));
        }
    }

    std::vector<std::string> control_variables;
    for (const auto& item : compiled_.special_tokens.items())
        control_variables.push_back(item.key());
    const text::TemplateRenderOptions execution{
        .checkpoint =
            [&] { models::frontend::check_preparation_control(control, "Glimmer chat template"); },
        .control_variables = control_variables};

    std::size_t generation_begin = 0;
    auto result = render_input(input, compiled_, continuation, execution, &generation_begin);

    if (boundaries) {
        PromptProbes probes;
        probes.content_prefix = [&](const PromptCacheMarker& marker) {
            auto probe       = input;
            const auto index = marker.after_message_count - 1;
            auto& source     = probe.messages[index];
            auto& value      = probe.context["messages"][index];
            if (source.content) {
                const auto bytes =
                    marker.after_message_part_count
                        ? source.parts[marker.after_message_part_count - 1]->bytes.end
                        : 0;
                value["content"].get_ref<std::string&>().resize(bytes);
                source.content->bytes.end = bytes;
            } else {
                auto& content = value["content"];
                content.erase(content.begin() + marker.after_message_part_count, content.end());
                std::erase_if(probe.media, [&](const auto& media) {
                    return media.message == index && media.part >= marker.after_message_part_count;
                });
            }
            source.parts.resize(marker.after_message_part_count);
            if (value.contains("reasoning_content")) {
                value["reasoning_content"].get_ref<std::string&>().resize(marker.reasoning_bytes);
                source.reasoning.bytes.end = marker.reasoning_bytes;
            }
            if (value.contains("tool_calls")) {
                auto& calls = value["tool_calls"];
                calls.erase(calls.begin() + marker.after_tool_call_count, calls.end());
            }
            source.tool_calls.resize(marker.after_tool_call_count);
            return render_input(probe, compiled_, continuation, execution);
        };
        probes.next_turn = [&] {
            auto probe = input;
            probe.append_message(ChatMessage{.role = ChatRole::User, .parts = {{.text = ""}}},
                                 params.preserve_thinking);
            auto after = compiled_.program.render(probe.context, execution);
            const bool retains =
                models::frontend::same_prefix(result.output, after, generation_begin);
            return TurnProbe{retains, std::move(after)};
        };
        *boundaries = resolve_prompt_boundaries(result, messages, continuation, markers, probes);
    }
    return result;
}

} // namespace ninfer::models::glimmer
