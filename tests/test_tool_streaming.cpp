#include "models/common/qwen/frontend/tool_call_parser.h"
#include "models/glimmer/frontend/message_decoder.h"
#include "serve/anthropic_messages.h"
#include "serve/generation_service.h"
#include "serve/openai_chat.h"
#include "serve/openai_responses.h"
#include "serve_tool_stream_fixture.h"

#include <nlohmann/json.hpp>
#include <iostream>
#include <stdexcept>
#include <type_traits>

namespace {
using Json = nlohmann::ordered_json;
using namespace ninfer;
using namespace ninfer::serve;
namespace fi = ninfer::models::qwen::frontend;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

std::shared_ptr<const fi::ToolCallOutputContract> contract(bool strict, bool constrained) {
    Json definition{{"type", "function"},
                    {"function",
                     {{"name", "write"},
                      {"strict", strict},
                      {"parameters",
                       {{"type", "object"},
                        {"properties",
                         {{"path", {{"type", "string"}}},
                          {"content", {{"type", "string"}}},
                          {"payload",
                           {{"type", "object"},
                            {"properties", {{"text", {{"type", "string"}}}}},
                            {"required", {"text"}},
                            {"additionalProperties", false}}}}},
                        {"required", {"path", "content", "payload"}},
                        {"additionalProperties", false}}}}}};
    const std::vector<std::string> definitions{definition.dump()};
    auto result = fi::build_tool_call_output_contract(definitions);
    if (!constrained) return result;
    return fi::select_tool_call_contract(result, {});
}

std::string parameter(std::string_view name, std::string_view value) {
    return "<parameter=" + std::string(name) + ">\n" + std::string(value) + "\n</parameter>\n";
}

struct Recorded {
    std::string text;
    std::vector<GeneratedToolCall> calls;
    std::size_t deltas = 0;

    void accept(const std::vector<OutputEvent>& events) {
        for (const auto& event : events) {
            std::visit(
                [&](const auto& value) {
                    using T = std::decay_t<decltype(value)>;
                    if constexpr (std::is_same_v<T, OutputDelta>)
                        text += value.text;
                    else if constexpr (std::is_same_v<T, ToolCallStart>) {
                        require(value.index == calls.size(), "call index changed");
                        calls.push_back({value.name, {}, ToolCallStatus::InProgress});
                    } else if constexpr (std::is_same_v<T, ToolArgumentsDelta>) {
                        require(calls.at(value.index).status == ToolCallStatus::InProgress,
                                "delta after end");
                        calls[value.index].arguments_json += value.text;
                        // Every published fragment must be serializable independently, including
                        // Unicode.
                        (void)Json(value.text).dump();
                        if (!value.text.empty()) ++deltas;
                    } else {
                        require(calls.at(value.index).status == ToolCallStatus::InProgress,
                                "duplicate end");
                        calls[value.index].status = value.status;
                    }
                },
                event);
        }
    }
};

void long_arguments() {
    std::string html = "  <!DOCTYPE html>\n";
    for (int i = 0; i < 120; ++i)
        html +=
            "<svg "
            "title=\"鳄鱼🦎\">\\code\t<parameter=x>y</parameter><tool_call></tool_call></svg>\r\n";
    const std::string prefix = "<tool_call>\n<function=write>\n" + parameter("path", "page.html") +
                               "<parameter=content>\n";
    const std::string tail = "\n</parameter>\n" +
                             parameter("payload", R"({"text":"</parameter>"})") +
                             "</function>\n</tool_call>";
    for (const auto [strict, constrained] :
         {std::pair{false, false}, {false, true}, {true, true}}) {
        for (std::size_t chunk : {1U, 7U, 257U}) {
            fi::ToolCallOutputDecoder decoder(contract(strict, constrained), 64);
            Recorded observed;
            observed.accept(decoder.feed(prefix));
            for (std::size_t i = 0; i < html.size(); i += chunk)
                observed.accept(decoder.feed(std::string_view(html).substr(i, chunk)));
            require(!decoder.error(), "valid long string failed before close");
            require(observed.deltas > 10 && observed.calls.size() == 1 &&
                        observed.calls[0].status == ToolCallStatus::InProgress &&
                        observed.calls[0].arguments_json.find("<!DOCTYPE html>") !=
                            std::string::npos,
                    "large argument was withheld until parameter or call completion");
            observed.accept(decoder.feed(tail));
            observed.accept(decoder.finish());
            require(!decoder.error(), "valid long call failed");
            const auto calls = decoder.take_tool_calls();
            require(calls == observed.calls, "stream and aggregate differ");
            require(Json::parse(calls[0].arguments_json) ==
                        Json{{"path", "page.html"},
                             {"content", html},
                             {"payload", {{"text", "</parameter>"}}}},
                    "streaming changed parameter bytes or JSON types");
            require(observed.text.empty(), "tool markup leaked into content");
        }
    }
}

void json_parameters_and_errors() {
    const auto bound = contract(false, true);
    fi::ToolCallOutputDecoder decoder(bound, 64);
    Recorded observed;
    observed.accept(
        decoder.feed("<tool_call>\n<function=write>\n<parameter=payload>\n{\"text\":\""));
    const std::string large(16000, 'x');
    observed.accept(decoder.feed(large));
    require(observed.calls[0].arguments_json.size() > large.size(), "JSON value did not stream");
    observed.accept(decoder.feed("\"}\n</parameter>\n</function>\n</tool_call>"));
    observed.accept(decoder.finish());
    require(!decoder.error() && observed.calls == decoder.take_tool_calls(),
            "JSON streaming changed the result");

    for (const bool constrained : {false, true})
        for (const std::string body : {parameter("path", "one") + parameter("path", "two"),
                                       parameter("payload", R"({"text":broken})")}) {
            fi::ToolCallOutputDecoder bad(contract(false, constrained), 64);
            Recorded partial;
            partial.accept(bad.feed("<tool_call>\n<function=write>\n" + body));
            require(bad.error().has_value(),
                    "malformed committed tool did not report a request error");
            require(bad.error()->kind ==
                        (constrained
                             ? ninfer::models::frontend::ToolOutputErrorKind::ContractViolation
                             : ninfer::models::frontend::ToolOutputErrorKind::InvalidModelOutput),
                    "constrained decoder disagreement was classified as ordinary model output");
            require(partial.text.empty() && partial.calls[0].status == ToolCallStatus::Incomplete,
                    "failed call was retracted or marked complete");
        }
}

void buffered_normalization() {
    const std::string head = "<tool_call>\n<function=write>\n<parameter=unknown>\n";
    const std::string tail = "\n</parameter>\n</function>\n</tool_call>";
    for (const bool constrained : {false, true})
        for (const auto value : {"[1,]", "{\"a\": 1,}", "\"unfinished", "[1,2]", "  text  ",
                                 "{\"tag\":\"</parameter>\"}"}) {
            fi::ToolCallOutputDecoder decoder(contract(false, constrained), 64);
            Recorded observed;
            observed.accept(decoder.feed(head));
            const auto prefix = observed.calls.at(0).arguments_json;
            for (const char byte : std::string_view(value))
                observed.accept(decoder.feed(std::string_view(&byte, 1)));
            require(observed.calls.at(0).arguments_json == prefix,
                    "inferred value committed its representation before the delimiter");
            observed.accept(decoder.feed(tail));
            observed.accept(decoder.finish());
            if (const auto error = decoder.error())
                throw std::runtime_error("buffered parameter " + std::string(value) + ": " +
                                         error->message);
            require(observed.calls == decoder.take_tool_calls(),
                    "buffered stream/aggregate differ");
            const auto decoded = Json::parse(observed.calls[0].arguments_json)["unknown"];
            if (Json::accept(value))
                require(decoded == Json::parse(value), "JSON inference lost");
            else
                require(decoded == (std::string_view(value) == "  text  " ? "text" : value),
                        "invalid inferred JSON was not normalized as text");
        }
}

void strict_constant_whitespace() {
    const std::vector<std::string> definitions{Json{
        {"type", "function"},
        {"function",
         {{"name", "write"},
          {"strict", true},
          {"parameters",
           {{"type", "object"},
            {"properties", {{"content", {{"const", " 你好\n"}}}}},
            {"required", {"content"}},
            {"additionalProperties", false}}}}}}.dump()};
    auto bound =
        fi::select_tool_call_contract(fi::build_tool_call_output_contract(definitions), {});
    fi::ToolCallOutputDecoder decoder(bound, 64);
    Recorded observed;
    observed.accept(decoder.feed("<tool_call>\n<function=write>\n" +
                                 parameter("content", " 你好\n") + "</function>\n</tool_call>"));
    observed.accept(decoder.finish());
    require(Json::parse(observed.calls[0].arguments_json)["content"] == " 你好\n",
            "strict inferred string codec trimmed constant whitespace");
}

void interruption_and_continuation() {
    const std::string complete = "<tool_call>\n<function=write>\n" + parameter("content", "hello") +
                                 "</function>\n</tool_call>";
    for (const auto reason : {FinishReason::OutputLimit, FinishReason::ContextCapacity,
                              FinishReason::Cancelled, FinishReason::StopString}) {
        for (std::size_t cut = 0; cut <= complete.size(); ++cut) {
            fi::ToolCallOutputDecoder decoder(contract(false, true), 64);
            Recorded observed;
            observed.accept(decoder.feed(std::string_view(complete).substr(0, cut)));
            observed.accept(decoder.finish(reason));
            require(!decoder.error() && observed.calls == decoder.take_tool_calls(),
                    "interruption disagreed with published argument prefix");
            if (!observed.calls.empty())
                require(observed.calls[0].status == (cut == complete.size()
                                                         ? ToolCallStatus::Complete
                                                         : ToolCallStatus::Incomplete),
                        "truncated call was marked complete");
        }
    }
    const auto split = complete.find("hello") + 2;
    fi::ToolCallOutputDecoder continued(contract(false, true), 64);
    continued.initialize_continuation(std::string_view(complete).substr(0, split));
    Recorded observed;
    observed.accept(continued.feed(std::string_view(complete).substr(split)));
    observed.accept(continued.finish());
    require(!continued.error() && observed.calls == continued.take_tool_calls() &&
                Json::parse(observed.calls[0].arguments_json)["content"] == "hello",
            "continuation duplicated or lost seeded arguments");
}

Json event_json(const std::string& wire) {
    const auto pos = wire.find("data: ");
    require(pos != std::string::npos, "SSE event missing data");
    return Json::parse(wire.substr(pos + 6));
}

template <class Stream>
std::vector<std::string> deliver(Stream& stream, const OutputEvent& event) {
    return std::visit(
        [&](const auto& value) -> std::vector<std::string> {
            using T = std::decay_t<decltype(value)>;
            if constexpr (std::is_same_v<T, ToolCallStart>)
                return stream.tool_start(value);
            else if constexpr (std::is_same_v<T, ToolArgumentsDelta>)
                return stream.tool_arguments(value);
            else if constexpr (std::is_same_v<T, ToolCallEnd>)
                return stream.tool_end(value);
            else
                return {};
        },
        event);
}

void protocols() {
    for (const bool interrupted : {false, true}) {
        OpenAIChatStream chat(make_openai_chat_response_identity("test"), false);
        (void)chat.start();
        OpenAIResponsesCreateRequest request;
        request.prompt.model = "test";
        OpenAIResponsesEventStream responses("resp_stream", 1, request, {});
        (void)responses.start();
        AnthropicMessagesStream anthropic(make_anthropic_response_identity("req", "test"), 10,
                                          {{"write", true}});
        (void)anthropic.start();
        std::vector<std::string> c, r, a;
        fi::ToolCallOutputDecoder decoder(contract(false, true), 64);
        const auto consume = [&](const std::vector<OutputEvent>& events) {
            for (const auto& event : events) {
                const auto add = [&](auto& stream, auto& wire) {
                    auto next = deliver(stream, event);
                    wire.insert(wire.end(), next.begin(), next.end());
                };
                add(chat, c);
                add(responses, r);
                add(anthropic, a);
            }
        };
        consume(decoder.feed("<tool_call>\n<function=write>\n<parameter=content>\nhello"));
        consume(decoder.feed(" world"));
        require(c.size() >= 3 && r.size() >= 3 && a.size() >= 3,
                "protocol buffered the active string parameter");
        if (!interrupted) consume(decoder.feed("\n</parameter>\n</function>\n</tool_call>"));
        consume(decoder.finish(interrupted ? FinishReason::OutputLimit : FinishReason::StopToken));
        GenerationOutcome outcome;
        outcome.tool_calls     = decoder.take_tool_calls();
        outcome.finish_reason  = interrupted ? FinishReason::OutputLimit : FinishReason::StopToken;
        const auto chat_finish = chat.finish(outcome);
        const auto response_finish = responses.finish(outcome);
        (void)anthropic.finish(outcome);
        std::string ca, ra, aa;
        const auto call_id = event_json(c.front())["choices"][0]["delta"]["tool_calls"][0]["id"];
        require(call_id.is_string(), "Chat call ID missing at start");
        for (const auto& wire : c) {
            const auto delta = event_json(wire)["choices"][0]["delta"]["tool_calls"][0];
            if (delta.contains("id")) require(delta["id"] == call_id, "Chat call ID changed");
            ca += delta["function"].value("arguments", "");
        }
        const auto item_id = event_json(r.front())["item"]["id"];
        for (const auto& wire : r) {
            const auto value = event_json(wire);
            if (value["type"] == "response.function_call_arguments.delta") {
                require(value["item_id"] == item_id, "Responses item ID changed");
                ra += value["delta"].get<std::string>();
            }
        }
        for (const auto& wire : a) {
            const auto value = event_json(wire);
            if (value["type"] == "content_block_delta")
                aa += value["delta"]["partial_json"].get<std::string>();
        }
        require(ca == outcome.tool_calls[0].arguments_json && ca == ra && ca == aa,
                "protocol parameter deltas disagree");
        const auto& item = response_finish.response.body["output"][0];
        require(item["id"] == item_id && item["arguments"] == ra &&
                    item["status"] == (interrupted ? "incomplete" : "completed"),
                "Responses terminal item changed streamed identity or completion");
        require(event_json(chat_finish[0])["choices"][0]["finish_reason"] ==
                    (interrupted ? "length" : "tool_calls"),
                "Chat hid the interruption");
        if (interrupted) {
            require(response_finish.response.output_history.empty(),
                    "partial tool entered executable history");
            const auto aggregate = Json::parse(make_anthropic_messages_response(
                make_anthropic_response_identity("req", "test"), outcome));
            for (const auto& block : aggregate["content"])
                require(block["type"] != "tool_use", "Anthropic fabricated a partial tool object");
        }
    }
    AnthropicMessagesStream buffered(make_anthropic_response_identity("req", "test"), 10);
    (void)buffered.start();
    (void)buffered.tool_start({0, "write"});
    require(buffered.tool_arguments({0, "{\"content\":\"part"}).empty(), "buffered policy ignored");
    const auto flushed = buffered.tool_arguments({0, "ial\"", true});
    require(flushed.size() == 1 &&
                event_json(flushed[0])["delta"]["partial_json"] == "{\"content\":\"partial\"",
            "buffered parameter boundary changed bytes");
    const auto parsed = parse_anthropic_messages_request(
        nlohmann::json{{"model", "test"},
                       {"messages", {{{"role", "user"}, {"content", "hello"}}}},
                       {"tools",
                        {{{"name", "write"},
                          {"input_schema", {{"type", "object"}}},
                          {"eager_input_streaming", true}}}}},
        {});
    require(parsed.eager_tool_inputs.at("write"), "eager streaming option was lost");

    OpenAIResponsesCreateRequest failed_request;
    failed_request.prompt.model = "test";
    OpenAIResponsesEventStream failed("resp_failed", 1, failed_request, {});
    (void)failed.start();
    (void)failed.reasoning_delta("thought");
    (void)failed.content_delta("writing");
    const auto start = failed.tool_start({0, "write"});
    const auto id    = event_json(start.back())["item"]["id"];
    (void)failed.tool_arguments({0, "{\"content\":\"partial"});
    const auto response = event_json(failed.failed(ApiError{
        .status = 500, .type = "server_error", .message = "invalid tool output"}))["response"];
    require(response["status"] == "failed" && response["output"].size() == 3 &&
                response["output"][0]["content"][0]["text"] == "thought" &&
                response["output"][1]["content"][0]["text"] == "writing" &&
                response["output"][2]["id"] == id &&
                response["output"][2]["status"] == "incomplete" &&
                response["output"][2]["arguments"] == "{\"content\":\"partial",
            "failed Responses snapshot lost previously published output");
}

void protocol_terminal_states() {
    for (const auto reason :
         {FinishReason::StopToken, FinishReason::StopString, FinishReason::OutputLimit,
          FinishReason::ContextCapacity, FinishReason::Cancelled}) {
        const bool completed = reason == FinishReason::StopToken;
        GenerationOutcome outcome;
        outcome.finish_reason = reason;
        outcome.reasoning     = "ready";
        outcome.text          = "writing files";
        outcome.tool_calls    = {{"write", R"({"content":"first"})", ToolCallStatus::Complete},
                                 {"write",
                               completed ? R"({"content":"second"})" : R"({"content":"sec)",
                               completed ? ToolCallStatus::Complete : ToolCallStatus::Incomplete}};

        const auto chat_identity = make_openai_chat_response_identity("test");
        OpenAIChatStream chat(chat_identity, false);
        (void)chat.start();
        (void)chat.reasoning_delta(outcome.reasoning);
        (void)chat.content_delta(outcome.text);
        (void)emit_tools(chat, outcome.tool_calls);
        const auto chat_finish = event_json(chat.finish(outcome).front());
        const auto chat_aggregate =
            Json::parse(make_chat_completion_response(chat_identity, outcome));
        const char* expected_reason =
            completed ? "tool_calls"
            : reason == FinishReason::OutputLimit || reason == FinishReason::ContextCapacity
                ? "length"
                : "stop";
        require(chat_finish["choices"][0]["finish_reason"] == expected_reason &&
                    chat_aggregate["choices"][0]["finish_reason"] == expected_reason,
                "earlier completed call hid the actual terminal reason");

        OpenAIResponsesCreateRequest request;
        request.prompt.model = "test";
        OpenAIResponsesEventStream responses("resp_terminal", 1, request, {});
        (void)responses.start();
        (void)responses.reasoning_delta(outcome.reasoning);
        auto events      = responses.content_delta(outcome.text);
        const auto tools = emit_tools(responses, outcome.tool_calls);
        events.insert(events.end(), tools.begin(), tools.end());
        const auto finished = responses.finish(outcome);
        events.insert(events.end(), finished.events_before_terminal.begin(),
                      finished.events_before_terminal.end());
        const Json output = finished.response.body["output"];
        std::size_t done  = 0;
        for (const auto& wire : events) {
            const auto event = event_json(wire);
            if (event["type"] != "response.output_item.done") continue;
            require(output.at(event["output_index"].get<std::size_t>()) == event["item"],
                    "terminal Responses output rewrote an already completed item");
            ++done;
        }
        require(done == output.size() && done == 4, "missing completed output item");
        const auto aggregate =
            make_openai_response_object("resp_aggregate", 1, request, {}, outcome);
        for (std::size_t i = 0; i < output.size(); ++i)
            require(aggregate.body["output"][i]["status"] == output[i]["status"],
                    "stream and aggregate item statuses differ");
        require(finished.response.output_history.at(0).tool_calls.size() == (completed ? 2 : 1),
                "interrupted call entered executable response history");
    }
}

// Glimmer: an output limit anywhere in a tool turn, including inside an opening tag, reaches both
// protocols as a normal truncated response in both streaming modes; a tag ended by the model
// itself is still a contract violation (the HTTP layer's 500 / api_error).
namespace gl = ninfer::models::glimmer;

gl::FramingTokens glimmer_framing() {
    gl::FramingTokens f;
    f.start = 900; f.message = 901; f.eom = 902; f.eot = 903; f.end_of_text = 904; f.assistant = 905;
    return f;
}

std::shared_ptr<const fi::ToolCallOutputContract> glimmer_tools(ToolChoice choice) {
    const auto tool = [](std::string name) {
        return Json{{"type", "function"},
                    {"function",
                     {{"name", name},
                      {"parameters",
                       {{"type", "object"},
                        {"properties", {{"command", {{"type", "string"}}}}},
                        {"required", {"command"}}}}}}}
            .dump();
    };
    const std::vector<std::string> definitions{tool("Bash"), tool("Write")};
    return fi::select_tool_call_contract(fi::build_tool_call_output_contract(definitions), choice);
}

struct GlimmerRun {
    std::vector<OutputEvent> events;
    std::vector<GeneratedToolCall> calls;
    std::optional<models::frontend::ToolOutputError> error;
};

GlimmerRun run_glimmer(const std::string& wire, FinishReason reason, ToolChoice choice) {
    const auto f = glimmer_framing();
    gl::MessageDecoder decoder(f, gl::InitialState::Header, glimmer_tools(choice), 128, false, true);
    GlimmerRun run;
    const auto feed = [&](TokenId id, std::string_view bytes, bool special) {
        decoder.begin_preview();
        auto step = decoder.preview_token(id, bytes, special, false);
        decoder.commit_preview();
        run.events.insert(run.events.end(), step.events.begin(), step.events.end());
    };
    const std::pair<std::string_view, TokenId> markers[] = {
        {"<|start|>", f.start}, {"<|message|>", f.message}, {"<|eom|>", f.eom}};
    for (std::size_t i = 0; i < wire.size();) {
        bool matched = false;
        for (const auto& [text, id] : markers) {
            if (wire.compare(i, text.size(), text) == 0) {
                feed(id, text, true);
                i += text.size();
                matched = true;
                break;
            }
        }
        if (!matched) feed(1, std::string_view(wire).substr(i++, 1), false);
    }
    decoder.begin_preview();
    auto tail = decoder.preview_finish(reason);
    decoder.commit_preview();
    run.events.insert(run.events.end(), tail.begin(), tail.end());
    run.calls = decoder.take_tool_calls();
    run.error = decoder.error();
    return run;
}

void glimmer_truncation_protocols() {
    const std::string calls  = "<atem:function_calls>\n";
    const std::string invoke = calls + "<atem:invoke name=\"";
    const std::string bash   = " to=Bash<|message|>" + invoke + "Bash\">\n<atem:parameter name=\"command\">ls" +
                             "</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
    const std::string think = " to=self<|message|>List it.<|eom|><|start|>assistant to=commentary<|message|>"
                              "Listing.<|eom|><|start|>assistant";
    struct Point {
        const char* label;
        std::string wire;
        std::size_t complete;
        bool partial;
    };
    const std::vector<Point> points = {
        {"inside the opening calls tag", " to=Bash<|message|><atem:function_ca", 0, false},
        {"inside the invoke tag", " to=Bash<|message|>" + calls + "<atem:inv", 0, false},
        {"inside the tool name", " to=Bash<|message|>" + invoke + "Ba", 0, false},
        {"after reasoning and commentary", think + " to=Bash<|message|>" + invoke + "Ba", 0, false},
        {"inside the arguments", " to=Bash<|message|>" + invoke + "Bash\">\n<atem:parameter name=\"command\">l", 0, true},
        {"between two invokes", bash.substr(0, bash.size() - 22) + "<atem:invoke name=\"Wri", 1, false},
        {"between two tool messages", bash + "<|eom|><|start|>assistant to=Write<|message|>" + calls + "<atem:in", 1, false},
    };
    for (const ToolChoice choice : {ToolChoice{}, ToolChoice{.mode = ToolChoiceMode::Required},
                                    ToolChoice{.constraints = ToolConstraintMode::Automatic}}) {
        for (const auto& point : points) {
            const auto run = run_glimmer(point.wire, FinishReason::OutputLimit, choice);
            require(!run.error, point.label);
            require(run.calls.size() == point.complete + (point.partial ? 1 : 0),
                    "Glimmer truncation changed the call count");
            GenerationOutcome outcome;
            outcome.finish_reason = FinishReason::OutputLimit;
            outcome.tool_calls    = run.calls;
            for (const auto& event : run.events)
                if (const auto* delta = std::get_if<OutputDelta>(&event))
                    (delta->channel == OutputChannel::Reasoning ? outcome.reasoning : outcome.text) += delta->text;
            require(outcome.text.find("<atem") == std::string::npos &&
                        outcome.reasoning.find("<atem") == std::string::npos,
                    "truncated markup leaked into text");

            // Anthropic, streaming: message_delta says max_tokens; only complete tool inputs parse.
            AnthropicMessagesStream anthropic(make_anthropic_response_identity("req", "test"), 10);
            std::vector<std::string> a{anthropic.start()};
            const auto add = [](std::vector<std::string>& to, std::vector<std::string> more) {
                to.insert(to.end(), more.begin(), more.end());
            };
            OpenAIChatStream chat(make_openai_chat_response_identity("test"), false);
            std::vector<std::string> c{chat.start()};
            for (const auto& event : run.events) {
                if (const auto* delta = std::get_if<OutputDelta>(&event)) {
                    if (delta->channel == OutputChannel::Reasoning) {
                        add(a, anthropic.reasoning_delta(delta->text));
                        c.push_back(chat.reasoning_delta(delta->text));
                    } else {
                        add(a, anthropic.content_delta(delta->text));
                        c.push_back(chat.content_delta(delta->text));
                    }
                } else {
                    add(a, deliver(anthropic, event));
                    add(c, deliver(chat, event));
                }
            }
            add(a, anthropic.finish(outcome));
            add(c, chat.finish(outcome));
            std::string stop;
            bool message_stop = false;
            for (const auto& wire : a) {
                if (wire.empty()) continue;
                const auto value = event_json(wire);
                require(value["type"] != "error", "Anthropic stream reported an error");
                if (value["type"] == "message_delta") stop = value["delta"]["stop_reason"];
                if (value["type"] == "message_stop") message_stop = true;
            }
            require(stop == "max_tokens" && message_stop, "Anthropic stream hid the truncation");
            // Anthropic, non-streaming.
            const auto aggregate = Json::parse(
                make_anthropic_messages_response(make_anthropic_response_identity("req", "test"), outcome));
            std::size_t tool_blocks = 0;
            for (const auto& block : aggregate["content"])
                if (block["type"] == "tool_use") ++tool_blocks;
            require(aggregate["stop_reason"] == "max_tokens" && tool_blocks == point.complete,
                    "Anthropic aggregate fabricated or lost a tool call");
            // OpenAI Chat, streaming and non-streaming.
            std::string finish;
            for (const auto& wire : c) {
                if (wire.empty() || wire.find("[DONE]") != std::string::npos) continue;
                const auto value = event_json(wire);
                require(!value.contains("error"), "Chat stream reported an error");
                if (!value["choices"].empty() && value["choices"][0]["finish_reason"].is_string())
                    finish = value["choices"][0]["finish_reason"];
            }
            require(finish == "length", "Chat stream hid the truncation");
            const auto chat_aggregate =
                Json::parse(make_chat_completion_response(make_openai_chat_response_identity("test"), outcome));
            const auto& message = chat_aggregate["choices"][0]["message"];
            const std::size_t chat_calls =
                message.contains("tool_calls") && message["tool_calls"].is_array() ? message["tool_calls"].size() : 0;
            // Chat lists an interrupted call as published (its arguments end where the cut was),
            // as it already did for a cut inside the arguments; a cut tag adds no call.
            require(chat_aggregate["choices"][0]["finish_reason"] == "length" && chat_calls == run.calls.size(),
                    "Chat aggregate fabricated or lost a tool call");
        }
    }
    // Real disagreements keep failing: the model ending the turn inside the tag (constrained), or
    // markup that is not a tool call at all, even when the output limit follows.
    for (const auto& [wire, reason] :
         {std::pair<std::string, FinishReason>{" to=Bash<|message|>" + calls + "<atem:inv", FinishReason::StopToken},
          {" to=Bash<|message|>" + calls + "<atem:inv<|eom|><|start|>assistant to=user<|message|>x",
           FinishReason::OutputLimit},
          {" to=Bash<|message|>" + calls + "<bogus", FinishReason::OutputLimit}}) {
        const auto run = run_glimmer(wire, reason, ToolChoice{});
        require(run.error && run.error->kind == models::frontend::ToolOutputErrorKind::ContractViolation,
                "a malformed Glimmer tool call stopped being a contract violation");
        bool logic = false;
        try {
            std::rethrow_exception(run.error->exception());
        } catch (const std::logic_error& error) {
            logic = std::string(error.what()).find("tool constraint/decoder disagreement") == 0;
        }
        require(logic, "contract violation no longer surfaces as an internal error");
    }
}
} // namespace

int main() {
    try {
        long_arguments();
        json_parameters_and_errors();
        buffered_normalization();
        strict_constant_whitespace();
        interruption_and_continuation();
        protocols();
        protocol_terminal_states();
        glimmer_truncation_protocols();
        std::cout << "ok\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
