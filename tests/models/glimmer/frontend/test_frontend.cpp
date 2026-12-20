// Muse Glimmer frontend tests: chat template goldens, tokenizer parity, output decoding,
// grammar and thinking-budget behaviour.
//
// The tokenizer is the model's own tokenizer.json, so the suite needs the checkpoint's resource
// files. Set GLIMMER_MODEL_DIR (default ~/models/Muse-Glimmer-1.5-30B-NVFP4); without them the
// test exits 77 (skipped). The chat template and goldens live in fixtures/.

#include "models/common/frontend/chat_template.h"
#include "models/common/frontend/digest.h"
#include "models/common/qwen/frontend/tool_contract.h"
#include "models/glimmer/frontend/chat_template.h"
#include "models/glimmer/frontend/frontend.h"
#include "models/glimmer/frontend/media_expansion.h"
#include "models/glimmer/frontend/message_decoder.h"
#include "models/glimmer/frontend/prepared_prompt.h"
#include "models/glimmer/frontend/resources.h"
#include "text/jinja.h"
#include "text/tokenizer.h"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <nlohmann/json.hpp>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <span>
#include <string>
#include <tuple>
#include <vector>

namespace {
using namespace ninfer;
namespace gl = ninfer::models::glimmer;
using Json   = nlohmann::ordered_json;

constexpr const char* kTemplateSha256 =
    "ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3";
constexpr std::uint32_t kEmbeddingRows = 202048;
constexpr const char* kDate            = "2026-12-19";

int g_checks = 0;

void require(bool condition, const std::string& message) {
    ++g_checks;
    if (!condition) throw std::runtime_error("test assertion failed: " + message);
}

template <class F> void expect_throw(F&& body, const std::string& what, const char* needle = "") {
    bool thrown = false;
    try {
        body();
    } catch (const std::exception& error) {
        thrown = std::string(error.what()).find(needle) != std::string::npos;
        if (!thrown) std::cerr << "unexpected error text: " << error.what() << "\n";
    }
    require(thrown, what);
}

std::string read_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read file: " + path.string());
    std::ostringstream out;
    out << in.rdbuf();
    return out.str();
}

std::filesystem::path fixtures() {
    return std::filesystem::path(NINFER_SOURCE_DIR) / "tests/models/glimmer/frontend/fixtures";
}

std::filesystem::path model_dir() {
    if (const char* env = std::getenv("GLIMMER_MODEL_DIR")) return env;
    if (const char* home = std::getenv("HOME"))
        return std::filesystem::path(home) / "models/Muse-Glimmer-1.5-30B-NVFP4";
    return {};
}

// ---- environment ----------------------------------------------------------------------------

struct Env {
    std::string tokenizer_json, tokenizer_config, chat_template, generation_config;
    gl::FrontendResources resources;
    std::optional<gl::Frontend> frontend;
    std::optional<gl::CompiledChatTemplate> chat;
    std::string raw_template;

    Env() {
        const auto dir   = model_dir();
        tokenizer_json   = read_file(dir / "tokenizer.json");
        tokenizer_config = read_file(dir / "tokenizer_config.json");
        generation_config = read_file(dir / "generation_config.json");
        chat_template    = read_file(fixtures() / "chat_template.jinja");
        raw_template     = chat_template;
        const auto digest = models::frontend::sha256_hex(models::frontend::sha256(chat_template));
        require(digest == kTemplateSha256, "fixture chat template differs from the pinned SHA-256");
        require(read_file(dir / "chat_template.jinja") == chat_template,
                "model chat template differs from the fixture copy");
        resources.text.tokenizer_json         = tokenizer_json;
        resources.text.tokenizer_config_json  = tokenizer_config;
        resources.text.chat_template_jinja    = chat_template;
        resources.text.generation_config_json = generation_config;
        gl::parse_resources(resources, kEmbeddingRows);
        models::frontend::FrontendOptions options;
        options.vision_enabled = false;
        options.max_context    = 32768;
        frontend.emplace(gl::make_frontend(resources, options));
        chat.emplace(models::frontend::load_chat_template(resources.text, {}));
    }

    const text::Tokenizer& tokenizer() const { return *resources.text.tokenizer; }
    const gl::FramingTokens& framing() const { return resources.framing; }
};

// ---- message and option builders ------------------------------------------------------------

ChatMessage chat_msg(ChatRole role, std::string text) {
    ChatMessage m;
    m.role = role;
    m.parts.push_back({.text = std::move(text)});
    return m;
}

PromptOptions options_with(const Json& kwargs = Json::object()) {
    PromptOptions options;
    Json merged = kwargs;
    if (!merged.contains("current_date")) merged["current_date"] = kDate;
    options.chat_template_kwargs_json = merged.dump();
    return options;
}

std::string render(Env& env, std::vector<ChatMessage> messages, const PromptOptions& options) {
    return env.chat->render(messages, options).output.text;
}

std::string raw_render(Env& env, Json context) {
    context["bos_token"] = "<|begin_of_text|>";
    context["eos_token"] = "<|end_of_text|>";
    if (!context.contains("add_generation_prompt")) context["add_generation_prompt"] = true;
    if (!context.contains("current_date")) context["current_date"] = kDate;
    return text::JinjaTemplate(env.raw_template, "chat_template.jinja").render(context).text;
}

std::string weather_tool() {
    return Json{{"type", "function"},
                {"function",
                 {{"name", "get_weather"},
                  {"description", "Get current weather for a city"},
                  {"parameters",
                   {{"type", "object"},
                    {"properties", {{"city", {{"type", "string"}}}, {"days", {{"type", "integer"}}}}},
                    {"required", {"city"}}}}}}}
        .dump();
}

std::string add_tool(bool strict) {
    return Json{{"type", "function"},
                {"function",
                 {{"name", "add"},
                  {"description", "Add two integers"},
                  {"strict", strict},
                  {"parameters",
                   {{"type", "object"},
                    {"properties", {{"a", {{"type", "integer"}}}, {"b", {{"type", "integer"}}}}},
                    {"required", {"a", "b"}},
                    {"additionalProperties", false}}}}}}
        .dump();
}

std::string echo_tool(bool strict) {
    return Json{{"type", "function"},
                {"function",
                 {{"name", "echo"},
                  {"description", "Echo text"},
                  {"strict", strict},
                  {"parameters",
                   {{"type", "object"},
                    {"properties", {{"text", {{"type", "string"}}}}},
                    {"required", {"text"}},
                    {"additionalProperties", false}}}}}}
        .dump();
}

std::string typed_tool() {
    return Json{{"type", "function"},
                {"function",
                 {{"name", "typed"},
                  {"description", "Typed parameters"},
                  {"parameters",
                   {{"type", "object"},
                    {"properties",
                     {{"flag", {{"type", "boolean"}}},
                      {"items", {{"type", "array"}}},
                      {"cfg", {{"type", "object"}}},
                      {"note", {{"type", Json::array({"string", "null"})}}},
                      {"count", {{"type", "integer"}}},
                      {"label", {{"type", "string"}}}}}}}}}}
        .dump();
}

// ---- part 1: chat template goldens ----------------------------------------------------------

void test_template_goldens(Env& env) {
    // The stock template, unmodified, through the engine with the exact HF contexts.
    for (const char* name : {"c1_basic", "c2_tools", "c3_namespace", "c4_parallel"}) {
        const auto context = Json::parse(read_file(fixtures() / (std::string(name) + ".json")));
        const auto expected = read_file(fixtures() / (std::string(name) + ".ref"));
        const auto actual   = text::JinjaTemplate(env.raw_template, name).render(context).text;
        require(actual == expected, std::string("engine render differs from transformers: ") + name);
    }

    // c1: system + user at effort high.
    {
        PromptOptions options = options_with();
        options.reasoning_effort = ReasoningEffort::High;
        const auto text = render(env, {chat_msg(ChatRole::System, "You are a helpful assistant."),
                                       chat_msg(ChatRole::User, "What is 84 * 3 / 2?")},
                                 options);
        require(text == read_file(fixtures() / "c1_basic.ref"), "wrapper c1 golden");
    }

    // c2: tools, history with reasoning and tool call, tool result, image.
    {
        PromptOptions options    = options_with();
        options.reasoning_effort = ReasoningEffort::Medium;
        options.tool_jsons       = {weather_tool(),
                                    Json{{"type", "function"},
                                         {"function", {{"name", "ping"}, {"description", ""}, {"parameters", Json::object()}}}}
                                        .dump()};
        std::vector<ChatMessage> messages;
        messages.push_back(chat_msg(ChatRole::User, "Weather in Taipei for 3 days?"));
        auto call_turn              = chat_msg(ChatRole::Assistant, "Let me check.");
        call_turn.reasoning_content = "Need the weather tool.";
        call_turn.tool_calls.push_back(
            {"call_1", "get_weather", R"({"city":"Taipei","days":3})"});
        messages.push_back(call_turn);
        auto result         = chat_msg(ChatRole::Tool, R"({"temp": 18, "sky": "rain"})");
        result.tool_call_id = "call_1";
        messages.push_back(result);
        messages.push_back(chat_msg(ChatRole::Assistant, "Taipei: 18C and rainy."));
        ChatMessage last;
        last.role = ChatRole::User;
        last.parts.push_back({.kind  = MessagePartKind::Media,
                              .media = {.kind = MediaKind::Image, .bytes = {1, 2, 3}}});
        last.parts.push_back({.text = "And what is in this <|eot|> picture?"});
        messages.push_back(last);
        const auto rendered = env.chat->render(messages, options);
        require(rendered.output.text == read_file(fixtures() / "c2_tools.ref"), "wrapper c2 golden");
        require(rendered.media.size() == 1 && rendered.media[0].kind == MediaKind::Image &&
                    rendered.output.text.substr(rendered.media[0].bytes.begin,
                                                rendered.media[0].bytes.end -
                                                    rendered.media[0].bytes.begin) == "<|patch|>",
                "c2 media placeholder location");
        require(rendered.initial_state == gl::InitialState::Header && rendered.thinking_enabled,
                "c2 initial state");
    }

    // The default strength is 512 and every level maps to the template's table.
    {
        const std::vector<std::pair<std::optional<ReasoningEffort>, const char*>> levels = {
            {std::nullopt, "Reasoning strength: 512."},
            {ReasoningEffort::Low, "Reasoning strength: 8."},
            {ReasoningEffort::Medium, "Reasoning strength: 32."},
            {ReasoningEffort::High, "Reasoning strength: 256."},
            {ReasoningEffort::XHigh, "Reasoning strength: 512."},
            {ReasoningEffort::Max, "Reasoning strength: 512."},
            {ReasoningEffort::Minimal, "Reasoning strength: 8."},
        };
        for (const auto& [effort, expect] : levels) {
            PromptOptions options = options_with();
            options.reasoning_effort = effort;
            const auto text = render(env, {chat_msg(ChatRole::User, "hi")}, options);
            require(text.find(expect) != std::string::npos, std::string("effort line ") + expect);
        }
    }

    // A system message that states its own strength suppresses the generated line.
    {
        const auto text = render(env,
                                 {chat_msg(ChatRole::System, "Reasoning strength: 3."),
                                  chat_msg(ChatRole::User, "hi")},
                                 options_with());
        require(text.find("Reasoning strength: 3.") != std::string::npos &&
                    text.find("Reasoning strength: 512.") == std::string::npos,
                "system strength override");
        const auto reference = raw_render(
            env, Json{{"messages", Json::array({{{"role", "system"}, {"content", "Reasoning strength: 3."}},
                                                {{"role", "user"}, {"content", "hi"}}})}});
        require(text == reference, "system strength override equals the reference render");
    }

    // response_format: only a json_schema with a mapping schema produces the hint.
    {
        const auto plain = render(env, {chat_msg(ChatRole::User, "hi")}, options_with());
        OutputConstraint schema{.kind   = OutputConstraintKind::JsonSchema,
                                .source = R"({"type":"object","properties":{"ans":{"type":"string"}}})"};
        PromptOptions with = options_with();
        with.chat_template_kwargs_json =
            gl::chat_template_kwargs_with_response_format(with.chat_template_kwargs_json, schema);
        const auto hinted = render(env, {chat_msg(ChatRole::User, "hi")}, with);
        require(hinted != plain && hinted.size() > plain.size(), "json_schema adds a system hint");
        const auto reference = raw_render(
            env,
            Json{{"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})},
                 {"response_format",
                  {{"type", "json_schema"},
                   {"json_schema", {{"schema", Json::parse(schema.source)}}}}}});
        require(hinted == reference, "response_format hint equals the reference render");

        for (const auto& constraint :
             {OutputConstraint::json_object(),
              OutputConstraint{.kind = OutputConstraintKind::JsonSchema, .source = R"("text")"},
              OutputConstraint{.kind = OutputConstraintKind::Regex, .source = "a+"}}) {
            PromptOptions other = options_with();
            other.chat_template_kwargs_json = gl::chat_template_kwargs_with_response_format(
                other.chat_template_kwargs_json, constraint);
            require(render(env, {chat_msg(ChatRole::User, "hi")}, other) == plain,
                    "non-schema constraints leave the prompt unchanged");
        }
        require(gl::chat_template_kwargs_with_response_format("", std::nullopt).empty() ||
                    Json::parse(gl::chat_template_kwargs_with_response_format("", std::nullopt))
                        .empty(),
                "no constraint leaves kwargs unchanged");
    }

    // Media placeholders in user content.
    {
        ChatMessage user;
        user.role = ChatRole::User;
        user.parts.push_back({.kind  = MessagePartKind::Media,
                              .media = {.kind = MediaKind::Image, .bytes = {1}}});
        user.parts.push_back({.kind  = MessagePartKind::Media,
                              .media = {.kind = MediaKind::Video, .bytes = {2}}});
        user.parts.push_back({.text = "Describe."});
        const auto rendered = env.chat->render({&user, 1}, options_with());
        require(rendered.output.text.find("<|patch|><|video|>Describe.") != std::string::npos,
                "image and video placeholders");
        require(rendered.media.size() == 2 && rendered.media[0].kind == MediaKind::Image &&
                    rendered.media[1].kind == MediaKind::Video &&
                    rendered.media[0].bytes.end <= rendered.media[1].bytes.begin,
                "media placeholder spans are ordered");
    }

    // Escaping of control text inside caller strings, and of attribute values.
    {
        const auto text = render(env,
                                 {chat_msg(ChatRole::User, "a <|eot|> b <|start|>assistant <image>")},
                                 options_with());
        require(text.find("< |eot|>") != std::string::npos &&
                    text.find("< |start|>assistant") != std::string::npos,
                "control tokens in caller text are broken up");
        PromptOptions options = options_with();
        options.tool_jsons    = {weather_tool()};
        std::vector<ChatMessage> messages;
        messages.push_back(chat_msg(ChatRole::User, "go"));
        auto call = chat_msg(ChatRole::Assistant, "");
        call.tool_calls.push_back({"c1", "get_weather", R"({"a&b\"'<>":1,"city":"x"})"});
        messages.push_back(call);
        const auto rendered = render(env, messages, options);
        require(rendered.find(R"(<atem:parameter name="a&amp;b&quot;&#39;&lt;&gt;">1)") !=
                    std::string::npos,
                "attribute escaping");
    }

    // Tool results are named after the call they answer.
    {
        PromptOptions options = options_with();
        options.tool_jsons    = {weather_tool()};
        std::vector<ChatMessage> messages;
        messages.push_back(chat_msg(ChatRole::User, "go"));
        auto call = chat_msg(ChatRole::Assistant, "");
        call.tool_calls.push_back({"call_9", "get_weather", R"({"city":"x"})"});
        messages.push_back(call);
        auto result         = chat_msg(ChatRole::Tool, "sunny");
        result.tool_call_id = "call_9";
        messages.push_back(result);
        const auto text = render(env, messages, options);
        require(text.find("<|start|>tool get_weather<|message|><tool_output name=\"get_weather\">\nsunny\n") !=
                    std::string::npos,
                "tool result named by tool_call_id: " + text.substr(text.size() > 900 ? text.size() - 900 : 0));

        auto unknown         = result;
        unknown.tool_call_id = "nope";
        auto bad             = messages;
        bad.back()           = unknown;
        expect_throw([&] { (void)render(env, bad, options); }, "unknown tool_call_id rejected",
                     "matches no earlier tool call");
        auto missing         = result;
        missing.tool_call_id = "";
        bad.back()           = missing;
        expect_throw([&] { (void)render(env, bad, options); }, "empty tool_call_id rejected",
                     "requires a tool_call_id");
    }
}

// ---- part 2: reasoning effort and thinking-off mapping --------------------------------------

std::string strength_line(Env& env, const PromptOptions& options) {
    const auto text = render(env, {chat_msg(ChatRole::User, "hi")}, options);
    const auto at   = text.find("Reasoning strength: ");
    require(at != std::string::npos, "strength line present");
    return text.substr(at, text.find('\n', at) - at);
}

void test_reasoning_requests(Env& env) {
    const auto off_line = "Reasoning strength: 8.";

    // Every way to ask for no thinking renders at the lowest strength and is not rejected.
    {
        PromptOptions typed = options_with();
        typed.reasoning_effort = ReasoningEffort::None;
        require(strength_line(env, typed) == off_line, "typed reasoning_effort none -> low");

        PromptOptions minimal = options_with();
        minimal.reasoning_effort = ReasoningEffort::Minimal;
        require(strength_line(env, minimal) == off_line, "typed minimal -> low");

        PromptOptions disabled = options_with();
        disabled.enable_thinking = false;
        require(strength_line(env, disabled) == off_line, "typed enable_thinking=false -> low");

        PromptOptions via_kwargs = options_with({{"enable_thinking", false}});
        require(strength_line(env, via_kwargs) == off_line, "kwargs enable_thinking=false -> low");

        PromptOptions defaulted = options_with();
        defaulted.defaults.enable_thinking = false;
        require(strength_line(env, defaulted) == off_line, "server default thinking off -> low");

        for (const char* name : {"none", "off"}) {
            PromptOptions text = options_with({{"reasoning_effort", name}});
            require(strength_line(env, text) == off_line,
                    std::string("kwargs reasoning_effort ") + name + " -> low");
        }
    }
    {
        PromptOptions options = options_with();
        options.enable_thinking = false;
        const auto messages = std::vector<ChatMessage>{chat_msg(ChatRole::User, "hi")};
        const auto rendered = env.chat->render(messages, options);
        require(rendered.thinking_enabled, "thinking-off request keeps reasoning routing on");
    }

    // Explicit enable_thinking=true or no request leaves the default strength.
    {
        PromptOptions enabled = options_with();
        enabled.enable_thinking = true;
        require(strength_line(env, enabled) == "Reasoning strength: 512.", "enable_thinking=true");
        require(strength_line(env, options_with()) == "Reasoning strength: 512.", "default");
    }

    // Spellings and aliases.
    {
        require(strength_line(env, options_with({{"reasoning_effort", "medium"}})) ==
                    "Reasoning strength: 32.",
                "kwargs medium");
        require(strength_line(env, options_with({{"reasoning_effort", "max"}})) ==
                    "Reasoning strength: 512.",
                "kwargs max -> xhigh");
        require(strength_line(env, options_with({{"reasoning_strength", "high"}})) ==
                    "Reasoning strength: 256.",
                "reasoning_strength alias");
        PromptOptions same = options_with({{"reasoning_effort", "high"}});
        same.reasoning_effort = ReasoningEffort::High;
        require(strength_line(env, same) == "Reasoning strength: 256.", "agreeing sources");
    }

    // Unknown values and contradictions are rejected.
    {
        expect_throw([&] { (void)strength_line(env, options_with({{"reasoning_effort", "bogus"}})); },
                     "unknown effort rejected", "reasoning");
        expect_throw([&] { (void)strength_line(env, options_with({{"reasoning_effort", 7}})); },
                     "non-string effort rejected");
        expect_throw([&] { (void)strength_line(env, options_with({{"reasoning_effort", ""}})); },
                     "empty effort rejected");
        PromptOptions conflict = options_with({{"reasoning_effort", "low"}});
        conflict.reasoning_effort = ReasoningEffort::High;
        bool conflicting = false;
        try {
            (void)strength_line(env, conflict);
        } catch (const RequestError& error) {
            conflicting = error.kind() == RequestErrorKind::ConflictingPromptOptions;
        }
        require(conflicting, "differing efforts conflict");

        PromptOptions on_none = options_with();
        on_none.enable_thinking = true;
        on_none.reasoning_effort = ReasoningEffort::None;
        conflicting = false;
        try {
            (void)strength_line(env, on_none);
        } catch (const RequestError& error) {
            conflicting = error.kind() == RequestErrorKind::ConflictingPromptOptions;
        }
        require(conflicting, "enable_thinking=true with effort none conflicts");

        PromptOptions off_high = options_with();
        off_high.enable_thinking = false;
        off_high.reasoning_effort = ReasoningEffort::High;
        conflicting = false;
        try {
            (void)strength_line(env, off_high);
        } catch (const RequestError& error) {
            conflicting = error.kind() == RequestErrorKind::ConflictingPromptOptions;
        }
        require(conflicting, "enable_thinking=false with effort high conflicts");
    }

    // Other template options stay validated.
    expect_throw([&] { (void)strength_line(env, options_with({{"current_date", 5}})); },
                 "current_date must be a string", "current_date");
}

// ---- part 3: tokenizer parity ---------------------------------------------------------------

void test_tokenizer(Env& env) {
    const auto& tokenizer = env.tokenizer();
    std::ifstream texts(fixtures() / "tokenizer_corpus.jsonl");
    std::ifstream ids(fixtures() / "tokenizer_corpus.hf_ids.txt");
    require(bool(texts) && bool(ids), "tokenizer corpus is readable");
    std::string text_line, id_line;
    int cases = 0;
    while (std::getline(texts, text_line) && std::getline(ids, id_line)) {
        const auto text     = Json::parse(text_line).get<std::string>();
        const auto expected = Json::parse(id_line).get<std::vector<TokenId>>();
        const auto actual   = tokenizer.encode(text);
        require(actual == expected, "tokenizer ids differ from HF tokenizers on corpus line " +
                                        std::to_string(cases));
        require(tokenizer.decode(actual) == text, "tokenizer round trip on corpus line " +
                                                      std::to_string(cases));
        ++cases;
    }
    require(cases >= 10, "tokenizer corpus has cases");

    // The rendered goldens tokenize like HF too (the template emits BOS itself).
    const auto& f = env.framing();
    require(f.start == 200022 && f.message == 200023 && f.eom == 200007 && f.eot == 200008 &&
                f.end_of_text == 200001 && f.assistant == 140680 && f.image_patch == 200092 &&
                f.video_patch == 200091,
            "framing token ids");
    require(env.resources.text.stop_token_ids ==
                std::vector<TokenId>({200001, 200008}) ||
                env.resources.text.stop_token_ids == std::vector<TokenId>({200008, 200001}),
            "stop set is {end_of_text, eot}; eom never stops");
    const auto bos = tokenizer.encode("<|begin_of_text|>hi");
    require(bos.size() == 2 && bos.front() == 200000, "BOS is only the template's");
    require(env.resources.sampling.top_k == 64 && env.resources.sampling.top_p > 0.94F &&
                env.resources.sampling.top_p < 0.96F,
            "sampling defaults from generation_config");
    require(env.resources.control_to_user &&
                *env.resources.control_to_user ==
                    std::vector<TokenId>({200007, 200022, 140680, 328, 76976, 200023}),
            "control suffix to user");
    require(env.resources.control_to_header &&
                *env.resources.control_to_header == std::vector<TokenId>({200007, 200022, 140680}),
            "control suffix to header");
}

// ---- part 4: output decoding ----------------------------------------------------------------

struct Collected {
    std::string reasoning;
    std::string content;
    std::vector<GeneratedToolCall> calls;
    std::vector<std::string> deltas; // per call, concatenated ToolArgumentsDelta text

    void append(const models::frontend::PublishedOutput& events) {
        for (const auto& event : events) {
            if (const auto* delta = std::get_if<OutputDelta>(&event)) {
                (delta->channel == OutputChannel::Reasoning ? reasoning : content) += delta->text;
            } else if (const auto* start = std::get_if<ToolCallStart>(&event)) {
                require(start->index == calls.size(), "tool call start index");
                calls.push_back({start->name, {}, ToolCallStatus::InProgress});
                deltas.emplace_back();
            } else if (const auto* args = std::get_if<ToolArgumentsDelta>(&event)) {
                require(args->index < calls.size(), "tool arguments index");
                calls[args->index].arguments_json += args->text;
                deltas[args->index] += args->text;
            } else if (const auto* end = std::get_if<ToolCallEnd>(&event)) {
                require(end->index < calls.size(), "tool end index");
                calls[end->index].status = end->status;
            }
        }
    }
};

struct DecodeResult {
    Collected out;
    std::vector<GeneratedToolCall> taken;
    std::optional<models::frontend::ToolOutputError> error;
    ToolCallParseDiagnostics diagnostics;
    gl::FramingDiagnostics framing;
    bool operator==(const DecodeResult& other) const {
        return out.reasoning == other.out.reasoning && out.content == other.out.content &&
               out.calls == other.out.calls && taken == other.taken &&
               error.has_value() == other.error.has_value() &&
               diagnostics == other.diagnostics &&
               framing.implicit_message_ends == other.framing.implicit_message_ends &&
               framing.recovered_headers == other.framing.recovered_headers &&
               framing.stray_message_tokens == other.framing.stray_message_tokens &&
               framing.header_fallbacks == other.framing.header_fallbacks &&
               framing.dropped_messages == other.framing.dropped_messages &&
               framing.foreign_role == other.framing.foreign_role;
    }
};

struct Atom {
    bool special = false;
    TokenId id   = -1;
    std::string text;
};

// Splits a wire string on the four framing markers.
std::vector<Atom> atoms(const std::string& wire, const gl::FramingTokens& f) {
    const std::pair<std::string_view, TokenId> markers[] = {
        {"<|start|>", f.start}, {"<|message|>", f.message}, {"<|eom|>", f.eom}};
    std::vector<Atom> result;
    std::string buffer;
    std::size_t i = 0;
    while (i < wire.size()) {
        bool matched = false;
        for (const auto& [text, id] : markers) {
            if (wire.compare(i, text.size(), text) == 0) {
                if (!buffer.empty()) result.push_back({false, -1, std::move(buffer)});
                buffer.clear();
                result.push_back({true, id, {}});
                i += text.size();
                matched = true;
                break;
            }
        }
        if (!matched) buffer.push_back(wire[i++]);
    }
    if (!buffer.empty()) result.push_back({false, -1, std::move(buffer)});
    return result;
}

enum class Cut { None, Bytes, At };

std::vector<Atom> split_atoms(const std::vector<Atom>& source, Cut cut, std::size_t position) {
    std::vector<Atom> result;
    std::size_t offset = 0;
    for (const auto& atom : source) {
        if (atom.special) {
            result.push_back(atom);
            continue;
        }
        if (cut == Cut::None) {
            result.push_back(atom);
        } else if (cut == Cut::Bytes) {
            for (const char c : atom.text) result.push_back({false, -1, std::string(1, c)});
        } else if (position > offset && position < offset + atom.text.size()) {
            result.push_back({false, -1, atom.text.substr(0, position - offset)});
            result.push_back({false, -1, atom.text.substr(position - offset)});
        } else {
            result.push_back(atom);
        }
        offset += atom.text.size();
    }
    return result;
}

std::size_t text_bytes(const std::vector<Atom>& source) {
    std::size_t total = 0;
    for (const auto& atom : source)
        if (!atom.special) total += atom.text.size();
    return total;
}

DecodeResult run_decoder(const gl::FramingTokens& framing,
                         const std::shared_ptr<const models::qwen::frontend::ToolCallOutputContract>& tools,
                         const std::vector<Atom>& stream, FinishReason finish,
                         gl::InitialState initial = gl::InitialState::Header) {
    gl::MessageDecoder decoder(framing, initial, tools, 128, false, true);
    DecodeResult result;
    for (const auto& atom : stream) {
        decoder.begin_preview();
        const auto step =
            atom.special
                ? decoder.preview_token(atom.id, atom.id == framing.message ? "<|message|>" : "<|x|>",
                                        true, false)
                : decoder.preview_token(1, atom.text, false, false);
        result.out.append(step.events);
        decoder.commit_preview();
        require(step.in_reasoning_after == decoder.in_reasoning(), "in_reasoning_after matches");
    }
    decoder.begin_preview();
    result.out.append(decoder.preview_finish(finish));
    decoder.commit_preview();
    result.taken     = decoder.take_tool_calls();
    result.error     = decoder.error();
    result.diagnostics = decoder.diagnostics();
    result.framing   = decoder.framing_diagnostics();
    return result;
}

// Runs the wire unsplit, then split at every byte boundary and as single bytes; all runs must
// produce identical results.
DecodeResult decode_all_splits(Env& env, const std::string& wire,
                               const std::shared_ptr<const models::qwen::frontend::ToolCallOutputContract>& tools,
                               FinishReason finish = FinishReason::StopToken,
                               gl::InitialState initial = gl::InitialState::Header) {
    const auto base   = atoms(wire, env.framing());
    const auto whole  = run_decoder(env.framing(), tools, split_atoms(base, Cut::None, 0), finish, initial);
    const auto single = run_decoder(env.framing(), tools, split_atoms(base, Cut::Bytes, 0), finish, initial);
    require(single == whole, "single-byte stream differs from the whole stream: " + wire);
    for (std::size_t at = 1; at < text_bytes(base); ++at) {
        const auto split =
            run_decoder(env.framing(), tools, split_atoms(base, Cut::At, at), finish, initial);
        require(split == whole,
                "split at byte " + std::to_string(at) + " differs from the whole stream: " + wire);
    }
    return whole;
}

std::shared_ptr<const models::qwen::frontend::ToolCallOutputContract>
contract(std::vector<std::string> tools, ToolChoice choice = {}) {
    if (tools.empty()) return nullptr;
    const auto declared = models::qwen::frontend::build_tool_call_output_contract(tools);
    return models::qwen::frontend::select_tool_call_contract(declared, choice);
}

std::string call_body(const std::string& name, const std::string& parameters) {
    return "<atem:function_calls>\n<atem:invoke name=\"" + name + "\">\n" + parameters +
           "</atem:invoke>\n</atem:function_calls>";
}

std::string param(const std::string& key, const std::string& value) {
    return "<atem:parameter name=\"" + key + "\">" + value + "</atem:parameter>\n";
}

void test_decoder(Env& env) {
    const auto weather = contract({weather_tool()});
    const auto both    = contract({weather_tool(), add_tool(false)});
    // Unconstrained declarations: malformed or unknown tool output falls back to content.
    const auto loose = contract({weather_tool()}, {.constraints = ToolConstraintMode::Automatic});

    // reasoning then answer
    {
        const auto r = decode_all_splits(
            env, " to=self<|message|>plan<|eom|><|start|>assistant to=user<|message|>answer", nullptr);
        require(r.out.reasoning == "plan" && r.out.content == "answer" && r.out.calls.empty() &&
                    !r.error,
                "reasoning then answer");
    }

    // reasoning, commentary before a call, then the call (spec 1.7)
    {
        const std::string wire =
            " to=self<|message|>Need the weather tool.<|eom|><|start|>assistant to=commentary<|message|>"
            "Let me check.<|eom|><|start|>assistant to=get_weather<|message|>" +
            call_body("get_weather", param("city", "Taipei") + param("days", "3"));
        const auto r = decode_all_splits(env, wire, weather);
        require(r.out.reasoning == "Need the weather tool." && r.out.content == "Let me check." &&
                    r.out.calls.size() == 1 && r.out.calls[0].name == "get_weather" &&
                    r.out.calls[0].status == ToolCallStatus::Complete &&
                    Json::parse(r.out.calls[0].arguments_json) == Json::parse(R"({"city":"Taipei","days":3})"),
                "reasoning + commentary + call: " + r.out.calls[0].arguments_json);
        require(r.taken.size() == 1 && r.taken[0] == r.out.calls[0], "taken calls equal events");
        require(r.diagnostics.structured_call_count == 1 && r.diagnostics.marker_seen &&
                    r.diagnostics.schema_mismatch_arguments == 0,
                "call diagnostics");
        require(r.out.deltas[0].find(R"("city":"Taipei")") != std::string::npos, "argument deltas");
    }

    // several invokes in one message, and parallel calls across <|eom|>
    {
        const std::string two =
            "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n" + param("city", "A") +
            "</atem:invoke>\n<atem:invoke name=\"add\">\n" + param("a", "1") + param("b", "2") +
            "</atem:invoke>\n</atem:function_calls>";
        const auto r = decode_all_splits(env, " to=get_weather<|message|>" + two, both);
        require(r.out.calls.size() == 2 && r.out.calls[0].name == "get_weather" &&
                    r.out.calls[1].name == "add" &&
                    Json::parse(r.out.calls[1].arguments_json) == Json::parse(R"({"a":1,"b":2})"),
                "two invokes in one message");

        const std::string parallel =
            " to=get_weather<|message|>" + call_body("get_weather", param("city", "A")) +
            "<|eom|><|start|>assistant to=add<|message|>" +
            call_body("add", param("a", "3") + param("b", "4"));
        const auto p = decode_all_splits(env, parallel, both);
        require(p.out.calls.size() == 2 && p.out.calls[0].status == ToolCallStatus::Complete &&
                    p.out.calls[1].name == "add" && p.diagnostics.structured_call_count == 2,
                "parallel calls");

        const auto serial = contract({weather_tool(), add_tool(false)}, {.parallel = false});
        const auto s      = decode_all_splits(env, parallel, serial);
        require(s.error && s.out.calls.size() == 1, "parallel=false rejects a second call");
    }

    // an echoed invoke inside reasoning is not a call
    {
        const auto r = decode_all_splits(
            env,
            " to=self<|message|>I might write " + call_body("get_weather", param("city", "X")) +
                "<|eom|><|start|>assistant to=user<|message|>ok",
            weather);
        require(r.out.calls.empty() && r.out.reasoning.find("<atem:invoke") != std::string::npos &&
                    r.out.content == "ok" && !r.error,
                "echoed invoke in reasoning");
    }

    // string parameters stay raw strings ("123" is not turned into a number)
    {
        const auto r = decode_all_splits(
            env, " to=get_weather<|message|>" + call_body("get_weather", param("city", "123")), weather);
        require(r.out.calls.size() == 1 &&
                    Json::parse(r.out.calls[0].arguments_json)["city"] == Json("123"),
                "string \"123\" stays a string");
        const auto escaped = decode_all_splits(
            env,
            " to=get_weather<|message|>" +
                call_body("get_weather", param("city", "line1\nsay \"hi\" \\ <b> &amp; ü 你好")),
            weather);
        require(Json::parse(escaped.out.calls.at(0).arguments_json)["city"] ==
                    Json("line1\nsay \"hi\" \\ <b> &amp; ü 你好"),
                "raw string content is JSON-escaped, not entity-decoded");
    }

    // typed parameters: boolean, array, object, nullable string, integer, undeclared
    {
        const auto typed = contract({typed_tool()});
        const std::string body =
            param("flag", "true") + param("items", "[1, 2, \"x\"]") + param("cfg", "{\"a\": [1]}") +
            param("note", "null") + param("count", "7") + param("label", "null") +
            param("extra", "42") + param("a&amp;&quot;b", "text");
        const auto r =
            decode_all_splits(env, " to=typed<|message|>" + call_body("typed", body), typed);
        require(r.out.calls.size() == 1, "typed call");
        const auto args = Json::parse(r.out.calls[0].arguments_json);
        require(args["flag"] == Json(true) && args["items"] == Json::parse("[1,2,\"x\"]") &&
                    args["cfg"] == Json::parse("{\"a\":[1]}") && args["note"].is_null() &&
                    args["count"] == Json(7) && args["label"] == Json("null") &&
                    args["extra"] == Json(42) && args["a&\"b"] == Json("text"),
                "typed values: " + r.out.calls[0].arguments_json);
        require(r.diagnostics.schema_mismatch_arguments == 2,
                "undeclared parameters are counted as schema mismatches");
        const auto prefix = decode_all_splits(
            env, " to=typed<|message|>" + call_body("typed", param("note", "nullx")), typed);
        require(Json::parse(prefix.out.calls.at(0).arguments_json)["note"] == Json("nullx"),
                "a value that merely starts with null stays a string");
    }

    // truncation inside a tool body leaves an incomplete call; inside reasoning, no call
    {
        const std::string cut =
            " to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
            "<atem:parameter name=\"city\">Tai";
        const auto r = decode_all_splits(env, cut, weather, FinishReason::OutputLimit);
        require(r.out.calls.size() == 1 && r.out.calls[0].status == ToolCallStatus::Incomplete &&
                    !r.error && r.out.calls[0].arguments_json.find("Tai") != std::string::npos,
                "truncated call is incomplete: " + r.out.calls[0].arguments_json);
        const auto reason = decode_all_splits(
            env, " to=self<|message|>thinking about <atem:function_calls>\n<atem:invoke name=\"get_weather\">",
            weather, FinishReason::OutputLimit);
        require(reason.out.calls.empty() && !reason.error &&
                    reason.out.reasoning.find("thinking about") == 0,
                "truncated reasoning yields no call");
        const auto closed = decode_all_splits(env, cut, weather, FinishReason::StopToken);
        require(closed.error.has_value(), "a tool message cut short by a stop token is an error");
    }

    // Truncation at every point of a tool turn ends cleanly: complete calls stay complete, a call
    // whose name is known is incomplete, and an unfinished opening tag yields no call, no content
    // and no error, with or without the grammar and whatever the tool choice.
    {
        const std::string open  = "<atem:function_calls>\n<atem:invoke name=\"";
        const std::string first = " to=get_weather<|message|>" + call_body("get_weather", param("city", "A"));
        const std::string think = " to=self<|message|>Need the weather.<|eom|><|start|>assistant";
        const std::string two_open =
            "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n" + param("city", "A") +
            "</atem:invoke>\n";
        struct Point {
            std::string label;
            std::string wire;
            std::size_t complete_calls;
            bool partial_call; // a call with a known name was cut inside its body
            std::string reasoning;
        };
        const std::vector<Point> points = {
            {"inside the recipient header", " to=get_wea", 0, false, ""},
            {"right after <|message|>", " to=get_weather<|message|>", 0, false, ""},
            {"inside <atem:function_calls>", " to=get_weather<|message|><atem:function_ca", 0, false, ""},
            {"after <atem:function_calls>", " to=get_weather<|message|><atem:function_calls>\n", 0, false, ""},
            {"inside the invoke tag", " to=get_weather<|message|><atem:function_calls>\n<atem:inv", 0, false, ""},
            {"inside the tool name", " to=get_weather<|message|>" + open + "get_wea", 0, false, ""},
            {"inside an undeclared name", " to=get_weather<|message|>" + open + "nothing_s", 0, false, ""},
            {"inside a multi-byte name", " to=get_weather<|message|>" + open + "get_\xe5\xa4", 0, false, ""},
            {"before the invoke tag closes", " to=get_weather<|message|>" + open + "get_weather\"", 0, false, ""},
            {"inside the parameter tag", " to=get_weather<|message|>" + open + "get_weather\">\n<atem:param", 0, true, ""},
            {"inside the arguments", " to=get_weather<|message|>" + open + "get_weather\">\n" +
                                         "<atem:parameter name=\"city\">Tai", 0, true, ""},
            {"inside the closing tags", " to=get_weather<|message|>" + open + "get_weather\">\n" +
                                            param("city", "A") + "</atem:inv", 0, true, ""},
            {"after the invoke closes", " to=get_weather<|message|>" + two_open, 1, false, ""},
            {"between two invokes", " to=get_weather<|message|>" + two_open + "<atem:invoke name=\"ad", 1, false, ""},
            {"inside the closing calls tag", " to=get_weather<|message|>" + two_open + "</atem:function_c", 1, false, ""},
            {"between two tool messages", first + "<|eom|><|start|>assistant to=ad", 1, false, ""},
            {"opening the second tool message", first + "<|eom|><|start|>assistant to=add<|message|><atem:func", 1, false, ""},
            {"inside the second tool name", first + "<|eom|><|start|>assistant to=add<|message|>" + open + "ad", 1, false, ""},
            {"inside reasoning before a call", " to=self<|message|>Need the weather", 0, false, "Need the weather"},
            {"after reasoning, opening the call", think + " to=get_weather<|message|>" + open + "get_w", 0, false,
             "Need the weather."},
        };
        const auto serial = contract({weather_tool(), add_tool(false)}, {.parallel = false});
        const std::vector<std::pair<std::string, std::shared_ptr<const models::qwen::frontend::ToolCallOutputContract>>>
            contracts = {
                {"auto (grammar)", both},
                {"auto without grammar", contract({weather_tool(), add_tool(false)},
                                                  {.constraints = ToolConstraintMode::Automatic})},
                {"required", contract({weather_tool(), add_tool(false)}, {.mode = ToolChoiceMode::Required})},
                {"named", contract({weather_tool(), add_tool(false)},
                                   {.mode = ToolChoiceMode::Required,
                                    .allowed_names = std::vector<std::string>{"get_weather", "add"}})},
                {"strict tools", contract({weather_tool(), add_tool(true)},
                                          {.constraints = ToolConstraintMode::Automatic})},
            };
        for (const auto& [name, tools] : contracts) {
            for (const auto reason : {FinishReason::OutputLimit, FinishReason::ContextCapacity}) {
                for (const auto& point : points) {
                    const std::string what = name + ", cut " + point.label;
                    const auto r = decode_all_splits(env, point.wire, tools, reason);
                    require(!r.error, "no error: " + what);
                    require(r.out.content.empty() && r.out.reasoning == point.reasoning,
                            "no markup published as text: " + what + " c=" + r.out.content);
                    const std::size_t expected = point.complete_calls + (point.partial_call ? 1 : 0);
                    require(r.out.calls.size() == expected && r.taken == r.out.calls,
                            "call count: " + what);
                    for (std::size_t i = 0; i < r.out.calls.size(); ++i) {
                        const bool complete = i < point.complete_calls;
                        require(r.out.calls[i].status ==
                                    (complete ? ToolCallStatus::Complete : ToolCallStatus::Incomplete),
                                "call status: " + what);
                        if (complete)
                            require(Json::parse(r.out.calls[i].arguments_json) == Json::parse(R"({"city":"A"})"),
                                    "complete call arguments: " + what);
                    }
                }
            }
        }
        // parallel=false: the first call is complete; a second one cut while opening is dropped.
        const auto s = decode_all_splits(env, first + "<|eom|><|start|>assistant to=add<|message|>" + open + "a",
                                         serial, FinishReason::OutputLimit);
        require(!s.error && s.out.calls.size() == 1 &&
                    s.out.calls[0].status == ToolCallStatus::Complete,
                "parallel=false: a second call cut while opening is not an error");
    }

    // The same prefixes are still errors when the model itself ends the turn or the message: only
    // the output limit makes an unfinished tag a truncation.
    {
        const std::string tag = " to=get_weather<|message|><atem:function_calls>\n<atem:inv";
        for (const auto& [suffix, reason] :
             {std::pair<std::string, FinishReason>{"", FinishReason::StopToken},
              {"<|eom|><|start|>assistant to=user<|message|>x", FinishReason::OutputLimit},
              {"<|start|>assistant to=user<|message|>x", FinishReason::OutputLimit}}) {
            const auto r = decode_all_splits(env, tag + suffix, both, reason);
            require(r.error && r.error->kind == models::frontend::ToolOutputErrorKind::ContractViolation &&
                        r.out.calls.empty(),
                    "constrained: an unfinished tag ended by the model is a contract violation: " + suffix);
            const auto loose_r = decode_all_splits(env, tag + suffix, loose, reason);
            require(!loose_r.error && loose_r.out.content.starts_with("<atem:function_calls>") &&
                        loose_r.diagnostics.fallback_reason == ToolCallParseFallbackReason::MalformedStructure,
                    "unconstrained: an unfinished tag ended by the model stays content: " + suffix);
        }
        // Genuinely malformed markup fails as soon as it is seen, even if the output limit follows.
        for (const std::string& bad : std::vector<std::string>{
                 " to=get_weather<|message|><atem:function_calls>\n<bogus",
                 " to=get_weather<|message|>just words",
                 " to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"nothing\">\n",
                 " to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\nx"}) {
            for (const auto reason : {FinishReason::OutputLimit, FinishReason::StopToken}) {
                const auto r = decode_all_splits(env, bad, both, reason);
                require(r.error && r.error->kind == models::frontend::ToolOutputErrorKind::ContractViolation,
                        "malformed tool markup is still a contract violation: " + bad);
            }
        }
        // A complete but empty calls block cut afterwards is not silently dropped either.
        const auto empty = decode_all_splits(
            env, " to=get_weather<|message|><atem:function_calls>\n</atem:function_calls>", both,
            FinishReason::OutputLimit);
        require(empty.error.has_value(), "an empty calls block is still a contract violation");
    }

    // recovery: a header written without <|eom|><|start|>assistant
    {
        const auto r = decode_all_splits(env, " to=self<|message|>plan to=user<|message|>answer", nullptr);
        require(r.out.reasoning == "plan" && r.out.content == "answer" &&
                    r.framing.recovered_headers == 1,
                "recovered header: r=" + r.out.reasoning + " c=" + r.out.content);
        const auto lone = decode_all_splits(env, " to=user<|message|>hi<|message|>there", nullptr);
        require(lone.out.content == "hithere" && lone.framing.stray_message_tokens == 1,
                "stray <|message|> is ignored");
        const auto text_to = decode_all_splits(env, " to=user<|message|>write to=x or go to home", nullptr);
        require(text_to.out.content == "write to=x or go to home", "to= in prose is not a header");
    }

    // names: bare-name collapse, undeclared tools, unknown recipients
    {
        const auto r = decode_all_splits(
            env,
            " to=get_weather.get_weather<|message|>" +
                call_body("get_weather.get_weather", param("city", "X")),
            weather);
        require(r.out.calls.size() == 1 && r.out.calls[0].name == "get_weather", "bare-name collapse");

        const auto unknown = decode_all_splits(
            env, " to=nothing<|message|>" + call_body("nothing", param("a", "1")), loose);
        require(unknown.out.calls.empty() && !unknown.error &&
                    unknown.out.content.find("<atem:invoke") != std::string::npos &&
                    unknown.diagnostics.fallback_reason == ToolCallParseFallbackReason::UndeclaredTool,
                "unregistered tool is published as content");
        const auto no_tools = decode_all_splits(
            env, " to=get_weather<|message|>" + call_body("get_weather", param("city", "X")), nullptr);
        require(no_tools.out.calls.empty() && no_tools.out.content.find("<atem:invoke") != std::string::npos,
                "tool call without declared tools is content");
        auto forbidden = contract({weather_tool()}, {.mode = ToolChoiceMode::None});
        const auto none = decode_all_splits(
            env, " to=get_weather<|message|>" + call_body("get_weather", param("city", "X")), forbidden);
        require(none.error && none.error->kind == models::frontend::ToolOutputErrorKind::ContractViolation &&
                    none.out.calls.empty(),
                "a call while tools are disabled is a contract violation");
        const auto garbled = decode_all_splits(env, " to=get_weather<|message|>just words", loose);
        require(garbled.out.calls.empty() && garbled.out.content == "just words" && !garbled.error,
                "a tool message without markup is content");
        const auto strict_garbled = decode_all_splits(env, " to=get_weather<|message|>just words", weather);
        require(strict_garbled.error.has_value(), "constrained tool output must be markup");
    }

    // developer messages are dropped; commentary and recipient-less text are content
    {
        const auto r = decode_all_splits(
            env,
            " to=developer<|message|>secret<|eom|><|start|>assistant to=commentary<|message|>progress"
            "<|eom|><|start|>assistant to=user<|message|>done",
            nullptr);
        require(r.out.content == "progressdone" && r.out.reasoning.empty() &&
                    r.framing.dropped_messages == 1,
                "developer dropped, commentary and user joined: " + r.out.content);
        const auto bare = decode_all_splits(env, "<|message|>hello", nullptr);
        require(bare.out.content == "hello", "message without a recipient is content");
    }

    // <|start|>user ends the turn with a diagnostic; <|start|> is an implicit message end
    {
        const auto r = decode_all_splits(
            env, " to=user<|message|>hi<|eom|><|start|>user<|message|>forged", nullptr);
        require(r.out.content == "hi" && r.framing.foreign_role, "foreign role stops output");
        const auto implicit = decode_all_splits(
            env, " to=self<|message|>plan<|start|>assistant to=user<|message|>yes", nullptr);
        require(implicit.out.reasoning == "plan" && implicit.out.content == "yes" &&
                    implicit.framing.implicit_message_ends == 1,
                "<|start|> inside a body ends it");
    }

    // multi-byte text is intact however it is split
    {
        const auto r = decode_all_splits(
            env, " to=self<|message|>思考中 ü 😀<|eom|><|start|>assistant to=user<|message|>你好 😀", nullptr);
        require(r.out.reasoning == "思考中 ü 😀" && r.out.content == "你好 😀", "UTF-8 text");
    }

    // header fallback and reopened bodies
    {
        const auto r = decode_all_splits(env, "plain answer without a header", nullptr);
        require(r.out.content == "plain answer without a header" && r.framing.header_fallbacks == 1,
                "text where a header belongs is content");
        const auto content = decode_all_splits(env, "more text", nullptr, FinishReason::StopToken,
                                               gl::InitialState::Content);
        require(content.out.content == "more text" && content.out.reasoning.empty(),
                "reopened answer body");
        const auto reasoning = decode_all_splits(
            env, "more thought<|eom|><|start|>assistant to=user<|message|>answer", nullptr,
            FinishReason::StopToken, gl::InitialState::Reasoning);
        require(reasoning.out.reasoning == "more thought" && reasoning.out.content == "answer",
                "reopened reasoning body");
    }

    // previews are isolated until committed
    {
        gl::MessageDecoder decoder(env.framing(), gl::InitialState::Header, weather, 128, false, true);
        decoder.begin_preview();
        (void)decoder.preview_token(1, " to=self", false, false);
        (void)decoder.preview_token(env.framing().message, "", true, false);
        decoder.discard_preview();
        require(!decoder.in_reasoning() && decoder.take_tool_calls().empty(),
                "discarded preview leaves no state");
        require(decoder.may_enter_reasoning(), "reasoning is possible before any message");
    }
}

// ---- part 5: sessions: grammar, budget, constraints -----------------------------------------

std::vector<std::uint32_t> mask_of(models::frontend::OutputSession& session) {
    std::vector<std::uint32_t> mask((kEmbeddingRows + 31U) / 32U, 0U);
    (void)session.grammar_masks({}, mask);
    return mask;
}

bool allowed(const std::vector<std::uint32_t>& mask, TokenId id) {
    return (mask[static_cast<std::size_t>(id) / 32U] >> (static_cast<std::size_t>(id) % 32U) & 1U) != 0U;
}

struct Accepted {
    bool prefix_ok = true;
    bool complete  = false;
};

struct SessionSpec {
    std::vector<std::string> tools;
    ToolChoice choice;
    std::optional<OutputConstraint> constraint;
    std::optional<std::uint32_t> budget;
    std::vector<ChatMessage> messages;
    PromptOptions options;
    StopPolicy stop;
};

gl::PreparedPrompt prepare(Env& env, const SessionSpec& spec) {
    PromptInput input;
    input.options = spec.options.chat_template_kwargs_json.empty() ? options_with() : spec.options;
    input.options.tool_jsons = spec.tools;
    input.messages           = spec.messages.empty()
                                   ? std::vector<ChatMessage>{chat_msg(ChatRole::User, "go")}
                                   : spec.messages;
    return env.frontend->prepare(std::move(input));
}

models::frontend::OutputSession make_session(Env& env, const gl::PreparedPrompt& prompt,
                                             const SessionSpec& spec) {
    return env.frontend->make_output_session(prompt, spec.stop, {}, {.budget = spec.budget},
                                             spec.constraint, spec.choice);
}

runtime::OutputDecision commit_tokens(models::frontend::OutputSession& session,
                                      std::span<const TokenId> tokens, Collected& out,
                                      FinishReason limit = FinishReason::OutputLimit) {
    const auto decision = session.preview_model(tokens, 100000, limit);
    out.append(session.commit_preview());
    return decision;
}

// Feeds `text` token by token, requiring the grammar mask to allow each token. `complete` is
// whether the end-of-turn token is then allowed.
Accepted grammar_accepts(Env& env, const gl::PreparedPrompt& prompt, const SessionSpec& spec,
                         const std::string& text) {
    auto session = make_session(env, prompt, spec);
    require(session.constrained(), "session is grammar constrained");
    Collected sink;
    Accepted result;
    for (const TokenId token : env.tokenizer().encode(text)) {
        if (!allowed(mask_of(session), token)) {
            result.prefix_ok = false;
            return result;
        }
        const TokenId one[] = {token};
        (void)commit_tokens(session, one, sink);
    }
    result.complete = allowed(mask_of(session), env.framing().eot);
    return result;
}

std::string weather_call(const std::string& city = "Taipei") {
    return " to=get_weather<|message|>" + call_body("get_weather", param("city", city));
}

void test_grammar(Env& env) {
    const auto accepts = [&](const SessionSpec& spec, const std::string& text) {
        return grammar_accepts(env, prepare(env, spec), spec, text);
    };
    const std::string answer = " to=user<|message|>hello";

    // Auto choice with Basic constraints: answer, call, or a call preceded by messages.
    {
        SessionSpec spec{.tools = {weather_tool(), add_tool(false)}};
        auto r = accepts(spec, answer);
        require(r.prefix_ok && r.complete, "auto: answer");
        r = accepts(spec, weather_call());
        require(r.prefix_ok && r.complete, "auto: call");
        r = accepts(spec, " to=self<|message|>think<|eom|><|start|>assistant to=commentary<|message|>hi"
                          "<|eom|><|start|>assistant" + weather_call());
        require(r.prefix_ok && r.complete, "auto: reasoning, commentary, call");
        r = accepts(spec, weather_call() + "<|eom|><|start|>assistant to=add<|message|>" +
                              call_body("add", param("a", "1") + param("b", "2")));
        require(r.prefix_ok && r.complete, "auto: parallel calls");
        r = accepts(spec, " to=get_weather<|message|>" + call_body("get_weather", param("city", "x")) );
        require(r.complete, "call is complete after the closing tag");
        r = accepts(spec, " to=nothing<|message|>");
        require(!r.prefix_ok, "auto: undeclared recipient rejected");
        r = accepts(spec, " to=user<|message|>x<|start|>");
        require(!r.prefix_ok, "framing tokens never appear inside an answer");
        r = accepts(spec, weather_call() + "<|eom|><|start|>assistant to=user<|message|>late");
        require(!r.prefix_ok, "an answer cannot follow a call");
        r = accepts(spec, " to=get_weather<|message|>plain text");
        require(!r.prefix_ok, "a tool message must be markup");
    }

    // The end-of-turn token is only available when the turn can end.
    {
        SessionSpec spec{.tools = {weather_tool()}};
        const auto prompt = prepare(env, spec);
        auto session      = make_session(env, prompt, spec);
        auto mask         = mask_of(session);
        require(!allowed(mask, env.framing().eot) && !allowed(mask, env.framing().end_of_text),
                "no empty turn");
        require(!allowed(mask, env.framing().eom) && !allowed(mask, env.framing().message),
                "no message end before a header");
        Collected sink;
        const auto self = env.tokenizer().encode(" to=self<|message|>thinking");
        (void)commit_tokens(session, self, sink);
        mask = mask_of(session);
        require(allowed(mask, env.framing().eom) && !allowed(mask, env.framing().eot),
                "a reasoning message ends with <|eom|>, never <|eot|>");
        const auto answer_tokens = env.tokenizer().encode("<|eom|><|start|>assistant to=user<|message|>ok");
        (void)commit_tokens(session, answer_tokens, sink);
        mask = mask_of(session);
        require(allowed(mask, env.framing().eot) && !allowed(mask, env.framing().eom) &&
                    !allowed(mask, env.framing().start),
                "the answer ends the turn");
        const auto stop = env.tokenizer().encode("<|eot|>");
        const auto d    = commit_tokens(session, stop, sink);
        require(d.finish_reason == FinishReason::StopToken, "eot stops");
        require(sink.reasoning == "thinking" && sink.content == "ok", "grammar session output");
    }

    // Required, none, named and non-parallel choices.
    {
        SessionSpec required{.tools = {weather_tool(), add_tool(false)},
                             .choice = {.mode = ToolChoiceMode::Required}};
        require(!accepts(required, answer).prefix_ok, "required: no answer");
        require(accepts(required, weather_call()).complete, "required: call");
        require(accepts(required, " to=self<|message|>t<|eom|><|start|>assistant" + weather_call()).complete,
                "required: reasoning before the call");

        SessionSpec none{.tools = {weather_tool()}, .choice = {.mode = ToolChoiceMode::None}};
        require(accepts(none, answer).complete, "none: answer");
        require(!accepts(none, weather_call()).prefix_ok, "none: no call");
        require(!accepts(none, " to=commentary<|message|>x").prefix_ok,
                "none: commentary is for tool turns");

        SessionSpec named{.tools = {weather_tool(), add_tool(false)},
                          .choice = {.mode = ToolChoiceMode::Required,
                                     .allowed_names = std::vector<std::string>{"add"}}};
        require(accepts(named, " to=add<|message|>" + call_body("add", param("a", "1") + param("b", "2")))
                    .complete,
                "named: the selected tool");
        require(!accepts(named, weather_call()).prefix_ok, "named: not the other tool");

        SessionSpec single{.tools = {weather_tool(), add_tool(false)}, .choice = {.parallel = false}};
        const auto one = weather_call();
        require(accepts(single, one).complete, "single: first call");
        require(!accepts(single, one + "<|eom|>").prefix_ok, "parallel=false: no second call");
    }

    // JSON schema output, alone and with tools.
    {
        OutputConstraint schema{.kind   = OutputConstraintKind::JsonSchema,
                                .source = R"({"type":"object","properties":{"a":{"type":"integer"}},"required":["a"],"additionalProperties":false})"};
        SessionSpec plain{.constraint = schema};
        require(accepts(plain, R"( to=user<|message|>{"a":1})").complete, "schema: valid answer");
        require(!accepts(plain, " to=user<|message|>hello").prefix_ok, "schema: invalid answer");
        require(accepts(plain, R"( to=self<|message|>t<|eom|><|start|>assistant to=user<|message|>{"a":2})")
                    .complete,
                "schema: reasoning first");

        SessionSpec with_tools{.tools = {weather_tool()}, .constraint = schema};
        require(accepts(with_tools, R"( to=user<|message|>{"a":1})").complete, "schema+tools: answer");
        require(accepts(with_tools, weather_call()).complete, "schema+tools: call");
        require(!accepts(with_tools, " to=user<|message|>hello").prefix_ok,
                "schema+tools: invalid answer");

        SessionSpec json_object{.constraint = OutputConstraint::json_object()};
        require(accepts(json_object, R"( to=user<|message|>{"x":[1,2]})").complete,
                "json_object answer");
    }

    // Strict tools use the exact template markup, and strings may contain "<".
    {
        SessionSpec spec{.tools = {echo_tool(true), add_tool(true)},
                         .choice = {.constraints = ToolConstraintMode::Automatic}};
        const auto text = [](const std::string& value) {
            return " to=echo<|message|>" + call_body("echo", param("text", value));
        };
        auto r = accepts(spec, text("a<b & \"c\" d"));
        require(r.prefix_ok && r.complete, "strict: string with <");
        r = accepts(spec, " to=add<|message|>" + call_body("add", param("a", "2") + param("b", "3")));
        require(r.prefix_ok && r.complete, "strict: integers");
        r = accepts(spec, " to=add<|message|>" + call_body("add", param("a", "x")));
        require(!r.prefix_ok, "strict: wrong type rejected");
        r = accepts(spec, " to=add<|message|>" + call_body("add", param("b", "2")));
        require(!r.prefix_ok, "strict: parameters keep the declared order");
        r = accepts(spec, " to=echo<|message|><atem:function_calls>\n<atem:invoke name=\"echo\">\n"
                          "<atem:parameter name=\"text\">a</atem:parameter>b");
        require(!r.prefix_ok, "strict: closing tag ends the value");
        require(accepts(spec, " to=user<|message|>hi").complete, "strict tools: answer allowed");
    }

    // Open-ended (Basic) parameters.
    {
        SessionSpec spec{.tools = {typed_tool()}};
        const auto call = [](const std::string& params) {
            return " to=typed<|message|>" + call_body("typed", params);
        };
        require(accepts(spec, call(param("flag", "true") + param("whatever", "free <text>"))).complete,
                "basic: declared JSON and free parameters");
        require(!accepts(spec, call(param("flag", "tru e"))).prefix_ok,
                "basic: JSON-typed parameter must be JSON");
        require(accepts(spec, call("")).complete, "basic: no parameters");
        require(!accepts(spec, " to=typed<|message|><atem:function_calls>\n<atem:invoke name=\"other\">")
                     .prefix_ok,
                "basic: invoke name is the recipient");
    }

    // Reasoning is always possible; the default is not to suppress it.
    {
        SessionSpec spec{};
        const auto prompt = prepare(env, spec);
        SessionSpec constrained{.constraint = OutputConstraint::json_object()};
        auto session = make_session(env, prepare(env, constrained), constrained);
        const auto tokens = env.tokenizer().encode(" to=self");
        require(allowed(mask_of(session), tokens.front()), "constrained turn may start reasoning");
        (void)prompt;
    }

    // Constraints need default EOS and no custom stops.
    {
        SessionSpec spec{.tools = {weather_tool()}, .choice = {.mode = ToolChoiceMode::Required}};
        spec.stop.strings.push_back({.text = "STOP"});
        const auto prompt = prepare(env, spec);
        bool rejected     = false;
        try {
            (void)make_session(env, prompt, spec);
        } catch (const RequestError& error) {
            rejected = error.kind() == RequestErrorKind::UnsupportedOutputCombination;
        }
        require(rejected, "stop strings with a constraint are rejected");
        SessionSpec raw_text{.tools = {weather_tool()}, .constraint = OutputConstraint::regex("a+")};
        bool combo = false;
        try {
            (void)make_session(env, prepare(env, raw_text), raw_text);
        } catch (const RequestError& error) {
            combo = error.kind() == RequestErrorKind::UnsupportedOutputCombination;
        }
        require(combo, "tools combine only with JSON output constraints");
    }
}

void test_sessions(Env& env) {
    const auto& f = env.framing();

    // Whole-stream decoding through the real session at several chunk sizes.
    {
        SessionSpec spec{.tools = {weather_tool()}};
        const auto prompt = prepare(env, spec);
        const std::string wire =
            " to=self<|message|>Need the weather tool.<|eom|><|start|>assistant to=commentary<|message|>"
            "Let me check.<|eom|><|start|>assistant to=get_weather<|message|>" +
            call_body("get_weather", param("city", "Taipei") + param("days", "3")) + "<|eot|>";
        const auto tokens = env.tokenizer().encode(wire);
        std::optional<Collected> first;
        for (const std::size_t chunk : {std::size_t(1), std::size_t(3), tokens.size()}) {
            auto session = make_session(env, prompt, spec);
            Collected out;
            FinishReason finish = FinishReason::None;
            for (std::size_t at = 0; at < tokens.size() && finish == FinishReason::None; at += chunk) {
                const auto n = std::min(chunk, tokens.size() - at);
                const auto d = commit_tokens(session, std::span(tokens).subspan(at, n), out);
                finish       = d.finish_reason;
            }
            require(finish == FinishReason::StopToken, "session stops at <|eot|>");
            require(out.reasoning == "Need the weather tool." && out.content == "Let me check." &&
                        out.calls.size() == 1 && out.calls[0].status == ToolCallStatus::Complete &&
                        Json::parse(out.calls[0].arguments_json) ==
                            Json::parse(R"({"city":"Taipei","days":3})"),
                    "session output at chunk " + std::to_string(chunk));
            require(!session.output_error() && session.take_tool_calls().size() == 1,
                    "session tool calls");
            if (first)
                require(out.calls == first->calls && out.content == first->content &&
                            out.reasoning == first->reasoning,
                        "chunking does not change the output");
            else
                first = out;
        }
    }

    // <|eom|> never stops generation; end_of_text does.
    {
        SessionSpec spec{};
        const auto prompt = prepare(env, spec);
        auto session      = make_session(env, prompt, spec);
        Collected out;
        const auto tokens = env.tokenizer().encode(" to=self<|message|>a<|eom|><|start|>assistant to=user<|message|>b");
        auto d            = commit_tokens(session, tokens, out);
        require(!d.finished() && out.content == "b", "<|eom|> does not stop");
        const TokenId eot[] = {f.end_of_text};
        d                   = commit_tokens(session, eot, out);
        require(d.finish_reason == FinishReason::StopToken, "<|end_of_text|> stops");
    }

    // Truncation through the session.
    {
        SessionSpec spec{.tools = {weather_tool()}};
        const auto prompt = prepare(env, spec);
        auto session      = make_session(env, prompt, spec);
        Collected out;
        const auto tokens = env.tokenizer().encode(
            " to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
            "<atem:parameter name=\"city\">Tai");
        const auto d = session.preview_model(tokens, static_cast<std::uint32_t>(tokens.size()),
                                             FinishReason::OutputLimit);
        out.append(session.commit_preview());
        require(d.finish_reason == FinishReason::OutputLimit, "output limit");
        require(out.calls.size() == 1 && out.calls[0].status == ToolCallStatus::Incomplete,
                "truncated call through the session is incomplete");
    }

    // Truncation inside an opening tool tag through the session, with the grammar on and off:
    // every prefix is accepted by the grammar and ends as a clean output-limit finish.
    {
        const std::string open = " to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"";
        const std::string thought =
            " to=self<|message|>Need the weather.<|eom|><|start|>assistant to=commentary<|message|>Checking."
            "<|eom|><|start|>assistant";
        const std::string done = " to=get_weather<|message|>" + call_body("get_weather", param("city", "A"));
        for (const auto constraints : {ToolConstraintMode::Basic, ToolConstraintMode::Automatic}) {
            for (const auto mode : {ToolChoiceMode::Auto, ToolChoiceMode::Required}) {
                SessionSpec spec{.tools  = {weather_tool(), add_tool(false)},
                                 .choice = {.mode = mode, .constraints = constraints}};
                const auto prompt = prepare(env, spec);
                for (const auto& [wire, calls, reasoning, content] :
                     std::vector<std::tuple<std::string, std::size_t, std::string, std::string>>{
                         {" to=get_weather<|message|><atem:function_calls>\n<atem:inv", 0, "", ""},
                         {open + "get_wea", 0, "", ""},
                         {thought + open + "get_w", 0, "Need the weather.", "Checking."},
                         {done + "<|eom|><|start|>assistant to=add<|message|><atem:function_c", 1, "", ""},
                         {done + "<|eom|><|start|>assistant to=add<|message|><atem:function_calls>\n<atem:invoke name=\"a",
                          1, "", ""}}) {
                    // Commentary is only checked where the grammar is known to allow it.
                    if (mode == ToolChoiceMode::Required && !content.empty()) continue;
                    const auto tokens = env.tokenizer().encode(wire);
                    // The grammar must admit the prefix (it is what a constrained model can emit).
                    if (constraints == ToolConstraintMode::Basic || mode == ToolChoiceMode::Required)
                        require(grammar_accepts(env, prompt, spec, wire).prefix_ok,
                                "grammar admits the truncated prefix: " + wire);
                    for (const std::size_t chunk : {std::size_t(1), tokens.size()}) {
                        auto session = make_session(env, prompt, spec);
                        Collected out;
                        runtime::OutputDecision d{};
                        for (std::size_t at = 0; at < tokens.size(); at += chunk) {
                            const auto n    = std::min(chunk, tokens.size() - at);
                            const auto left = static_cast<std::uint32_t>(tokens.size() - at);
                            d = session.preview_model(std::span(tokens).subspan(at, n), left,
                                                      FinishReason::OutputLimit);
                            out.append(session.commit_preview());
                        }
                        require(d.finish_reason == FinishReason::OutputLimit && !session.output_error(),
                                "an opening tag cut by the output limit is not an error: " + wire);
                        require(out.calls.size() == calls && out.reasoning == reasoning &&
                                    out.content == content,
                                "an opening tag cut by the output limit publishes nothing: " + wire +
                                    " c=" + out.content);
                        for (const auto& call : out.calls)
                            require(call.status == ToolCallStatus::Complete, "earlier call stays complete");
                    }
                }
            }
        }
    }

    // Thinking budget: a control suffix is inserted once, closes the reasoning and is counted.
    {
        SessionSpec spec{.budget = 2};
        const auto prompt = prepare(env, spec);
        auto session      = make_session(env, prompt, spec);
        Collected out;
        const auto think = env.tokenizer().encode(" to=self<|message|>ab cd ef");
        const auto d     = commit_tokens(session, think, out);
        require(d.continuation == runtime::ContinuationAction::ApplyTargetControl,
                "budget requests the control suffix");
        const std::vector<TokenId> control(session.pending_control_tokens().begin(),
                                           session.pending_control_tokens().end());
        require(control == std::vector<TokenId>({200007, 200022, 140680, 328, 76976, 200023}),
                "to-user control suffix");
        const auto cd = session.preview_control(control, 100000);
        require(cd.accepted_tokens == control.size() && !cd.finished(), "control accepted");
        out.append(session.commit_preview());
        const auto tail = env.tokenizer().encode("final answer<|eot|>");
        const auto td   = commit_tokens(session, tail, out);
        require(td.finish_reason == FinishReason::StopToken, "answer after the budget");
        require(out.content == "final answer" && !out.reasoning.empty() && out.calls.empty(),
                "reasoning cut over to the answer");
        const auto stats = session.thinking_stats();
        require(stats.applied && stats.model_thinking_tokens == 2 && stats.injected_tokens == 6,
                "budget stats count the inserted tokens once");
    }

    // With a callable tool the recipient stays the model's choice.
    {
        SessionSpec spec{.tools = {weather_tool()}, .budget = 2};
        const auto prompt = prepare(env, spec);
        auto session      = make_session(env, prompt, spec);
        Collected out;
        const auto think = env.tokenizer().encode(" to=self<|message|>ab cd ef");
        (void)commit_tokens(session, think, out);
        const std::vector<TokenId> control(session.pending_control_tokens().begin(),
                                           session.pending_control_tokens().end());
        require(control == std::vector<TokenId>({200007, 200022, 140680}), "to-header control suffix");
        (void)session.preview_control(control, 100000);
        out.append(session.commit_preview());
        // The grammar (tools constrain by default) still allows the call and forbids more reasoning.
        const auto mask = mask_of(session);
        const auto to   = env.tokenizer().encode(" to");
        require(allowed(mask, to.front()), "a header may follow the control suffix");
        const auto tail = env.tokenizer().encode(weather_call() + "<|eot|>");
        const auto td   = commit_tokens(session, tail, out);
        require(td.finish_reason == FinishReason::StopToken && out.calls.size() == 1,
                "call after the budget cut-over");
        require(session.thinking_stats().injected_tokens == 3, "to-header control counted");
    }

    // Required tool plus a budget: the forced continuation keeps the tool call mandatory.
    {
        SessionSpec spec{.tools = {weather_tool()},
                         .choice = {.mode = ToolChoiceMode::Required},
                         .budget = 2};
        const auto prompt = prepare(env, spec);
        auto session      = make_session(env, prompt, spec);
        Collected out;
        const auto think = env.tokenizer().encode(" to=self<|message|>ab cd ef");
        const auto d     = commit_tokens(session, think, out);
        require(d.continuation == runtime::ContinuationAction::ApplyTargetControl,
                "required: budget requests control");
        const std::vector<TokenId> control(session.pending_control_tokens().begin(),
                                           session.pending_control_tokens().end());
        (void)session.preview_control(control, 100000);
        out.append(session.commit_preview());
        // " to" then "=user" must now be impossible.
        const auto header = env.tokenizer().encode(" to=user");
        auto step         = std::span(header).first(1);
        (void)commit_tokens(session, step, out);
        require(!allowed(mask_of(session), header.back()) || header.size() == 1,
                "required: an answer is not possible after the cut-over");
    }

    // Raw output disables decoding but keeps stops.
    {
        SessionSpec spec{};
        const auto prompt = prepare(env, spec);
        auto session = env.frontend->make_output_session(prompt, {}, {.raw = true}, {}, {}, {});
        Collected out;
        const auto tokens = env.tokenizer().encode(" to=user<|message|>hi<|eot|>");
        const auto d      = commit_tokens(session, tokens, out);
        require(d.finish_reason == FinishReason::StopToken, "raw output still stops");
    }
}

// ---- part 6: prompts, prefix reuse, continuation, media -------------------------------------

void test_prompts(Env& env) {
    const auto& tokenizer = env.tokenizer();

    // Prefix reuse across two turns: the model's own output re-encodes to the same tokens.
    {
        SessionSpec first{};
        const auto turn1       = prepare(env, first);
        const auto& tokens1    = gl::PreparedPromptAccess::view(turn1).token_ids;
        const std::string wire = " to=self<|message|>plan<|eom|><|start|>assistant to=user<|message|>answer<|eot|>";
        const auto generated   = tokenizer.encode(wire);

        SessionSpec second{};
        auto assistant              = chat_msg(ChatRole::Assistant, "answer");
        assistant.reasoning_content = "plan";
        second.messages             = {chat_msg(ChatRole::User, "go"), assistant,
                                       chat_msg(ChatRole::User, "next")};
        const auto turn2    = prepare(env, second);
        const auto& tokens2 = gl::PreparedPromptAccess::view(turn2).token_ids;
        std::vector<TokenId> expected = tokens1;
        expected.insert(expected.end(), generated.begin(), generated.end());
        require(tokens2.size() > expected.size() &&
                    std::equal(expected.begin(), expected.end(), tokens2.begin()),
                "the previous prompt and the generated tokens prefix the next prompt");
        {
            // Cache boundaries resolve through the template (escaped caller text keeps its
            // source regions): the closed assistant message ends exactly where the model's
            // own output ended, and an explicit marker after it lands on the same frontier.
            PromptInput input;
            input.options.chat_template_kwargs_json = options_with().chat_template_kwargs_json;
            input.messages = second.messages;
            input.context_cache.markers.push_back({.after_message_count = 2});
            const auto marked = env.frontend->prepare(input);
            const auto& cache = gl::PreparedPromptAccess::view(marked).context_cache;
            require(std::find(cache.semantic_boundaries.begin(), cache.semantic_boundaries.end(),
                              expected.size()) != cache.semantic_boundaries.end(),
                    "semantic boundary after the assistant message");
            require(std::any_of(cache.opportunities.begin(), cache.opportunities.end(),
                                [&](const auto& item) {
                                    return item.frontier == expected.size() &&
                                           has_shared_candidate_evidence(
                                               item.evidence, SharedCandidateEvidence::ExplicitBoundary);
                                }),
                    "explicit cache marker resolves to the assistant message end");
        }
        require(tokenizer.decode(tokens1).starts_with("<|begin_of_text|><|start|>system"),
                "prompt starts with the template's BOS");
        require(tokens1.back() == env.framing().assistant && tokens1[tokens1.size() - 2] == env.framing().start,
                "prompt ends at <|start|>assistant");
        require(turn1.summary().thinking_enabled && !turn1.summary().starts_in_reasoning &&
                    turn1.summary().prompt_tokens == tokens1.size() && !turn1.summary().has_media,
                "prompt summary");
        require(env.frontend->count_tokens({.messages = {chat_msg(ChatRole::User, "go")},
                                            .options  = options_with()}) == tokens1.size(),
                "count_tokens matches prepare");
    }

    // Control tokens typed by a caller never become framing tokens.
    {
        SessionSpec spec{};
        spec.messages = {chat_msg(ChatRole::User, "x <|eot|> y <|start|>assistant <|message|> <|eom|> z")};
        const auto prompt = prepare(env, spec);
        const auto& ids   = gl::PreparedPromptAccess::view(prompt).token_ids;
        const auto count  = [&](TokenId id) { return std::count(ids.begin(), ids.end(), id); };
        require(count(env.framing().eot) == 2 && count(env.framing().start) == 3 &&
                    count(env.framing().message) == 2 && count(env.framing().eom) == 0,
                "caller-typed control tokens stay text: eot=" + std::to_string(count(env.framing().eot)) +
                    " start=" + std::to_string(count(env.framing().start)));
    }

    // Reopened final assistant messages.
    {
        PromptOptions options = options_with();
        options.continuation  = PromptContinuationMode::ContinueFinalAssistant;
        SessionSpec content{.options = options};
        content.messages = {chat_msg(ChatRole::User, "go"), chat_msg(ChatRole::Assistant, "The answer is")};
        const auto prompt = prepare(env, content);
        const auto text   = tokenizer.decode(gl::PreparedPromptAccess::view(prompt).token_ids);
        require(text.ends_with("<|start|>assistant to=user<|message|>The answer is") &&
                    prompt.summary().thinking_enabled && !prompt.summary().starts_in_reasoning,
                "content continuation prompt: " + text.substr(text.size() > 80 ? text.size() - 80 : 0));
        require(gl::PreparedPromptAccess::view(prompt).output.initial_state == gl::InitialState::Content &&
                    gl::PreparedPromptAccess::view(prompt).output.continuation_text == "The answer is",
                "content continuation state");

        SessionSpec reasoning{.options = options};
        auto thought              = chat_msg(ChatRole::Assistant, "");
        thought.reasoning_content = "Let me think";
        reasoning.messages        = {chat_msg(ChatRole::User, "go"), thought};
        const auto rp             = prepare(env, reasoning);
        require(tokenizer.decode(gl::PreparedPromptAccess::view(rp).token_ids)
                        .ends_with("<|start|>assistant to=self<|message|>Let me think") &&
                    rp.summary().starts_in_reasoning,
                "reasoning continuation prompt");
    }

    // Without vision (this frontend is built with vision_enabled = false) images are rejected with
    // a clear error; video is not implemented at all.
    {
        ChatMessage user;
        user.role = ChatRole::User;
        user.parts.push_back({.kind  = MessagePartKind::Media,
                              .media = {.kind = MediaKind::Image, .bytes = {1, 2, 3}}});
        PromptInput input;
        input.messages = {user};
        input.options  = options_with();
        bool rejected  = false;
        try {
            (void)env.frontend->prepare(input);
        } catch (const RequestError& error) {
            rejected = error.kind() == RequestErrorKind::InvalidMedia &&
                       std::string(error.what()).find("requires an Engine started with vision") !=
                           std::string::npos;
        }
        require(rejected, "image input without vision is rejected with InvalidMedia");
        rejected = false;
        try {
            (void)env.frontend->count_tokens(input);
        } catch (const RequestError& error) {
            rejected = error.kind() == RequestErrorKind::InvalidMedia;
        }
        require(rejected, "count_tokens rejects media too");
        input.messages[0].parts[0].media.kind = MediaKind::Video;
        rejected = false;
        try {
            (void)env.frontend->prepare(input);
        } catch (const RequestError& error) {
            rejected = error.kind() == RequestErrorKind::InvalidMedia &&
                       std::string(error.what()).find("video input is not supported") !=
                           std::string::npos;
        }
        require(rejected, "video input is rejected with InvalidMedia");
    }

    // prepare_tokens and plain helpers.
    {
        const auto ids = env.frontend->tokenize_text("<|start|>assistant");
        require(ids.size() == 2, "tokenize_text keeps framing tokens");
        const auto prepared = env.frontend->prepare_tokens(ids, true);
        require(prepared.summary().prompt_tokens == 2, "prepare_tokens");
        expect_throw([&] { (void)env.frontend->prepare_tokens({TokenId(kEmbeddingRows + 5)}, true); },
                     "token outside the vocabulary is rejected");
        require(env.frontend->default_stop_policy().token_ids.size() == 2, "default stop policy");
        const auto defaults = env.frontend->sampling_defaults();
        require(defaults.thinking.top_k == 64 && defaults.non_thinking.top_k == 64,
                "sampling defaults");
    }
}

void test_media_expansion(Env& env) {
    using models::frontend::Modality;
    using models::frontend::VisionItem;
    ChatMessage user;
    user.role = ChatRole::User;
    user.parts.push_back({.kind  = MessagePartKind::Media,
                          .media = {.kind = MediaKind::Image, .bytes = {1}}});
    user.parts.push_back({.text = "between "});
    user.parts.push_back({.kind  = MessagePartKind::Media,
                          .media = {.kind = MediaKind::Video, .bytes = {2}}});
    user.parts.push_back({.text = "Describe."});
    auto rendered = env.chat->render({&user, 1}, options_with());
    require(rendered.media.size() == 2, "two placeholders");

    VisionItem image;
    image.modality = Modality::Image;
    image.grid     = {1, 4, 6};
    VisionItem video;
    video.modality   = Modality::Video;
    video.grid       = {2, 4, 4};
    video.timestamps = {0.0, 1.5};
    gl::PromptBoundaries boundaries;
    boundaries.semantic = {rendered.output.text.size()};
    const auto before = rendered.output.text;
    const auto spans  = gl::expand_media(rendered, boundaries, std::vector<VisionItem>{image, video});

    const auto repeat = [](std::string_view token, int n) {
        std::string s;
        for (int i = 0; i < n; ++i) s += token;
        return s;
    };
    const std::string image_text = "<|image_start|>" + repeat("<|patch|>", 6) + "<|image_end|>";
    const std::string video_text = "<|vid_start|>Time: 0.0s" + repeat("<|video|>", 4) +
                                   "<|vid_frame_separator|>Time: 1.5s" + repeat("<|video|>", 4) +
                                   "<|vid_end|>";
    require(rendered.output.text.find(image_text + "between " + video_text + "Describe.") !=
                std::string::npos,
            "expanded media text");
    require(spans.size() == 2 && spans[0].size() == 1 && spans[1].size() == 2, "run spans");
    for (const auto& span : spans[0])
        require(rendered.output.text.substr(span.begin, span.end - span.begin) == repeat("<|patch|>", 6),
                "image run span");
    for (const auto& span : spans[1])
        require(rendered.output.text.substr(span.begin, span.end - span.begin) == repeat("<|video|>", 4),
                "video run span");
    require(boundaries.semantic[0] == rendered.output.text.size(), "boundary offsets are remapped");
    require(rendered.output.text.size() > before.size(), "text grew");

    // the expansion tokenizes into the framing tokens the model was trained on
    const auto ids = env.tokenizer().encode(image_text);
    require(ids.size() == 8 && ids.front() == env.framing().image_start &&
                ids[1] == env.framing().image_patch && ids.back() == env.framing().image_end,
            "image tokens");
    expect_throw(
        [&] {
            auto copy = env.chat->render({&user, 1}, options_with());
            gl::PromptBoundaries unused;
            (void)gl::expand_media(copy, unused, std::vector<VisionItem>{video, image});
        },
        "modality must match the placeholder");
}

} // namespace

int main() {
    const auto dir = model_dir();
    if (dir.empty() || !std::filesystem::exists(dir / "tokenizer.json") ||
        !std::filesystem::exists(dir / "generation_config.json")) {
        std::cout << "Skipping Muse Glimmer frontend tests: no checkpoint resources in "
                  << dir.string() << " (set GLIMMER_MODEL_DIR)\n";
        return 77;
    }
    try {
        Env env;
        test_template_goldens(env);
        test_reasoning_requests(env);
        test_tokenizer(env);
        test_decoder(env);
        test_grammar(env);
        test_sessions(env);
        test_prompts(env);
        test_media_expansion(env);
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << "\n";
        return 1;
    }
    std::cout << "Muse Glimmer frontend suite passed (" << g_checks << " checks)\n";
    return 0;
}
