#include "models/glimmer/frontend/message_decoder.h"

#include "models/common/qwen/frontend/tool_format.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <string>
#include <utility>

namespace ninfer::models::glimmer {
namespace {
using Events     = models::frontend::PublishedOutput;
using Contract   = models::qwen::frontend::ToolCallOutputContract;
using Encoding   = Contract::Encoding;
using SchemaType = text::SchemaType;
using Json       = nlohmann::json;

constexpr std::string_view kUtf8Replacement = "\xef\xbf\xbd";
constexpr std::string_view kCallsOpen       = "<atem:function_calls>";
constexpr std::string_view kCallsClose      = "</atem:function_calls>";
constexpr std::string_view kInvokeOpen      = "<atem:invoke name=\"";
constexpr std::string_view kInvokeClose     = "</atem:invoke>";
constexpr std::string_view kParamOpen       = "<atem:parameter name=\"";
constexpr std::string_view kParamClose      = "</atem:parameter>";
constexpr std::string_view kAttrClose       = "\">";
constexpr std::string_view kToPrefix        = " to=";
// Longest recipient (and attribute value) the decoder will buffer before calling it malformed.
constexpr std::size_t kMaxHeaderName = 256;

constexpr bool is_ws(char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; }

std::string consume_utf8(std::string& pending) {
    std::string decoded;
    decoded.reserve(pending.size());
    std::size_t offset = 0;
    while (offset < pending.size()) {
        const auto lead    = static_cast<unsigned char>(pending[offset]);
        std::size_t length = 0;
        if (lead <= 0x7fU) {
            decoded.push_back(pending[offset]);
            ++offset;
            continue;
        } else if (lead >= 0xc2U && lead <= 0xdfU) {
            length = 2;
        } else if (lead >= 0xe0U && lead <= 0xefU) {
            length = 3;
        } else if (lead >= 0xf0U && lead <= 0xf4U) {
            length = 4;
        } else {
            decoded.append(kUtf8Replacement);
            ++offset;
            continue;
        }

        bool malformed = false;
        for (std::size_t index = 1; index < length; ++index) {
            if (offset + index >= pending.size()) {
                pending.erase(0, offset);
                return decoded;
            }
            const auto byte      = static_cast<unsigned char>(pending[offset + index]);
            unsigned int minimum = 0x80U;
            unsigned int maximum = 0xbfU;
            if (index == 1) {
                if (lead == 0xe0U)
                    minimum = 0xa0U;
                else if (lead == 0xedU)
                    maximum = 0x9fU;
                else if (lead == 0xf0U)
                    minimum = 0x90U;
                else if (lead == 0xf4U)
                    maximum = 0x8fU;
            }
            if (byte < minimum || byte > maximum) {
                decoded.append(kUtf8Replacement);
                offset += index;
                malformed = true;
                break;
            }
        }
        if (malformed) continue;
        decoded.append(pending, offset, length);
        offset += length;
    }
    pending.clear();
    return decoded;
}

void append_text_event(Events& events, OutputChannel channel, std::string text) {
    if (text.empty()) return;
    if (!events.empty()) {
        if (auto* prev = std::get_if<OutputDelta>(&events.back()); prev && prev->channel == channel) {
            prev->text += text;
            return;
        }
    }
    events.emplace_back(OutputDelta{channel, std::move(text)});
}

// Length of the longest suffix of `value` that is a proper prefix of `marker`.
std::size_t suffix_prefix(std::string_view value, std::string_view marker) {
    for (auto n = std::min(value.size(), marker.size() - 1); n != 0; --n)
        if (value.substr(value.size() - n) == marker.substr(0, n)) return n;
    return 0;
}

std::string json_inner(std::string_view value) {
    const auto encoded = Json(std::string(value)).dump();
    return encoded.substr(1, encoded.size() - 2);
}

// Reverses the chat template's attribute escaping (and the common alternate spellings).
std::string unescape_attribute(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    static constexpr std::pair<std::string_view, char> kEntities[] = {
        {"&amp;", '&'}, {"&quot;", '"'}, {"&#39;", '\''}, {"&#x27;", '\''},
        {"&apos;", '\''}, {"&lt;", '<'}, {"&gt;", '>'}};
    for (std::size_t i = 0; i < text.size();) {
        bool replaced = false;
        if (text[i] == '&') {
            for (const auto& [entity, byte] : kEntities) {
                if (text.substr(i, entity.size()) == entity) {
                    out.push_back(byte);
                    i += entity.size();
                    replaced = true;
                    break;
                }
            }
        }
        if (!replaced) out.push_back(text[i++]);
    }
    return out;
}

// A recipient or invoke name may repeat itself ("get_weather.get_weather") or carry a namespace
// the declaration lacks. Resolve it to a declared bare name when that is unambiguous.
std::string resolve_tool_name(const std::string& raw, const Contract& contract) {
    const auto has = [&](std::string_view name) {
        return std::any_of(contract.tools.begin(), contract.tools.end(),
                           [&](const auto& tool) { return tool.name == name; });
    };
    if (has(raw)) return raw;
    const auto first = raw.find('.');
    if (first == std::string::npos) return raw;
    if (const auto prefix = raw.substr(0, first); has(prefix)) return prefix;
    if (const auto suffix = raw.substr(raw.rfind('.') + 1); has(suffix)) return suffix;
    return raw;
}

constexpr bool header_name_byte(char c) {
    return !is_ws(c) && c != '<' && c != '>' && static_cast<unsigned char>(c) >= 0x20U &&
           c != 0x7f;
}

enum class HeaderCheck : std::uint8_t { Prefix, Complete, Invalid };

// A header is " to=NAME" with optional trailing whitespace; "" is the not-yet-started header.
HeaderCheck check_header(std::string_view header, std::string* recipient = nullptr) {
    if (header.size() <= kToPrefix.size())
        return kToPrefix.substr(0, header.size()) == header ? HeaderCheck::Prefix
                                                            : HeaderCheck::Invalid;
    if (!header.starts_with(kToPrefix)) return HeaderCheck::Invalid;
    std::size_t pos = kToPrefix.size();
    while (pos < header.size() && header_name_byte(header[pos])) ++pos;
    const auto name = header.substr(kToPrefix.size(), pos - kToPrefix.size());
    if (name.size() > kMaxHeaderName) return HeaderCheck::Invalid;
    for (auto i = pos; i < header.size(); ++i)
        if (!is_ws(header[i])) return HeaderCheck::Invalid;
    if (name.empty()) return HeaderCheck::Prefix;
    if (recipient) *recipient = std::string(name);
    return HeaderCheck::Complete;
}

constexpr bool recovery_name_byte(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' ||
           c == '.' || c == '-';
}

// True while `tail` could still turn into " to=NAME" (the model writing a header directly after
// a body, without <|eom|><|start|>assistant).
bool recovery_tail(std::string_view tail) {
    bool spaced = false;
    if (!tail.empty() && tail.front() == ' ') {
        tail.remove_prefix(1);
        spaced = true;
    }
    if (tail.empty()) return spaced;
    if (std::string_view("to=").starts_with(tail)) return true;
    if (!tail.starts_with("to=")) return false;
    tail.remove_prefix(3);
    return tail.size() <= kMaxHeaderName &&
           std::all_of(tail.begin(), tail.end(), recovery_name_byte);
}

std::size_t recovery_tail_size(std::string_view text) {
    constexpr std::size_t kLongest = 1 + 3 + kMaxHeaderName;
    const std::size_t floor        = text.size() > kLongest ? text.size() - kLongest : 0;
    for (std::size_t i = floor; i < text.size(); ++i) {
        if ((text[i] == ' ' || text[i] == 't') && recovery_tail(text.substr(i)))
            return text.size() - i;
    }
    return 0;
}

constexpr std::uint8_t type_bit(SchemaType type) { return static_cast<std::uint8_t>(type); }

bool admits(text::SchemaTypes types, SchemaType type) { return (types.bits & type_bit(type)) != 0; }

// Whether a parsed JSON value is one the declared parameter type allows.
bool admits_value(text::SchemaTypes types, const Json& value) {
    if (value.is_null()) return admits(types, SchemaType::Null);
    if (value.is_boolean()) return admits(types, SchemaType::Boolean);
    if (value.is_string()) return admits(types, SchemaType::String);
    if (value.is_object()) return admits(types, SchemaType::Object);
    if (value.is_array()) return admits(types, SchemaType::Array);
    if (value.is_number_integer()) return admits(types, SchemaType::Integer) || admits(types, SchemaType::Number);
    if (value.is_number_float()) {
        const double number = value.get<double>();
        return admits(types, SchemaType::Number) ||
               (admits(types, SchemaType::Integer) && number == static_cast<double>(static_cast<long long>(number)));
    }
    return false;
}

std::string_view trim(std::string_view text) {
    while (!text.empty() && is_ws(text.front())) text.remove_prefix(1);
    while (!text.empty() && is_ws(text.back())) text.remove_suffix(1);
    return text;
}

} // namespace

class MessageDecoder::Impl {
public:
    enum class Phase : std::uint8_t { Header, Body, Between, Done, Failed };
    enum class Route : std::uint8_t { Reasoning, Content, Dropped, Tool };
    enum class Atem : std::uint8_t { Start, Invokes, Params, Value, Closed, Plain };

    // Parse state of one tool message's ATEM body.
    struct ToolBody {
        Atem phase = Atem::Start;
        // Valid UTF-8 not yet consumed, and the whole message body until a call has started (so an
        // unrecognized body can be published as ordinary content).
        std::string pending;
        std::string raw;
        std::size_t cursor        = 0;
        bool call_in_message      = false;
        bool call_open            = false;
        const Contract::Tool* tool = nullptr;
        std::size_t members       = 0;
        std::vector<std::string> names;
        std::string key;
        const Contract::Parameter* parameter = nullptr;
        Encoding encoding                    = Encoding::BufferedNormalize;
        bool null_pending                    = false;
        std::string value;
    };

    struct State {
        Phase phase = Phase::Header;
        Route route = Route::Content;
        // Header: bytes after "<|start|>assistant" (or the "assistant" role word while expect_role).
        std::string header;
        bool expect_role = false;
        std::string utf8_pending;
        // Reasoning/Content: bytes that may still become a " to=NAME" recovery header.
        std::string holdback;
        ToolBody tool_body;
        bool saw_content = false;
        std::vector<GeneratedToolCall> calls;
        ToolCallParseDiagnostics diagnostics;
        FramingDiagnostics framing_notes;
        std::optional<models::frontend::ToolOutputError> failure;
        ConstraintOutputBranch branch = ConstraintOutputBranch::Undecided;
    };

    Impl(FramingTokens framing_, InitialState initial, std::shared_ptr<const Contract> tools_,
         std::size_t max_name_, bool preserve_special_, bool thinking_possible_)
        : framing(framing_), tools(std::move(tools_)), max_name(max_name_),
          preserve_special(preserve_special_), thinking_possible(thinking_possible_) {
        switch (initial) {
        case InitialState::Header:
            committed.phase = Phase::Header;
            break;
        case InitialState::Content:
            committed.phase       = Phase::Body;
            committed.route       = Route::Content;
            committed.saw_content = true;
            committed.branch      = ConstraintOutputBranch::Content;
            break;
        case InitialState::Reasoning:
            committed.phase = Phase::Body;
            committed.route = Route::Reasoning;
            break;
        }
    }

    static bool is_reasoning(const State& s) noexcept {
        return s.phase == Phase::Body && s.route == Route::Reasoning;
    }

    [[nodiscard]] bool constrained() const noexcept { return tools && tools->constrained; }

    // ---- content ------------------------------------------------------------------------

    void emit_content(State& s, std::string text, Events& events) {
        if (text.empty()) return;
        s.saw_content = true;
        if (s.branch == ConstraintOutputBranch::Undecided) s.branch = ConstraintOutputBranch::Content;
        append_text_event(events, OutputChannel::Content, std::move(text));
    }

    // Reasoning and content bodies publish everything except a tail that might be a recovery header.
    void publish_body_text(State& s, std::string text, Events& events) {
        if (text.empty() && s.holdback.empty()) return;
        std::string combined = std::move(s.holdback);
        combined += text;
        const auto tail = recovery_tail_size(combined);
        s.holdback      = combined.substr(combined.size() - tail);
        combined.resize(combined.size() - tail);
        if (combined.empty()) return;
        if (s.route == Route::Reasoning)
            append_text_event(events, OutputChannel::Reasoning, std::move(combined));
        else
            emit_content(s, std::move(combined), events);
    }

    void flush_body_text(State& s, Events& events) {
        std::string tail = std::move(s.holdback);
        s.holdback.clear();
        if (!s.utf8_pending.empty()) {
            s.utf8_pending.clear();
            tail.append(kUtf8Replacement);
        }
        if (tail.empty()) return;
        if (s.route == Route::Reasoning)
            append_text_event(events, OutputChannel::Reasoning, std::move(tail));
        else
            emit_content(s, std::move(tail), events);
    }

    // ---- tool calls ---------------------------------------------------------------------

    std::uint32_t call_index(const State& s) const noexcept {
        return static_cast<std::uint32_t>(s.calls.size() - 1);
    }

    void arguments(State& s, std::string value, bool complete, Events& events) {
        if (value.empty() && !complete) return;
        s.calls.back().arguments_json += value;
        if (!events.empty()) {
            if (auto* last = std::get_if<ToolArgumentsDelta>(&events.back());
                last && last->index == call_index(s) && !last->parameter_complete) {
                last->text += value;
                last->parameter_complete = complete;
                return;
            }
        }
        events.emplace_back(ToolArgumentsDelta{call_index(s), std::move(value), complete});
    }

    void end_call(State& s, ToolCallStatus status, Events& events) {
        auto& b = s.tool_body;
        if (!b.call_open || s.calls.empty() || s.calls.back().status != ToolCallStatus::InProgress)
            return;
        s.calls.back().status = status;
        if (status == ToolCallStatus::Complete) ++s.diagnostics.structured_call_count;
        events.emplace_back(ToolCallEnd{call_index(s), status});
        b.call_open = false;
    }

    void fail(State& s, std::string message, Events& events) {
        s.failure = models::frontend::ToolOutputError{
            constrained() ? models::frontend::ToolOutputErrorKind::ContractViolation
                          : models::frontend::ToolOutputErrorKind::InvalidModelOutput,
            std::move(message)};
        end_call(s, ToolCallStatus::Incomplete, events);
        s.phase = Phase::Failed;
        s.tool_body = {};
    }

    // Publishes an unusable tool body as ordinary content. Only possible before a call started.
    void fall_back_to_content(State& s, ToolCallParseFallbackReason reason, Events& events) {
        auto& b = s.tool_body;
        if (constrained() || b.call_in_message || !s.calls.empty()) {
            fail(s, "malformed tool call", events);
            return;
        }
        s.diagnostics.fallback_reason = reason;
        std::string body              = std::move(b.raw);
        b                             = {};
        b.phase                       = Atem::Plain;
        emit_content(s, std::move(body), events);
    }

    bool start_call(State& s, const std::string& raw_name, Events& events) {
        auto& b = s.tool_body;
        if (!tools || tools->tools.empty()) {
            fall_back_to_content(s, ToolCallParseFallbackReason::UndeclaredTool, events);
            return false;
        }
        const auto name = resolve_tool_name(raw_name, *tools);
        if (name.empty() || name.size() > max_name) {
            fall_back_to_content(s, ToolCallParseFallbackReason::InvalidToolName, events);
            return false;
        }
        const auto found = std::find_if(tools->tools.begin(), tools->tools.end(),
                                        [&](const auto& tool) { return tool.name == name; });
        if (found == tools->tools.end()) {
            fall_back_to_content(s, ToolCallParseFallbackReason::UndeclaredTool, events);
            return false;
        }
        if (!tools->parallel && !s.calls.empty()) {
            fail(s, "multiple tool calls are not allowed", events);
            return false;
        }
        s.calls.push_back({name, {}, ToolCallStatus::InProgress});
        events.emplace_back(ToolCallStart{call_index(s), name});
        s.branch         = ConstraintOutputBranch::Tools;
        b.call_in_message = true;
        b.call_open       = true;
        b.tool            = &*found;
        b.members         = 0;
        b.names.clear();
        b.raw.clear();
        arguments(s, "{", false, events);
        return true;
    }

    void begin_value(State& s, Events& events) {
        auto& b      = s.tool_body;
        b.value.clear();
        b.null_pending = false;
        b.encoding     = b.parameter ? b.parameter->encoding : Encoding::BufferedNormalize;
        if (b.encoding != Encoding::RawString) return;
        std::string prefix = (b.members++ ? "," : "") + Json(b.key).dump() + ":";
        b.null_pending     = b.parameter && admits(b.parameter->types, SchemaType::Null);
        if (!b.null_pending) prefix += "\"";
        arguments(s, std::move(prefix), false, events);
    }

    void value_bytes(State& s, std::string_view bytes, Events& events) {
        auto& b = s.tool_body;
        if (b.encoding != Encoding::RawString) {
            b.value.append(bytes);
            return;
        }
        if (b.null_pending) {
            b.value.append(bytes);
            if (std::string_view("null").starts_with(b.value)) return;
            b.null_pending = false;
            arguments(s, "\"" + json_inner(b.value), false, events);
            b.value.clear();
            return;
        }
        arguments(s, json_inner(bytes), false, events);
    }

    void finish_value(State& s, Events& events) {
        auto& b = s.tool_body;
        if (b.encoding == Encoding::RawString) {
            if (b.null_pending) {
                if (b.value == "null")
                    arguments(s, "null", true, events);
                else
                    arguments(s, "\"" + json_inner(b.value) + "\"", true, events);
            } else {
                arguments(s, "\"", true, events);
            }
        } else {
            const auto value  = trim(b.value);
            Json parsed       = Json::parse(value.begin(), value.end(), nullptr, false);
            const bool is_json = !parsed.is_discarded() && !value.empty();
            const bool declared =
                b.parameter && b.parameter->policy == Contract::NormalizationPolicy::DeclaredTypes;
            if (!b.parameter || (declared && (!is_json || !admits_value(b.parameter->types, parsed))))
                ++s.diagnostics.schema_mismatch_arguments;
            const std::string encoded = is_json ? std::string(value) : Json(std::string(value)).dump();
            arguments(s, (b.members++ ? "," : "") + Json(b.key).dump() + ":" + encoded, true, events);
        }
        b.value.clear();
        b.null_pending = false;
        b.parameter    = nullptr;
    }

    void consume(ToolBody& b, std::size_t count) { b.cursor += count; }

    // Returns true while progress was made.
    bool tool_step(State& s, Events& events) {
        auto& b = s.tool_body;
        const std::string_view input = std::string_view(b.pending).substr(b.cursor);
        const auto skip_ws           = [&] {
            std::size_t n = 0;
            while (n < input.size() && is_ws(input[n])) ++n;
            consume(b, n);
            return n != 0;
        };
        switch (b.phase) {
        case Atem::Plain:
        case Atem::Closed:
            consume(b, input.size());
            return false;
        case Atem::Start: {
            if (skip_ws()) return true;
            if (input.empty()) return false;
            if (input.starts_with(kCallsOpen)) {
                consume(b, kCallsOpen.size());
                b.phase = Atem::Invokes;
                return true;
            }
            if (kCallsOpen.starts_with(input)) return false;
            fall_back_to_content(s, ToolCallParseFallbackReason::MalformedStructure, events);
            return false;
        }
        case Atem::Invokes: {
            if (skip_ws()) return true;
            if (input.empty()) return false;
            if (input.starts_with(kCallsClose)) {
                consume(b, kCallsClose.size());
                b.phase = Atem::Closed;
                return true;
            }
            if (kCallsClose.starts_with(input) || kInvokeOpen.starts_with(input)) return false;
            if (!input.starts_with(kInvokeOpen)) {
                if (b.call_in_message)
                    fail(s, "unexpected text between tool invocations", events);
                else
                    fall_back_to_content(s, ToolCallParseFallbackReason::MalformedStructure, events);
                return false;
            }
            const auto end = input.find(kAttrClose, kInvokeOpen.size());
            if (end == std::string_view::npos) {
                if (input.size() - kInvokeOpen.size() > 6 * kMaxHeaderName) {
                    if (b.call_in_message)
                        fail(s, "tool invocation name is too long", events);
                    else
                        fall_back_to_content(s, ToolCallParseFallbackReason::InvalidToolName, events);
                }
                return false;
            }
            const auto raw_name =
                unescape_attribute(input.substr(kInvokeOpen.size(), end - kInvokeOpen.size()));
            // The name is consumed from the raw prefix only after a call starts: a fallback
            // publishes the unconsumed text.
            if (!start_call(s, raw_name, events)) return false;
            consume(b, end + kAttrClose.size());
            b.phase = Atem::Params;
            return true;
        }
        case Atem::Params: {
            if (skip_ws()) return true;
            if (input.empty()) return false;
            if (input.starts_with(kInvokeClose)) {
                consume(b, kInvokeClose.size());
                arguments(s, "}", false, events);
                end_call(s, ToolCallStatus::Complete, events);
                b.phase = Atem::Invokes;
                return true;
            }
            if (kInvokeClose.starts_with(input) || kParamOpen.starts_with(input)) return false;
            if (!input.starts_with(kParamOpen)) {
                fail(s, "malformed tool parameter header", events);
                return false;
            }
            const auto end = input.find(kAttrClose, kParamOpen.size());
            if (end == std::string_view::npos) {
                if (input.size() - kParamOpen.size() > 6 * kMaxHeaderName)
                    fail(s, "tool parameter name is too long", events);
                return false;
            }
            b.key = unescape_attribute(input.substr(kParamOpen.size(), end - kParamOpen.size()));
            if (b.key.empty()) {
                fail(s, "empty tool parameter name", events);
                return false;
            }
            // A repeated name is emitted as written (JSON permits it) and reported, not fatal:
            // the grammar cannot rule it out for open-ended parameter lists.
            if (std::find(b.names.begin(), b.names.end(), b.key) != b.names.end())
                ++s.diagnostics.schema_mismatch_arguments;
            else
                b.names.push_back(b.key);
            const auto& parameters = b.tool->parameters;
            const auto found = std::find_if(parameters.begin(), parameters.end(),
                                            [&](const auto& item) { return item.name == b.key; });
            b.parameter      = found == parameters.end() ? nullptr : &*found;
            consume(b, end + kAttrClose.size());
            b.phase = Atem::Value;
            begin_value(s, events);
            return true;
        }
        case Atem::Value: {
            const auto close = input.find(kParamClose);
            if (close != std::string_view::npos) {
                value_bytes(s, input.substr(0, close), events);
                consume(b, close + kParamClose.size());
                finish_value(s, events);
                b.phase = Atem::Params;
                return true;
            }
            const auto keep = suffix_prefix(input, kParamClose);
            const auto safe = input.size() - keep;
            if (!safe) return false;
            value_bytes(s, input.substr(0, safe), events);
            consume(b, safe);
            return false;
        }
        }
        return false;
    }

    void tool_feed(State& s, std::string_view text, Events& events) {
        auto& b = s.tool_body;
        if (b.phase == Atem::Plain) {
            emit_content(s, std::string(text), events);
            return;
        }
        if (!b.call_in_message) b.raw.append(text);
        b.pending.append(text);
        while (s.phase != Phase::Failed && b.phase != Atem::Plain && tool_step(s, events)) {}
        if (s.phase == Phase::Failed) return;
        if (b.phase == Atem::Plain) {
            // Fallback already published the body; the remainder was not yet consumed.
            return;
        }
        b.pending.erase(0, b.cursor);
        b.cursor = 0;
    }

    // The message ended (or the output was cut off) inside a tool body.
    void tool_finish(State& s, bool interrupted, Events& events) {
        auto& b = s.tool_body;
        if (b.phase == Atem::Plain || s.phase == Phase::Failed) {
            b = {};
            return;
        }
        if (!b.call_in_message) {
            // Cut off before a call started. While the body is still opening a call (Start or
            // Invokes), everything buffered is an unfinished prefix of the markup: anything else
            // was already published as content or failed while it was fed. It is the start of a
            // tool call, neither content nor a malformed call, so drop it, as an interrupted
            // call's arguments end without their closing tags.
            if (interrupted && b.phase != Atem::Closed) {
                b = {};
                return;
            }
            // Nothing was recognised: whitespace is dropped, anything else is content.
            if (!trim(b.raw).empty())
                fall_back_to_content(s, ToolCallParseFallbackReason::MalformedStructure, events);
            b = {};
            return;
        }
        if (b.call_open) {
            if (interrupted)
                end_call(s, ToolCallStatus::Incomplete, events);
            else
                fail(s, "incomplete tool call at message end", events);
        }
        if (s.phase != Phase::Failed) b = {};
    }

    // ---- messages -----------------------------------------------------------------------

    void close_message(State& s, bool interrupted, Events& events) {
        if (s.phase != Phase::Body) return;
        switch (s.route) {
        case Route::Reasoning:
        case Route::Content:
            flush_body_text(s, events);
            break;
        case Route::Tool:
            // A code point split by the cut cannot complete a markup prefix; it goes with it.
            if (interrupted && !s.tool_body.call_in_message &&
                (s.tool_body.phase == Atem::Start || s.tool_body.phase == Atem::Invokes))
                s.utf8_pending.clear();
            if (!s.utf8_pending.empty()) {
                s.utf8_pending.clear();
                tool_feed(s, kUtf8Replacement, events);
            }
            if (s.phase != Phase::Failed) tool_finish(s, interrupted, events);
            break;
        case Route::Dropped:
            s.utf8_pending.clear();
            break;
        }
        if (s.phase != Phase::Failed) s.phase = Phase::Between;
    }

    void open_message(State& s, const std::string& recipient, Events& events) {
        s.phase       = Phase::Body;
        s.header.clear();
        s.utf8_pending.clear();
        s.holdback.clear();
        s.tool_body = {};
        if (recipient == "self") {
            s.route = Route::Reasoning;
        } else if (recipient.empty() || recipient == "user" || recipient == "commentary") {
            s.route = Route::Content;
        } else if (recipient == "developer") {
            s.route = Route::Dropped;
            ++s.framing_notes.dropped_messages;
        } else {
            s.route                   = Route::Tool;
            s.diagnostics.marker_seen = true;
            if (tools && tools->constrained && tools->tools.empty()) {
                fail(s, "tool call emitted while tools are disabled", events);
                return;
            }
            if (!tools || tools->tools.empty()) {
                // No tool is callable: the body is shown as text.
                s.diagnostics.fallback_reason = ToolCallParseFallbackReason::UndeclaredTool;
                s.tool_body.phase             = Atem::Plain;
            }
        }
    }

    // A header that is not " to=NAME": the model wrote text where a header belongs.
    void header_to_content(State& s, Events& events) {
        ++s.framing_notes.header_fallbacks;
        std::string text = std::move(s.header);
        s.header.clear();
        s.phase       = Phase::Body;
        s.route       = Route::Content;
        s.holdback.clear();
        s.tool_body = {};
        publish_body_text(s, std::move(text), events);
    }

    void begin_header(State& s, bool expect_role) {
        s.phase       = Phase::Header;
        s.header.clear();
        s.utf8_pending.clear();
        s.holdback.clear();
        s.expect_role = expect_role;
    }

    void header_text(State& s, std::string_view bytes, Events& events) {
        s.utf8_pending.append(bytes);
        s.header += consume_utf8(s.utf8_pending);
        if (s.expect_role) {
            const auto role = kAssistantRole;
            if (s.header.size() < role.size()) {
                if (!role.starts_with(s.header)) {
                    s.framing_notes.foreign_role = true;
                    s.phase                      = Phase::Done;
                }
                return;
            }
            if (!s.header.starts_with(role)) {
                s.framing_notes.foreign_role = true;
                s.phase                      = Phase::Done;
                return;
            }
            s.header.erase(0, role.size());
            s.expect_role = false;
        }
        if (check_header(s.header) == HeaderCheck::Invalid) header_to_content(s, events);
    }

    // <|message|> inside a header.
    void header_complete(State& s, Events& events) {
        if (s.expect_role) {
            // "<|start|><|message|>" or "<|start|>asst<|message|>": not an assistant message.
            s.framing_notes.foreign_role = true;
            s.phase                      = Phase::Done;
            return;
        }
        std::string recipient;
        const auto check = check_header(s.header, &recipient);
        if (check == HeaderCheck::Invalid) {
            header_to_content(s, events);
            return;
        }
        if (check != HeaderCheck::Complete) {
            recipient.clear();
            if (!s.header.empty()) ++s.framing_notes.header_fallbacks;
        }
        open_message(s, recipient, events);
    }

    // <|message|> inside a reasoning or content body.
    void body_message_token(State& s, Events& events) {
        auto tail = std::string_view(s.holdback);
        if (!tail.empty() && tail.front() == ' ') tail.remove_prefix(1);
        if (tail.starts_with("to=") && tail.size() > 3 && s.utf8_pending.empty()) {
            const std::string recipient(tail.substr(3));
            s.holdback.clear();
            ++s.framing_notes.recovered_headers;
            // The recovered header ends the message whose body it interrupted.
            s.phase = Phase::Body;
            flush_body_text(s, events);
            open_message(s, recipient, events);
            return;
        }
        ++s.framing_notes.stray_message_tokens;
    }

    PreviewStep step(State& s, TokenId token, std::string_view bytes, bool is_special,
                     bool /*is_control*/) {
        PreviewStep out;
        const auto done = [&]() -> PreviewStep {
            out.in_reasoning_after = is_reasoning(s);
            return std::move(out);
        };
        if (s.phase == Phase::Failed || s.phase == Phase::Done) return done();

        if (token == framing.start) {
            if (s.phase == Phase::Body) {
                ++s.framing_notes.implicit_message_ends;
                close_message(s, false, out.events);
            }
            if (s.phase != Phase::Failed) begin_header(s, true);
            return done();
        }
        if (token == framing.message) {
            switch (s.phase) {
            case Phase::Header:
                header_complete(s, out.events);
                break;
            case Phase::Body:
                if (s.route == Route::Reasoning || s.route == Route::Content)
                    body_message_token(s, out.events);
                else
                    ++s.framing_notes.stray_message_tokens;
                break;
            default:
                ++s.framing_notes.stray_message_tokens;
                break;
            }
            return done();
        }
        if (token == framing.eom) {
            if (s.phase == Phase::Body) {
                close_message(s, false, out.events);
            } else if (s.phase == Phase::Header) {
                s.header.clear();
                s.utf8_pending.clear();
                s.phase = Phase::Between;
            }
            return done();
        }
        if (token == framing.eot || token == framing.end_of_text) {
            finish_turn(s, false, out.events);
            return done();
        }

        const std::string_view effective =
            (!preserve_special && is_special) ? std::string_view{} : bytes;
        switch (s.phase) {
        case Phase::Header:
            if (!effective.empty() || !s.utf8_pending.empty()) header_text(s, effective, out.events);
            break;
        case Phase::Body:
            if (s.route == Route::Reasoning) out.count_reasoning_token = true;
            if (effective.empty()) break;
            s.utf8_pending.append(effective);
            switch (s.route) {
            case Route::Reasoning:
            case Route::Content:
                publish_body_text(s, consume_utf8(s.utf8_pending), out.events);
                break;
            case Route::Tool: {
                const auto text = consume_utf8(s.utf8_pending);
                if (!text.empty()) tool_feed(s, text, out.events);
                break;
            }
            case Route::Dropped:
                s.utf8_pending.clear();
                break;
            }
            break;
        case Phase::Between:
            if (!effective.empty()) {
                // Text between messages: show it rather than lose it.
                ++s.framing_notes.unframed_text_tokens;
                s.phase = Phase::Body;
                s.route = Route::Content;
                s.holdback.clear();
                s.tool_body = {};
                s.utf8_pending.append(effective);
                publish_body_text(s, consume_utf8(s.utf8_pending), out.events);
            }
            break;
        case Phase::Done:
        case Phase::Failed:
            break;
        }
        return done();
    }

    // End of the assistant turn (stop token, truncation or the stream ending).
    void finish_turn(State& s, bool interrupted, Events& events) {
        switch (s.phase) {
        case Phase::Failed:
        case Phase::Done:
            return;
        case Phase::Header:
            // A header cut off by the end of the turn is framing, not content.
            s.header.clear();
            break;
        case Phase::Body:
            close_message(s, interrupted, events);
            break;
        case Phase::Between:
            break;
        }
        if (s.phase != Phase::Failed) s.phase = Phase::Done;
    }

    Events finish(State& s, FinishReason reason) {
        Events events;
        const bool interrupted =
            reason == FinishReason::OutputLimit || reason == FinishReason::ContextCapacity ||
            reason == FinishReason::Cancelled || reason == FinishReason::StopString;
        finish_turn(s, interrupted, events);
        return events;
    }

    FramingTokens framing;
    std::shared_ptr<const Contract> tools;
    std::size_t max_name   = 128;
    bool preserve_special  = false;
    bool thinking_possible = true;
    State committed;
    State preview;
    bool preview_active = false;
};

MessageDecoder::MessageDecoder(FramingTokens framing, InitialState initial,
                               std::shared_ptr<const Contract> tools,
                               std::size_t max_tool_name_length, bool preserve_special_tokens,
                               bool thinking_possible)
    : impl_(std::make_unique<Impl>(framing, initial, std::move(tools), max_tool_name_length,
                                   preserve_special_tokens, thinking_possible)) {}

MessageDecoder::~MessageDecoder() = default;

bool MessageDecoder::in_reasoning() const noexcept { return Impl::is_reasoning(impl_->committed); }

bool MessageDecoder::may_enter_reasoning() const noexcept {
    const auto& s = impl_->committed;
    return impl_->thinking_possible && s.phase != Impl::Phase::Done && s.phase != Impl::Phase::Failed;
}

void MessageDecoder::begin_preview() {
    impl_->preview        = impl_->committed;
    impl_->preview_active = true;
}

MessageDecoder::PreviewStep MessageDecoder::preview_token(TokenId token, std::string_view bytes,
                                                          bool is_special, bool is_control) {
    return impl_->step(impl_->preview, token, bytes, is_special, is_control);
}

models::frontend::PublishedOutput MessageDecoder::preview_finish(FinishReason reason) {
    return impl_->finish(impl_->preview, reason);
}

void MessageDecoder::commit_preview() noexcept {
    if (!impl_->preview_active) return;
    impl_->committed      = std::move(impl_->preview);
    impl_->preview_active = false;
}

void MessageDecoder::discard_preview() noexcept { impl_->preview_active = false; }

std::vector<GeneratedToolCall> MessageDecoder::take_tool_calls() noexcept {
    return std::move(impl_->committed.calls);
}

ToolCallParseDiagnostics MessageDecoder::diagnostics() const noexcept {
    return impl_->committed.diagnostics;
}

std::optional<models::frontend::ToolOutputError> MessageDecoder::error() const {
    return impl_->committed.failure;
}

ConstraintOutputBranch MessageDecoder::branch() const noexcept { return impl_->committed.branch; }

FramingDiagnostics MessageDecoder::framing_diagnostics() const noexcept {
    return impl_->committed.framing_notes;
}

} // namespace ninfer::models::glimmer
