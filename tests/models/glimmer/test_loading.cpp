// Glimmer artifact binding: a miniature two-layer model (sliding + full) laid out exactly as
// notes/artifact-contract.md describes, bound by the family binder and resolved for loading.
#include "artifact/binder.h"
#include "artifact/fixture.h"
#include "artifact/formats.h"
#include "models/glimmer/load.h"

#include <array>
#include <iostream>

namespace {

using namespace ninfer;
using namespace ninfer::models;
namespace gl = ninfer::models::glimmer;
using namespace ninfer::test::artifact_fixture;

constexpr std::uint64_t kHidden = 128, kUnpadded = 272, kHeadRows = 384, kQ = 16, kKV = 8,
                        kIntermediate = 24, kHeadDim = 8;

Json added_token(int id, const std::string& content) {
    return {{"id", id},        {"content", content}, {"special", true},    {"single_word", false},
            {"lstrip", false}, {"rstrip", false},    {"normalized", false}};
}

struct ModelFixture {
    Fixture file;

    void tensor(const std::string& id, std::vector<std::uint64_t> shape, QType format = QType::BF16,
                QuantLayout layout = QuantLayout::Contiguous) {
        const auto geometry = weight_geometry(format, layout, shape);
        const auto offset   = (file.payload.size() + 255) / 256 * 256;
        file.payload.resize(offset + geometry.bytes);
        file.root["objects"].push_back({{"id", id},
                                        {"kind", "tensor"},
                                        {"shape", shape},
                                        {"format", artifact::format_name(format)},
                                        {"layout", artifact::layout_name(layout)},
                                        {"offset", offset},
                                        {"bytes", geometry.bytes}});
    }

    void resource(const std::string& role, const std::string& bytes) {
        const auto offset = file.payload.size();
        for (const auto byte : bytes) { file.payload.push_back(std::byte(byte)); }
        file.root["objects"].push_back({{"id", role},
                                        {"kind", "resource"},
                                        {"encoding", "raw_bytes_v1"},
                                        {"offset", offset},
                                        {"bytes", bytes.size()}});
        file.root["components"]["text"]["resources"][role] = role;
    }

    void use(const std::string& name, const std::string& input) {
        file.root["uses"].push_back(
            {{"parameter", name}, {"input", input}, {"activation_policy", "AllowA4"}});
    }

    void parameter(const std::string& name, std::vector<std::uint64_t> shape,
                   const std::string& input = {}) {
        tensor(name, shape);
        file.root["bindings"][name] = {{"object", name}};
        if (!input.empty()) { use(name, input); }
    }

    static Json text_config() {
        Json layers = {"sliding_attention", "full_attention"};
        return {{"architectures", {"MuseGlimmerForCausalLM"}},
                {"model_type", "muse_glimmer_text"},
                {"hidden_size", kHidden},
                {"vocab_size", kHeadRows},
                {"unpadded_vocab_size", kUnpadded},
                {"num_hidden_layers", 2},
                {"max_position_embeddings", 4096},
                {"tie_word_embeddings", false},
                {"rms_norm_eps", 1e-5},
                {"post_norm_eps", 1e-8},
                {"num_attention_heads", 2},
                {"num_key_value_heads", 1},
                {"head_dim", kHeadDim},
                {"intermediate_size", kIntermediate},
                {"sliding_window", 64},
                {"layer_types", layers},
                {"layer_uses_rope", {true, false}},
                {"rope_parameters", {{"rope_theta", 500000.0}, {"rope_type", "default"}}},
                {"qk_scale_factor", 3.87},
                {"output_multiplier", 0.196},
                {"final_logit_softcapping", 20.0}};
    }

    ModelFixture() {
        file.payload.clear();
        file.root = {{"components", {{"text", {{"config", text_config()}}}}},
                     {"objects", Json::array()},
                     {"bindings", Json::object()},
                     {"uses", Json::array()},
                     {"metadata", {{"name", "a-user-trained-model"}}}};
        parameter("text/token_embedding", {kUnpadded, kHidden});
        parameter("text/output_head", {kHeadRows, kHidden}, "text/final_hidden");
        parameter("text/embed_norm", {kHidden});
        parameter("text/final_norm", {kHidden});
        for (int layer = 0; layer < 2; ++layer) {
            const std::string p = "text/layers/" + std::to_string(layer) + "/";
            parameter(p + "input_norm", {kHidden});
            parameter(p + "post_attention_norm", {kHidden});
            parameter(p + "pre_feedforward_norm", {kHidden});
            parameter(p + "post_feedforward_norm", {kHidden});
            parameter(p + "attention/query", {kQ, kHidden}, p + "mixer_input");
            parameter(p + "attention/key", {kKV, kHidden}, p + "mixer_input");
            parameter(p + "attention/gate", {kQ, kHidden}, p + "mixer_input");
            parameter(p + "attention/value", {kKV, kHidden}, p + "mixer_input");
            parameter(p + "attention/query_norm", {kHeadDim});
            parameter(p + "attention/key_norm", {kHeadDim});
            parameter(p + "attention/output", {kHidden, kQ}, p + "attention/gated_output");
            parameter(p + "mlp/gate", {kIntermediate, kHidden}, p + "ffn_input");
            parameter(p + "mlp/up", {kIntermediate, kHidden}, p + "ffn_input");
            parameter(p + "mlp/down", {kHidden, kIntermediate}, p + "mlp/product");
        }

        Json vocab    = Json::object();
        unsigned next = 256;
        for (unsigned byte = 0; byte < 256; ++byte) {
            const bool visible =
                (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174;
            const unsigned cp = visible ? byte : next++;
            std::string token;
            if (cp < 128) {
                token.push_back(static_cast<char>(cp));
            } else {
                token.push_back(static_cast<char>(0xc0 | (cp >> 6)));
                token.push_back(static_cast<char>(0x80 | (cp & 63)));
            }
            vocab[token] = byte;
        }
        Json added   = Json::array();
        Json decoder = Json::object();
        // The Glimmer frontend validates the framing tokens at load; "assistant" is an ordinary
        // (non-special) token in the real vocabulary.
        const std::array specials = {"<|start|>",       "<|message|>",     "<|eom|>",
                                     "<|eot|>",         "<|end_of_text|>", "assistant",
                                     "<|patch|>",       "<|video|>",       "<|image_start|>",
                                     "<|image_end|>",   "<|vid_start|>",   "<|vid_end|>",
                                     "<|vid_frame_separator|>"};
        for (std::size_t i = 0; i < specials.size(); ++i) {
            auto token = added_token(static_cast<int>(256 + i), specials[i]);
            if (i == 5) token["special"] = false;
            added.push_back(token);
            decoder[std::to_string(256 + i)] = token;
        }
        resource(
            "tokenizer.json",
            Json{
                {"normalizer", {{"type", "NFC"}}},
                {"pre_tokenizer",
                 Json::parse(
                     R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"use_regex":false}]})json")},
                {"decoder", {{"type", "ByteLevel"}}},
                {"model", {{"type", "BPE"}, {"vocab", vocab}, {"merges", Json::array()}}},
                {"added_tokens", added}}
                .dump());
        resource("tokenizer_config.json", Json{{"added_tokens_decoder", decoder}}.dump());
        resource("generation_config.json", Json{{"eos_token_id", {259, 260}}}.dump());
        resource("chat_template.jinja", "a user-provided template, preserved as data");
        file.root["files"] =
            Json::array({{{"path", nullptr}, {"payload_bytes", file.payload.size()}}});
    }
};

std::shared_ptr<const gl::ModelDefinition> read(ModelFixture& fixture, LoadOptions options = {}) {
    fixture.file.write();
    artifact::Reader reader(fixture.file.entry);
    return gl::read_definition(reader, options);
}

void binds_and_resolves() {
    ModelFixture fixture;
    const auto definition = read(fixture);
    const auto& config    = definition->config().text;
    const auto& weights   = definition->weights().text;
    require(config.sliding_layers == 1 && config.full_layers == 1 && weights.layers.size() == 2,
            "layer structure mismatch");
    require(definition->parameter(weights.token_embedding).shape[0] == kUnpadded &&
                definition->parameter(weights.output_head).shape[0] == kHeadRows,
            "embedding/head rows do not follow unpadded_vocab_size/vocab_size");
    require(definition->parameter(weights.embed_norm).shape[0] == kHidden &&
                definition->parameter(weights.layers[1].post_feedforward_norm).shape[0] == kHidden,
            "norm shapes mismatch");
    const auto& attention = weights.layers[1].attention;
    require(definition->parameter(attention.query).shape[0] == kQ &&
                definition->parameter(attention.gate).shape[0] == kQ &&
                definition->parameter(attention.key).shape[0] == kKV &&
                definition->parameter(attention.query_norm).shape[0] == kHeadDim,
            "attention shapes mismatch");
    require(definition->resources().text.public_token_count == 269, "tokenizer domain mismatch");
    artifact::Reader reader(fixture.file.entry);
    const auto resolved = gl::resolve_load(reader, definition, Device::cuda(0));
    require(resolved.materialization().device_capacity_bytes > 0, "empty materialization plan");
}

void rejects_bad_artifacts() {
    {
        ModelFixture fixture;
        fixture.file.root["bindings"].erase("text/embed_norm");
        rejects([&] { (void)read(fixture); }, "missing embed_norm was accepted");
    }
    {
        ModelFixture fixture;
        fixture.file.root["bindings"].erase("text/layers/1/pre_feedforward_norm");
        rejects([&] { (void)read(fixture); }, "missing pre_feedforward_norm was accepted");
    }
    {
        // An unpadded head does not match the padded vocab_size row count.
        ModelFixture fixture;
        fixture.file.root["components"]["text"]["config"]["vocab_size"] = 512;
        rejects([&] { (void)read(fixture); }, "head with the wrong row count was accepted");
    }
    {
        ModelFixture fixture;
        fixture.file.root["components"]["text"]["config"]["unpadded_vocab_size"] = 273;
        rejects([&] { (void)read(fixture); }, "embedding with the wrong row count was accepted");
    }
    {
        // GDN-style weights are not part of this family.
        ModelFixture fixture;
        fixture.parameter("text/layers/0/linear_attention/in_proj", {kHidden, kHidden});
        rejects<std::exception>([&] { (void)read(fixture); }, "unknown binding was accepted");
    }
}

} // namespace

int main() {
    try {
        binds_and_resolves();
        rejects_bad_artifacts();
        std::cout << "glimmer binding and load-plan checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
