// Glimmer text/DFlash-2/vision config parsing and architecture routing.
// The configuration mirrors Meta "Muse Glimmer 1.5 30B" (text_config) and its DFlash-2 drafter
// (assistant_config.json), written in the form of notes/artifact-contract.md.
#include "artifact/fixture.h"
#include "artifact/reader.h"
#include "models/glimmer/config.h"
#include "models/registry.h"

#include <cmath>
#include <functional>
#include <iostream>

namespace {

using namespace ninfer;
using namespace ninfer::models;
using namespace ninfer::test::artifact_fixture;
namespace gl = ninfer::models::glimmer;

Json text_config() {
    Json layers = Json::array();
    Json rope   = Json::array();
    for (int i = 0; i < 52; ++i) {
        const bool full = i % 4 == 3;
        layers.push_back(full ? "full_attention" : "sliding_attention");
        rope.push_back(!full);
    }
    return {{"architectures", {"MuseGlimmerForCausalLM"}},
            {"model_type", "muse_glimmer_text"},
            {"hidden_size", 6656},
            {"vocab_size", 202112},
            {"unpadded_vocab_size", 202048},
            {"num_hidden_layers", 52},
            {"max_position_embeddings", 1048576},
            {"tie_word_embeddings", false},
            {"rms_norm_eps", 1e-5},
            {"post_norm_eps", 1e-8},
            {"num_attention_heads", 32},
            {"num_key_value_heads", 2},
            {"head_dim", 128},
            {"intermediate_size", 19968},
            {"sliding_window", 2048},
            {"layer_types", layers},
            {"layer_uses_rope", rope},
            {"rope_parameters", {{"rope_theta", 500000.0}, {"rope_type", "default"}}},
            {"qk_scale_factor", 3.87},
            {"output_multiplier", 0.19611613513818404},
            {"final_logit_softcapping", 20.0},
            // Informational keys the converter may emit; the parser accepts and ignores them.
            {"bos_token_id", 200000},
            {"eos_token_id", {200001, 200008}},
            {"pad_token_id", 200018}};
}

Json dflash2_config() {
    return {{"architectures", {"DFlash2DraftModel"}},
            {"model_type", "qwen3"},
            {"intermediate_size", 19968},
            {"num_attention_heads", 32},
            {"num_key_value_heads", 8},
            {"head_dim", 128},
            {"num_hidden_layers", 5},
            {"max_position_embeddings", 1048576},
            {"rms_norm_eps", 1e-5},
            {"rope_parameters", {{"rope_theta", 500000.0}}},
            {"layer_types",
             {"sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
              "sliding_attention"}},
            {"sliding_window", 2048},
            {"dflash_config",
             {{"block_size", 16},
              {"mask_token_id", 201818},
              {"target_layer_ids", {1, 13, 25, 37, 49}},
              {"conv_kernel_size", 2},
              {"conv_group_size", 16},
              {"selector_rank", 256},
              {"selector_top_k", 16}}}};
}

struct ConfigFixture {
    Fixture file;

    ConfigFixture() {
        file.root["components"] = {{"text", {{"config", text_config()}}},
                                   {"dflash2", {{"config", dflash2_config()}, {"target", "text"}}}};
        write();
    }

    void write() { file.write(); }

    gl::Config parse(LoadOptions options = {}) {
        write();
        artifact::Reader reader(file.entry);
        return gl::parse_config(reader.directory(), options);
    }

    void expect_rejected(const std::function<void(Json&)>& edit, const char* message,
                         LoadOptions options = {}) {
        const auto saved = file.root;
        edit(file.root["components"]["text"]["config"]);
        rejects([&] { (void)parse(options); }, message);
        file.root = saved;
    }
};

void geometry_and_layers() {
    ConfigFixture fixture;
    const auto config = fixture.parse();
    const auto& text  = config.text;
    require(text.architecture == Architecture::Glimmer, "architecture was not Glimmer");
    require(text.hidden_size == 6656 && text.vocab_size == 202112 &&
                text.unpadded_vocab_size == 202048 && text.num_hidden_layers == 52,
            "text geometry mismatch");
    require(text.attention.num_attention_heads == 32 && text.attention.num_key_value_heads == 2 &&
                text.attention.head_dim == 128 && text.attention.query_width() == 4096 &&
                text.attention.key_width() == 256 && text.ffn.intermediate_size == 19968,
            "attention geometry mismatch");
    require(text.sliding_layers == 39 && text.full_layers == 13, "layer kind counts mismatch");
    require(text.layer_types.size() == 52 && text.compact_layer_indices.size() == 52 &&
                text.layer_uses_rope.size() == 52,
            "per-layer vectors are not full length");
    std::uint32_t sliding = 0, full = 0;
    for (std::size_t i = 0; i < 52; ++i) {
        const bool is_full = i % 4 == 3;
        require(text.layer_types[i] ==
                    (is_full ? gl::AttentionKind::Full : gl::AttentionKind::Sliding),
                "layer kind pattern mismatch");
        require(text.compact_layer_indices[i] == (is_full ? full++ : sliding++),
                "compact layer index mismatch");
        require(text.layer_uses_rope[i] == !is_full, "rope flag mismatch (full layers are NoPE)");
    }
    require(sliding == 39 && full == 13, "compact index totals mismatch");
    require(text.sliding_window == 2048 && text.rope_theta == 500000.0F &&
                text.qk_scale_factor == 3.87F && text.rms_norm_eps == 1e-5F &&
                text.post_norm_eps == 1e-8F && text.final_logit_softcapping == 20.0F &&
                std::abs(text.output_multiplier - 0.19611613513818404F) < 1e-7F &&
                text.token_embedding_multiplier == 1.0F && text.output_head_multiplier == 1.0F &&
                !text.tie_word_embeddings,
            "scalar constants mismatch");
    require(!config.draft && !config.vision, "no drafter or vision was requested");
}

void dflash2_branch() {
    ConfigFixture fixture;
    const auto config = fixture.parse({.speculative = SpeculativeBackend::DFlash2});
    require(config.draft.has_value() && config.draft->dflash2.has_value(),
            "DFlash2 branch was not parsed");
    const auto& draft = *config.draft;
    require(draft.num_hidden_layers == 5 && draft.attention.num_key_value_heads == 8 &&
                draft.target_layer_ids == std::vector<std::uint32_t>({1, 13, 25, 37, 49}) &&
                draft.sliding_window.value_or(0) == 2048 &&
                draft.local_layer_count() == 5 && draft.full_layer_count() == 0,
            "DFlash2 geometry mismatch");
    require(draft.dflash2->selector_rank == 256 && draft.dflash2->selector_top_k == 16 &&
                draft.dflash2->conv_kernel_size == 2 && draft.dflash2->conv_group_size == 16,
            "DFlash2 selector/conv constants mismatch");
    // mask_token_id must lie in the unpadded vocabulary (201818 < 202048).
    fixture.file.root["components"]["dflash2"]["config"]["dflash_config"]["mask_token_id"] = 202048;
    rejects([&] { (void)fixture.parse({.speculative = SpeculativeBackend::DFlash2}); },
            "mask token outside the unpadded vocabulary was accepted");
}

// The vision companion config as the v2 converter writes it (notes/vision-contract.md).
Json vision_config() {
    Json layers = Json::array();
    for (int i = 0; i < 50; ++i)
        layers.push_back(i % 4 == 3 || i == 49 ? "full_attention" : "window_attention");
    return {{"num_hidden_layers", 50},
            {"hidden_size", 1536},
            {"num_attention_heads", 16},
            {"intermediate_size", 8960},
            {"patch_size", 14},
            {"patch_temporal", 2},
            {"merge_size", 2},
            {"pos_emb_height", 32},
            {"pos_emb_width", 32},
            {"window_size_pixels", 448},
            {"projector_hidden_size", 4096},
            {"out_hidden_size", 6144},
            {"output_width", 6656},
            {"layer_norm_eps", 1e-5},
            {"rope_parameters", {{"rope_theta", 10000.0}, {"rope_type", "axial"}}},
            {"layer_types", layers},
            {"merger_input_order", "token_major"},
            {"use_ij_pos_encoding", true},
            {"video_compression_ratio", 4}};
}

void vision_branch() {
    ConfigFixture fixture;
    fixture.file.root["components"]["vision"] = {{"config", vision_config()}};
    const auto config = fixture.parse({.vision = true});
    require(config.vision.has_value(), "vision config was not parsed");
    const auto& v = *config.vision;
    std::uint32_t full = 0;
    for (const bool f : v.full_layer) full += f;
    require(v.depth == 50 && v.hidden == 1536 && v.head_dim == 96 && v.text_hidden == 6656 &&
                v.merge_width() == 6144 && v.patch_width() == 1176 && v.window_patches == 32 &&
                v.use_ij_pos_encoding && full == 13 && v.output_norm_epsilon == 1e-5F,
            "vision geometry mismatch");
    require(!fixture.parse().vision, "vision was parsed although not requested");
    const auto saved = fixture.file.root;
    fixture.file.root["components"]["vision"]["config"]["output_width"] = 4096;
    rejects([&] { (void)fixture.parse({.vision = true}); },
            "vision output_width different from the text hidden_size was accepted");
    fixture.file.root = saved;
    fixture.file.root["components"]["vision"]["config"]["merger_input_order"] = "channel_major";
    rejects([&] { (void)fixture.parse({.vision = true}); },
            "channel-major merger columns were accepted");
    fixture.file.root = saved;
    fixture.file.root["components"]["vision"]["config"].erase("use_ij_pos_encoding");
    rejects([&] { (void)fixture.parse({.vision = true}); },
            "missing use_ij_pos_encoding was accepted");
}

void rejections() {
    ConfigFixture fixture;
    rejects([&] { (void)fixture.parse({.speculative = SpeculativeBackend::Mtp}); },
            "MTP was accepted");
    rejects([&] { (void)fixture.parse({.speculative = SpeculativeBackend::DSpark}); },
            "DSpark was accepted");
    rejects([&] { (void)fixture.parse({.vision = true}); },
            "vision without a vision component was accepted");
    fixture.expect_rejected([](Json& c) { c["vocab_size"] = 202048; },
                            "head rows that are not a multiple of 128 were accepted");
    fixture.expect_rejected([](Json& c) { c["unpadded_vocab_size"] = 202113; },
                            "unpadded vocabulary larger than the head was accepted");
    fixture.expect_rejected([](Json& c) { c["padded_vocab_size"] = 202112; },
                            "unknown key padded_vocab_size was accepted");
    fixture.expect_rejected([](Json& c) { c["layer_types"][3] = "linear_attention"; },
                            "unknown layer type was accepted");
    fixture.expect_rejected([](Json& c) { c["layer_uses_rope"].erase(0); },
                            "short layer_uses_rope was accepted");
    fixture.expect_rejected([](Json& c) { c["tie_word_embeddings"] = true; },
                            "tied embeddings were accepted");
    fixture.expect_rejected([](Json& c) { c.erase("qk_scale_factor"); },
                            "missing qk_scale_factor was accepted");
    fixture.expect_rejected([](Json& c) { c["architectures"] = {"Qwen3_5ForCausalLM"}; },
                            "wrong architecture was accepted");
}

void registry() {
    require(resolve_architecture("MuseGlimmerForCausalLM", "muse_glimmer_text") ==
                Architecture::Glimmer,
            "Glimmer architecture did not resolve");
    require(architecture_name(Architecture::Glimmer) == "MuseGlimmerForCausalLM",
            "Glimmer architecture name mismatch");
    rejects<std::exception>(
        [] { (void)resolve_architecture("MuseGlimmerForCausalLM", "qwen3_5_text"); },
        "mismatched Glimmer model_type resolved");
    require(resolve_architecture("Qwen3_5ForCausalLM", "qwen3_5_text") == Architecture::Qwen3_5,
            "existing Qwen3.5 routing changed");
    require(resolve_architecture("Inkling2ForCausalLM", "inkling2_text") == Architecture::Inkling2,
            "existing Inkling2 routing changed");
}

} // namespace

int main() {
    try {
        geometry_and_layers();
        dflash2_branch();
        vision_branch();
        rejections();
        registry();
        std::cout << "glimmer config, DFlash2, vision and registry checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
