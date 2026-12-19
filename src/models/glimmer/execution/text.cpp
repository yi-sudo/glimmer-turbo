#include "models/glimmer/execution/text.h"

#include "core/nvtx.h"
#include "core/transfer.h"
#include "models/glimmer/execution/attention.h"
#include "models/glimmer/execution/dense_mlp.h"
#include "models/glimmer/execution/workspace.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/indexing.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/residual_add.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/sigmoid_mul.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::models::glimmer::execution {
namespace {

void require_shape(const Tensor& value, DType dtype, std::initializer_list<std::int32_t> shape,
                   const char* name) {
    bool matches     = value.dtype == dtype && value.data && value.is_contiguous();
    std::size_t axis = 0;
    for (const auto extent : shape) matches &= value.ne[axis++] == extent;
    for (; axis < 4; ++axis) matches &= value.ne[axis] == 1;
    if (!matches) throw std::invalid_argument(std::string(name) + " has invalid shape or layout");
}

bool is_sequence(const TextStateUpdate& update) {
    return std::holds_alternative<SequenceUpdate>(update) ||
           std::holds_alternative<PackedPrefillUpdate>(update);
}

CausalAttentionReadout attention_readout(const TextExecutionView& view, const TextInputs& inputs,
                                         std::uint32_t compact_layer,
                                         const workspace::TextAttentionProjectionRoots& projection,
                                         const workspace::TextAttentionResultRoots& results) {
    const auto& cfg  = view.parameters.profile->config.text;
    const auto& attn = cfg.attention;
    const auto width = inputs.ids.ne[0], batch = inputs.ids.ne[1];
    const auto dim   = dimension(attn.head_dim);
    const auto heads = dimension(attn.num_attention_heads);
    const auto kv    = dimension(attn.num_key_value_heads);
    return {results.normalized_query.view({dim, heads, width, batch}),
            results.normalized_key.view({dim, kv, width, batch}),
            projection.value.view({dim, kv, width, batch}),
            inputs.cache_positions,
            inputs.valid_columns,
            inputs.kv_table_rows,
            results.attention.view({dim, heads, width, batch}),
            view.cache.batch_layer_view(compact_layer),
            {dim, heads, kv},
            // q is scaled by qk_scale_factor after its norm; fold it into the softmax scale.
            static_cast<float>(double(cfg.qk_scale_factor) / std::sqrt(double(attn.head_dim))),
            {}};
}

} // namespace

TextRun::TextRun(TextExecutionView execution, TextInputs inputs, TextStateUpdate update,
                 ops::ContextBucket bucket, Tensor hidden, const DFlashFeatureSink* features)
    : view_(execution), inputs_(std::move(inputs)), update_(update), bucket_(bucket),
      hidden_(hidden), traversal_scope_(view_.workspace.scope()) {
    const auto& config = view_.parameters.profile->config.text;
    const auto width   = inputs_.ids.ne[0];
    const auto batch   = inputs_.ids.ne[1];
    if (width <= 0 || batch <= 0 ||
        std::int64_t(width) * batch > std::numeric_limits<std::int32_t>::max())
        throw std::invalid_argument("Main input extent must fit positive int32");
    const auto columns  = width * batch;
    const auto channels = dimension(config.hidden_size);
    require_shape(inputs_.ids, DType::I32, {width, batch}, "Main IDs");
    require_shape(inputs_.cache_positions, DType::I32, {width, batch}, "Main cache positions");
    if (inputs_.rope_positions.ne[1] != 1 && inputs_.rope_positions.ne[1] != 3)
        throw std::invalid_argument("Main RoPE positions require one or three axes");
    require_shape(inputs_.rope_positions, DType::I32, {columns, inputs_.rope_positions.ne[1]},
                  "Main RoPE positions");
    const auto* packed = std::get_if<PackedPrefillUpdate>(&update_);
    if (packed &&
        (batch != 1 || packed->ragged.total_tokens() != columns || inputs_.valid_columns.data))
        throw std::invalid_argument("Main packed prefill has invalid token geometry");
    const auto state_rows = packed ? packed->ragged.num_seqs() : batch;
    require_shape(inputs_.kv_table_rows, DType::I32, {state_rows}, "Main KV table rows");
    if (inputs_.valid_columns.data)
        require_shape(inputs_.valid_columns, DType::I32, {batch}, "Main valid columns");
    require_shape(hidden_, DType::BF16, {channels, width, batch}, "Main hidden output");
    if (inputs_.input_embeddings)
        require_shape(*inputs_.input_embeddings, DType::BF16, {channels, width, batch},
                      "Main input embeddings");
    if (const auto* sequence = std::get_if<SequenceUpdate>(&update_)) {
        if (batch != 1) throw std::invalid_argument("SequenceUpdate requires one sequence");
        if (sequence->source_offset < 0 || sequence->destination_offset < 0)
            throw std::invalid_argument("Main sequence State offsets are invalid");
    } else {
        require_shape(inputs_.state_source_offsets, DType::I64, {state_rows},
                      "Main source State offsets");
        if (packed)
            require_shape(inputs_.state_destination_offsets, DType::I64, {state_rows},
                          "Main destination State offsets");
        if (std::holds_alternative<StepUpdate>(update_)) {
            if (width != 1) throw std::invalid_argument("StepUpdate requires one token per row");
            require_shape(inputs_.state_destination_offsets, DType::I64, {batch},
                          "Main destination State offsets");
        }
    }
    if (features) {
        const auto element_bytes = static_cast<std::int64_t>(dtype_size(DType::BF16));
        if (features->layers.empty() || !features->features.data ||
            features->features.dtype != DType::BF16 ||
            features->features.ne[0] !=
                std::int64_t(channels) * static_cast<std::int64_t>(features->layers.size()) ||
            features->features.nb[0] != element_bytes ||
            features->features.nb[1] < std::int64_t(features->features.ne[0]) * element_bytes)
            throw std::invalid_argument("Main feature sink has invalid geometry");
        if (features->residency_slots.data) {
            require_shape(features->residency_slots, DType::I32, {batch},
                          "Main feature residency slots");
            require_shape(inputs_.valid_columns, DType::I32, {batch}, "Main feature valid columns");
            if (features->features.ne[1] != width || features->features.ne[3] != 1)
                throw std::invalid_argument("Main feature sink has invalid sequence width");
        } else {
            if (features->features.ne[1] < columns || features->features.ne[2] != 1 ||
                features->features.ne[3] != 1)
                throw std::invalid_argument("Main compact feature sink has invalid capacity");
            if (features->positions.data &&
                (features->positions.dtype != DType::I32 || features->positions.numel() < columns ||
                 !features->positions.is_contiguous()))
                throw std::invalid_argument("Main feature position sink has invalid capacity");
        }
        for (const auto layer : features->layers)
            if (layer >= view_.parameters.text.layers.size())
                throw std::invalid_argument("Main feature layer is outside the model");
        features_ = *features;
    }
    residual_ = view_.workspace.alloc(DType::BF16, {channels, columns});
}

TextRun::~TextRun() {
    if (stage_ == Stage::Layer) {
        try {
            cancel();
        } catch (...) { std::terminate(); }
    }
}

void TextRun::bind_attention_readout(std::uint32_t layer, const CausalAttentionSubmit& submit) {
    const auto& cfg = view_.parameters.profile->config.text;
    if (cfg.layer_types.at(layer) != AttentionKind::Full)
        throw std::invalid_argument("Main attention readouts exist for full-attention layers only");
    auto& work            = view_.workspace;
    auto scope            = work.scope();
    const auto projection = workspace::text_attention_projection(work, cfg, residual_.ne[1]);
    const auto results    = workspace::text_attention_results(work, cfg, residual_.ne[1]);
    auto readout =
        attention_readout(view_, inputs_, cfg.compact_layer_indices[layer], projection, results);
    readout.submit(work, view_.execution, submit);
}

void TextRun::prefix() {
    const auto& cfg = view_.parameters.profile->config.text;
    if (cfg.token_embedding_multiplier != 1.0F) {
        // GLIMMER-TODO(M1b): multiply gathered rows by token_embedding_multiplier before embed_norm
        throw std::logic_error("glimmer: token_embedding_multiplier not implemented");
    }
    if (inputs_.input_embeddings) {
        // Vision is deferred; supplied embeddings must already carry embed_norm.
        const auto& embedding = *inputs_.input_embeddings;
        copy_bytes_async({residual_.data, residual_.bytes(), residual_.device},
                         {embedding.data, embedding.bytes(), embedding.device}, view_.execution);
    } else {
        // x = RMSNorm_direct(embedding[id]); the weight (all ones) is the weightless-norm stand-in.
        auto scope = view_.workspace.scope();
        Tensor raw = view_.workspace.alloc(DType::BF16, {residual_.ne[0], residual_.ne[1]});
        ops::embedding(inputs_.ids.view({residual_.ne[1]}), view_.parameters.text.token_embedding,
                       raw, view_.execution);
        ops::rmsnorm(raw, view_.parameters.text.embed_norm, cfg.rms_norm_eps,
                     /*unit_offset=*/false, residual_, view_.execution);
    }
}

// Full-attention (NoPE, paged KV) layer: residual += post_attention_norm(o_proj(gate * attn)).
void TextRun::attention(const BlockParameters& block, std::uint32_t layer,
                        std::uint32_t compact_layer, const CausalAttentionSubmit& submit) {
    auto& work        = view_.workspace;
    const auto cuda   = view_.execution;
    const auto& cfg   = view_.parameters.profile->config.text;
    const auto& attn  = cfg.attention;
    const auto& p     = block.attention;
    const auto tokens = residual_.ne[1];
    const auto dim    = dimension(attn.head_dim);
    const auto heads  = dimension(attn.num_attention_heads);
    const auto kv     = dimension(attn.num_key_value_heads);
    if (cfg.layer_uses_rope[layer]) {
        // GLIMMER-TODO(M1b): RoPE on a paged full-attention layer (the checkpoint has none).
        throw std::logic_error("glimmer: RoPE on a full-attention layer not implemented");
    }

    const auto projection = workspace::text_attention_projection(work, cfg, tokens);
    Tensor normalized     = projection.hidden;
    ops::rmsnorm(residual_, block.input_norm, cfg.rms_norm_eps, true, normalized, cuda);
    Tensor query = projection.query;
    Tensor gate  = projection.gate;
    Tensor key   = projection.key;
    Tensor value = projection.value;
    attention_projection(normalized, p, query, gate, key, value, work, cuda);
    query = query.view({dim, heads, tokens});
    gate  = gate.view({dim, heads, tokens});
    key   = key.view({dim, kv, tokens});

    const auto results = workspace::text_attention_results(work, cfg, tokens);
    Tensor q           = results.normalized_query.view({dim, heads, tokens});
    Tensor k           = results.normalized_key.view({dim, kv, tokens});
    Tensor a           = results.attention.view({dim, heads, tokens});
    // Weightless per-head norms: all-ones direct gain. The qk_scale_factor is in the softmax scale.
    ops::rmsnorm(query, p.query_norm, cfg.rms_norm_eps, false, q, cuda);
    ops::rmsnorm(key, p.key_norm, cfg.rms_norm_eps, false, k, cuda);
    if (const auto* packed = std::get_if<PackedPrefillUpdate>(&update_)) {
        const auto scale =
            static_cast<float>(double(cfg.qk_scale_factor) / std::sqrt(double(attn.head_dim)));
        ops::causal_softmax_attention(
            q, k, value.view({dim, kv, tokens}), packed->ragged,
            inputs_.cache_positions.view({tokens}), inputs_.kv_table_rows, {dim, heads, kv}, scale,
            view_.cache.batch_layer_view(compact_layer), bucket_, work, a, cuda);
    } else {
        auto readout = attention_readout(view_, inputs_, compact_layer, projection, results);
        if (submit)
            readout.submit(work, cuda, submit);
        else
            readout.execute(bucket_, work, cuda);
    }
    ops::sigmoid_mul(gate, a, cuda);
    const auto branch = workspace::sandwich_branch(work, cfg, tokens);
    Tensor delta      = branch.delta;
    {
        auto call = work.scope();
        ops::linear(a.view({dimension(attn.query_width()), tokens}), p.output.weight, delta,
                    p.output.policy, work, cuda);
    }
    Tensor post = branch.normalized;
    ops::rmsnorm(delta, block.post_attention_norm, cfg.post_norm_eps, true, post, cuda);
    ops::residual_add(post, residual_, cuda);
}

void TextRun::mixer(std::uint32_t layer, const CausalAttentionSubmit& submit) {
    const auto& config  = view_.parameters.profile->config.text;
    const auto& block   = view_.parameters.text.layers.at(layer);
    const bool sequence = is_sequence(update_);
    nvtx::ScopedRange range(sequence ? nvtx::Name::PrefillAttention : nvtx::Name::VerifyAttention,
                            nvtx::Category::Attention, layer);
    auto scope = view_.workspace.scope();
    if (config.layer_types[layer] == AttentionKind::Sliding) {
        // GLIMMER-TODO(M1b): sliding-window attention branch (Sequence/Packed: chunk attention over
        // cyclic + chunk K/V and per-segment commit of the last W columns; Step: direct cyclic
        // write; Verify: write SwaVerifyRecords, cyclic untouched). RoPE applies here only.
        throw std::logic_error("glimmer: sliding-window attention not implemented");
    }
    attention(block, layer, config.compact_layer_indices[layer], submit);
}

// Dense SwiGLU branch: residual += post_feedforward_norm(down(swiglu(pre_feedforward_norm(x)))).
void TextRun::post_mixer(std::uint32_t layer) {
    const auto& config = view_.parameters.profile->config.text;
    const auto& block  = view_.parameters.text.layers.at(layer);
    nvtx::ScopedRange range(is_sequence(update_) ? nvtx::Name::PrefillPostMixer
                                                 : nvtx::Name::VerifyPostMixer,
                            nvtx::Category::PostMixer, layer);
    auto scope = view_.workspace.scope();
    Tensor h   = workspace::post_mixer_hidden(view_.workspace, config, residual_.ne[1]);
    ops::rmsnorm(residual_, block.pre_feedforward_norm, config.rms_norm_eps, true, h,
                 view_.execution);
    dense_mlp(h, block.ffn, block.post_feedforward_norm, config.post_norm_eps, residual_,
              view_.workspace, view_.execution);
}

void TextRun::capture_features(std::uint32_t layer) {
    if (!features_) return;
    const auto found = std::find(features_->layers.begin(), features_->layers.end(), layer);
    if (found == features_->layers.end()) return;
    const auto feature = static_cast<std::int32_t>(found - features_->layers.begin());
    Tensor target      = features_->features.slice(0, feature * residual_.ne[0], residual_.ne[0]);
    if (features_->residency_slots.data) {
        Tensor source = residual_.view({residual_.ne[0], inputs_.ids.ne[0], inputs_.ids.ne[1]});
        ops::scatter_bf16_batch(source, features_->residency_slots, inputs_.valid_columns, target,
                                view_.execution);
    } else {
        const auto bytes  = std::size_t(residual_.ne[0]) * dtype_size(DType::BF16);
        const auto extent = std::size_t(residual_.ne[1] - 1) * target.nb[1] + bytes;
        copy_rows_async({target.data, extent, target.device}, target.nb[1],
                        {residual_.data, residual_.bytes(), residual_.device}, residual_.nb[1],
                        bytes, residual_.ne[1], view_.execution);
    }
}

void TextRun::finish() {
    if (features_ && !features_->residency_slots.data && features_->positions.data) {
        const auto bytes = std::size_t(residual_.ne[1]) * sizeof(std::int32_t);
        copy_bytes_async({features_->positions.data, bytes, features_->positions.device},
                         {inputs_.cache_positions.data, bytes, inputs_.cache_positions.device},
                         view_.execution);
    }
    Tensor hidden          = hidden_.view({residual_.ne[0], residual_.ne[1]});
    const auto& parameters = view_.parameters;
    // The final norm uses the direct gain w (not 1+w).
    ops::rmsnorm(residual_, parameters.text.final_norm,
                 parameters.profile->config.text.rms_norm_eps, false, hidden, view_.execution);
}

bool TextRun::start() {
    if (stage_ != Stage::Idle) throw std::logic_error("Main traversal has already started");
    stage_ = Stage::Layer;
    prefix();
    return poll();
}

void TextRun::complete_layer() {
    capture_features(layer_);
    ++layer_;
    stage_ = Stage::Layer;
}

bool TextRun::poll() {
    if (stage_ == Stage::Done) return true;
    if (stage_ != Stage::Layer) throw std::logic_error("Main traversal is not active");
    const auto& parameters = view_.parameters;
    while (layer_ < parameters.text.layers.size()) {
        mixer(layer_);
        post_mixer(layer_);
        complete_layer();
    }
    finish();
    stage_ = Stage::Done;
    return true;
}

void TextRun::cancel() {
    if (stage_ == Stage::Done || stage_ == Stage::Cancelled) return;
    stage_ = Stage::Cancelled;
}

} // namespace ninfer::models::glimmer::execution
