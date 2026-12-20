#include "models/glimmer/execution/text.h"

#include "core/nvtx.h"
#include "core/transfer.h"
#include "models/glimmer/execution/attention.h"
#include "models/glimmer/execution/debug_dump.h"
#include "models/glimmer/execution/dense_mlp.h"
#include "models/glimmer/execution/workspace.h"
#include "ninfer/ops/cyclic_kv_append.h"
#include "ninfer/ops/glimmer_sliding_prefill.h"
#include "ninfer/ops/rope.h"
#include "ninfer/ops/scalar.h"
#include "ninfer/ops/sliding_window_attention.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/indexing.h"
#include "ninfer/ops/glimmer_decode_linear.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/residual_add.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/sigmoid_mul.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <span>
#include <cmath>
#include <exception>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::models::glimmer::execution {
namespace {

// Largest query width of the causal sliding-window attention op.
constexpr std::int32_t kSlidingChunk = 16;

void require_shape(const Tensor& value, DType dtype, std::initializer_list<std::int32_t> shape,
                   const char* name) {
    bool matches     = value.dtype == dtype && value.data && value.is_contiguous();
    std::size_t axis = 0;
    for (const auto extent : shape) matches &= value.ne[axis++] == extent;
    for (; axis < 4; ++axis) matches &= value.ne[axis] == 1;
    if (!matches) throw std::invalid_argument(std::string(name) + " has invalid shape or layout");
}

// NINFER_GLIMMER_SWA_SUBCHUNK=1 restores the per-segment sub-chunk-of-16 prefill of the sliding
// layers (the T<=16 decode op), kept as a reference for A/B checks.
bool subchunk_prefill() {
    static const bool enabled = [] {
        const char* value = std::getenv("NINFER_GLIMMER_SWA_SUBCHUNK");
        return value && *value && *value != '0';
    }();
    return enabled;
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
    if (inputs_.input_embeddings) {
        // Supplied embeddings must already carry embed_norm.
        const auto& embedding = *inputs_.input_embeddings;
        copy_bytes_async({residual_.data, residual_.bytes(), residual_.device},
                         {embedding.data, embedding.bytes(), embedding.device}, view_.execution);
    } else {
        // x = RMSNorm_direct(c * embedding[id], eps) with c = token_embedding_multiplier and an
        // all-ones gain. RMSNorm is scale invariant up to eps: RMSNorm_eps(c*e) = RMSNorm_{eps/c^2}(e)
        // exactly, so the multiplier is applied by dividing eps by c^2 (no scalar-multiply op and
        // no extra rounding of the BF16-exact table rows).
        auto scope = view_.workspace.scope();
        Tensor raw = view_.workspace.alloc(DType::BF16, {residual_.ne[0], residual_.ne[1]});
        ops::embedding(inputs_.ids.view({residual_.ne[1]}), view_.parameters.text.token_embedding,
                       raw, view_.execution);
        const double c   = cfg.token_embedding_multiplier;
        const auto eps   = static_cast<float>(double(cfg.rms_norm_eps) / (c * c));
        ops::rmsnorm(raw, view_.parameters.text.embed_norm, eps, /*unit_offset=*/false, residual_,
                     view_.execution);
    }
    // Vision rows are already perception-normalized: they replace placeholder rows unscaled.
    if (inputs_.visual)
        for (const auto& slice : inputs_.visual->slices)
            if (slice.features.numel() != 0)
                ops::scatter(slice.features, slice.columns, residual_, view_.execution);
    if (debug::embed_dump_enabled() && is_sequence(update_))
        debug::dump_embeddings(residual_, inputs_.cache_positions.view({residual_.ne[1]}),
                               view_.execution);
    if (debug::enabled() && is_sequence(update_))
        debug::capture("embed_out", residual_, inputs_.cache_positions.view({residual_.ne[1]}),
                       view_.execution);
}

bool TextRun::dumping(std::uint32_t layer) const {
    return layer < debug::kBranchLayers && debug::enabled() && is_sequence(update_);
}

void TextRun::dump(const char* name, const Tensor& value, std::uint32_t layer, float scale) {
    if (!dumping(layer)) return;
    const auto tokens = residual_.ne[1];
    const auto label  = "L" + std::to_string(layer) + "." + name;
    debug::capture(label.c_str(), value.view({static_cast<std::int32_t>(value.numel() / tokens),
                                              tokens}),
                   inputs_.cache_positions.view({tokens}), view_.execution, scale);
}

// input_norm -> q/k/gate/v projections (unfused) -> weightless per-head q/k RMSNorm.
TextRun::Projected TextRun::project_attention(const BlockParameters& block, std::uint32_t layer,
                                              const SwaVerifyRecords::Layer* record) {
    auto& work        = view_.workspace;
    const auto cuda   = view_.execution;
    const auto& cfg   = view_.parameters.profile->config.text;
    const auto& attn  = cfg.attention;
    const auto& p     = block.attention;
    const auto tokens = residual_.ne[1];
    const auto dim    = dimension(attn.head_dim);
    const auto heads  = dimension(attn.num_attention_heads);
    const auto kv     = dimension(attn.num_key_value_heads);

    const auto projection = workspace::text_attention_projection(work, cfg, tokens);
    Tensor normalized     = projection.hidden;
    ops::rmsnorm(residual_, block.input_norm, cfg.rms_norm_eps, true, normalized, cuda);
    dump("input_ln", normalized, layer);
    Tensor query = projection.query;
    Tensor gate  = projection.gate;
    Tensor key   = projection.key;
    Tensor value = record ? record->values.view({dim * kv, tokens}) : projection.value;
    const Weight* const weights[]     = {&p.query.weight, &p.key.weight, &p.gate.weight,
                                         &p.value.weight};
    const ops::LinearPolicy policies[] = {p.query.policy, p.key.policy, p.gate.policy,
                                          p.value.policy};
    Tensor* const outputs[]            = {&query, &key, &gate, &value};
    // 3..16 columns: the four projections in one launch (bit-identical to the separate calls).
    if (!ops::glimmer_attention_projection(normalized, weights, policies, outputs, cuda)) {
        for (auto [weight, out] : {std::pair{&p.query, &query}, std::pair{&p.key, &key},
                                   std::pair{&p.gate, &gate}, std::pair{&p.value, &value}}) {
            auto call = work.scope();
            ops::linear(normalized, weight->weight, *out, weight->policy, work, cuda);
        }
    }
    const auto results = workspace::text_attention_results(work, cfg, tokens);
    Projected out{results.normalized_query.view({dim, heads, tokens}),
                  results.normalized_key.view({dim, kv, tokens}), value.view({dim, kv, tokens}),
                  gate.view({dim, heads, tokens}), results.attention.view({dim, heads, tokens})};
    // Weightless per-head norms: all-ones direct gain. qk_scale_factor is in the softmax scale.
    ops::rmsnorm(query.view({dim, heads, tokens}), p.query_norm, cfg.rms_norm_eps, false,
                 out.query, cuda);
    if (record) out.key = record->keys.view({dim, kv, tokens});
    ops::rmsnorm(key.view({dim, kv, tokens}), p.key_norm, cfg.rms_norm_eps, false, out.key, cuda);
    dump("q_normed", out.query, layer, cfg.qk_scale_factor);
    dump("k_normed", out.key, layer);
    dump("v", out.value, layer);
    return out;
}

// gate * attention -> o_proj -> post_attention_norm -> residual add.
void TextRun::attention_tail(const BlockParameters& block, std::uint32_t layer, Projected& t) {
    auto& work        = view_.workspace;
    const auto cuda   = view_.execution;
    const auto& cfg   = view_.parameters.profile->config.text;
    const auto tokens = residual_.ne[1];
    dump("attn_ctx", t.attention, layer);
    ops::sigmoid_mul(t.gate, t.attention, cuda);
    dump("attn_gated", t.attention, layer);
    const auto branch = workspace::sandwich_branch(work, cfg, tokens);
    Tensor delta      = branch.delta;
    {
        auto call = work.scope();
        ops::linear(t.attention.view({dimension(cfg.attention.query_width()), tokens}),
                    block.attention.output.weight, delta, block.attention.output.policy, work,
                    cuda);
    }
    Tensor post = branch.normalized;
    ops::rmsnorm(delta, block.post_attention_norm, cfg.post_norm_eps, true, post, cuda);
    dump("attn_out_pre", delta, layer);
    dump("attn_out_post", post, layer);
    ops::residual_add(post, residual_, cuda);
    dump("resid_mid", residual_, layer);
}

// Full-attention (NoPE, paged KV) layer.
void TextRun::attention(const BlockParameters& block, std::uint32_t layer,
                        std::uint32_t compact_layer, const CausalAttentionSubmit& submit) {
    auto& work       = view_.workspace;
    const auto cuda  = view_.execution;
    const auto& cfg  = view_.parameters.profile->config.text;
    const auto& attn = cfg.attention;
    if (cfg.layer_uses_rope[layer])
        throw std::logic_error("glimmer: RoPE on a full-attention layer is not supported");
    auto t            = project_attention(block, layer);
    const auto tokens = residual_.ne[1];
    const auto dim    = dimension(attn.head_dim);
    const auto heads  = dimension(attn.num_attention_heads);
    const auto kv     = dimension(attn.num_key_value_heads);
    if (const auto* packed = std::get_if<PackedPrefillUpdate>(&update_)) {
        const auto scale =
            static_cast<float>(double(cfg.qk_scale_factor) / std::sqrt(double(attn.head_dim)));
        ops::causal_softmax_attention(
            t.query, t.key, t.value, packed->ragged, inputs_.cache_positions.view({tokens}),
            inputs_.kv_table_rows, {dim, heads, kv}, scale,
            view_.cache.batch_layer_view(compact_layer), bucket_, work, t.attention, cuda);
    } else {
        const auto projection = workspace::TextAttentionProjectionRoots{
            {}, {}, {}, {}, t.value.view({dim * kv, tokens})};
        const auto results = workspace::TextAttentionResultRoots{
            t.query.view({dim * heads, tokens}), t.key.view({dim * kv, tokens}),
            t.attention.view({dim * heads, tokens})};
        auto readout = attention_readout(view_, inputs_, compact_layer, projection, results);
        if (submit)
            readout.submit(work, cuda, submit);
        else
            readout.execute(bucket_, work, cuda);
    }
    attention_tail(block, layer, t);
}

// One causal sliding-window attention call (T <= 16) followed by the commit of its columns to the
// cyclic KV. The commit comes after the attention: a committed column overwrites slot p mod W,
// which still holds a key visible to earlier queries of the same call.
void TextRun::sliding_window(const Tensor& q, const Tensor& k, const Tensor& v,
                             const Tensor& positions, const Tensor& valid, const Tensor& offsets,
                             std::uint32_t compact_layer, Tensor& out) {
    const auto& cfg  = view_.parameters.profile->config.text;
    const auto& attn = cfg.attention;
    const ops::AttentionHeadGeometry geometry{dimension(attn.head_dim),
                                              dimension(attn.num_attention_heads),
                                              dimension(attn.num_key_value_heads)};
    const auto scale =
        static_cast<float>(double(cfg.qk_scale_factor) / std::sqrt(double(attn.head_dim)));
    auto cache = view_.states.sliding_layer(compact_layer, offsets);
    {
        auto call = view_.workspace.scope();
        ops::causal_sliding_window_attention(q, k, v, positions, valid, geometry,
                                             cfg.sliding_window, scale, cache, sliding_bucket(),
                                             view_.workspace, out, view_.execution);
    }
    ops::cyclic_kv_append_prefix_hkv2(k, v, positions, valid, cache, view_.execution);
}

// Sliding-window (RoPE, cyclic KV in the StateImage) layer.
void TextRun::sliding_attention(const BlockParameters& block, std::uint32_t layer,
                                std::uint32_t compact_layer) {
    const auto cuda  = view_.execution;
    const auto& cfg  = view_.parameters.profile->config.text;
    const auto& attn = cfg.attention;
    const auto* replay = std::get_if<ReplayRecords>(&update_);
    std::optional<SwaVerifyRecords::Layer> record;
    if (replay) {
        if (replay->records.width() != inputs_.ids.ne[0])
            throw std::invalid_argument("glimmer sliding verify records do not match the width");
        record = replay->records.layer(compact_layer, inputs_.ids.ne[1]);
    }
    auto t            = project_attention(block, layer, record ? &*record : nullptr);
    const auto tokens = residual_.ne[1];
    const auto dim    = dimension(attn.head_dim);
    const auto heads  = dimension(attn.num_attention_heads);
    const auto kv     = dimension(attn.num_key_value_heads);
    const auto flat_positions = inputs_.cache_positions.view({tokens});
    if (cfg.layer_uses_rope[layer])
        ops::rope(flat_positions, dim, cfg.rope_theta, t.query, t.key, cuda);
    dump("q_rope", t.query, layer, cfg.qk_scale_factor);
    dump("k_rope", t.key, layer);

    if (replay) {
        // Verify: the destination cyclic KV is read-only context; the round's K/V stays in the
        // record (already written by the projection) until the commit folds the accepted prefix.
        const auto width = inputs_.ids.ne[0], batch = inputs_.ids.ne[1];
        if (!inputs_.valid_columns.data)
            throw std::invalid_argument("glimmer sliding verify requires valid columns");
        const ops::AttentionHeadGeometry geometry{dim, heads, kv};
        const auto scale = static_cast<float>(double(cfg.qk_scale_factor) /
                                              std::sqrt(double(attn.head_dim)));
        const auto cache =
            view_.states.sliding_layer(compact_layer, inputs_.state_destination_offsets);
        Tensor out = t.attention.view({dim, heads, width, batch});
        {
            auto call = view_.workspace.scope();
            ops::causal_sliding_window_attention(
                t.query.view({dim, heads, width, batch}), record->keys, record->values,
                inputs_.cache_positions, inputs_.valid_columns, geometry, cfg.sliding_window,
                scale, cache, sliding_bucket(), view_.workspace, out, cuda);
        }
    } else if (std::holds_alternative<StepUpdate>(update_)) {
        const auto batch = inputs_.ids.ne[1];
        if (!inputs_.valid_columns.data)
            throw std::invalid_argument("glimmer sliding step requires valid columns");
        Tensor out = t.attention.view({dim, heads, 1, batch});
        sliding_window(t.query.view({dim, heads, 1, batch}), t.key.view({dim, kv, 1, batch}),
                       t.value.view({dim, kv, 1, batch}), inputs_.cache_positions,
                       inputs_.valid_columns, inputs_.state_destination_offsets, compact_layer,
                       out);
    } else {
        // One sequence (SequenceUpdate) or the segments of a packed prefill.
        std::vector<std::pair<std::int32_t, std::int32_t>> segments;
        const auto* packed = std::get_if<PackedPrefillUpdate>(&update_);
        if (packed) {
            for (std::int32_t s = 0; s < packed->ragged.num_seqs(); ++s)
                segments.emplace_back(packed->ragged.segment_begin(s),
                                      packed->ragged.segment_length(s));
        } else {
            if (inputs_.valid_columns.data && inputs_.active_tokens &&
                inputs_.active_tokens != static_cast<std::uint32_t>(tokens))
                throw std::invalid_argument("glimmer sliding sequence requires all columns valid");
            segments.emplace_back(0, tokens);
        }
        if (!subchunk_prefill()) {
            // All segments in one ragged launch (any length), then the window-tail commit.
            auto scope = view_.workspace.scope();
            const auto offsets =
                inputs_.state_destination_offsets.slice(0, 0, std::int32_t(segments.size()));
            auto cache = view_.states.sliding_layer(compact_layer, offsets);
            Tensor cu_device;
            std::array<std::int32_t, 2> single{0, tokens};
            std::span<const std::int32_t> cu_host;
            if (packed) {
                cu_device = packed->ragged.cu_seqlens;
                cu_host   = packed->ragged.host_cu_seqlens;
            } else {
                cu_device   = view_.workspace.alloc(DType::I32, {2});
                Tensor head = cu_device.slice(0, 0, 1), tail = cu_device.slice(0, 1, 1);
                ops::set_i32_scalar(head, 0, cuda);
                ops::set_i32_scalar(tail, tokens, cuda);
                cu_host = single;
            }
            const auto scale = static_cast<float>(double(cfg.qk_scale_factor) /
                                                  std::sqrt(double(attn.head_dim)));
            ops::ragged_sliding_window_prefill_hkv2(t.query, t.key, t.value, flat_positions,
                                                    cu_device, cu_host, scale, cache,
                                                    view_.workspace, t.attention, cuda);
            attention_tail(block, layer, t);
            return;
        }
        // Reference path (NINFER_GLIMMER_SWA_SUBCHUNK=1): per segment, sub-chunks of 16.
        auto scope   = view_.workspace.scope();
        Tensor valid = view_.workspace.alloc(DType::I32, {1});
        std::int32_t current = -1;
        for (std::size_t s = 0; s < segments.size(); ++s) {
            const auto [begin, length] = segments[s];
            const auto offsets = inputs_.state_destination_offsets.slice(0, std::int32_t(s), 1);
            for (std::int32_t at = 0; at < length; at += kSlidingChunk) {
                const auto width = std::min(kSlidingChunk, length - at);
                const auto first = begin + at;
                if (width != current) {
                    ops::set_i32_scalar(valid, width, cuda);
                    current = width;
                }
                Tensor out = t.attention.slice(2, first, width).view({dim, heads, width, 1});
                sliding_window(t.query.slice(2, first, width).view({dim, heads, width, 1}),
                               t.key.slice(2, first, width).view({dim, kv, width, 1}),
                               t.value.slice(2, first, width).view({dim, kv, width, 1}),
                               flat_positions.slice(0, first, width).view({width, 1}), valid,
                               offsets, compact_layer, out);
            }
        }
    }
    attention_tail(block, layer, t);
}

void TextRun::mixer(std::uint32_t layer, const CausalAttentionSubmit& submit) {
    const auto& config  = view_.parameters.profile->config.text;
    const auto& block   = view_.parameters.text.layers.at(layer);
    const bool sequence = is_sequence(update_);
    nvtx::ScopedRange range(sequence ? nvtx::Name::PrefillAttention : nvtx::Name::VerifyAttention,
                            nvtx::Category::Attention, layer);
    auto scope = view_.workspace.scope();
    if (config.layer_types[layer] == AttentionKind::Sliding) {
        if (submit)
            throw std::invalid_argument("glimmer sliding layers have no bucketed readout");
        sliding_attention(block, layer, config.compact_layer_indices[layer]);
        return;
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
    dump("pre_ff_norm", h, layer);
    BranchObserver observe;
    if (dumping(layer))
        observe = [this, layer](const char* name, const Tensor& value) {
            dump(name, value, layer);
        };
    dense_mlp(h, block.ffn, block.post_feedforward_norm, config.post_norm_eps, residual_,
              view_.workspace, view_.execution, observe);
    if (debug::enabled() && is_sequence(update_)) {
        const auto label = "resid." + std::to_string(layer);
        debug::capture(label.c_str(), residual_, inputs_.cache_positions.view({residual_.ne[1]}),
                       view_.execution);
    }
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
    if (debug::enabled() && is_sequence(update_))
        debug::capture("final_norm", hidden, inputs_.cache_positions.view({residual_.ne[1]}),
                       view_.execution);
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
