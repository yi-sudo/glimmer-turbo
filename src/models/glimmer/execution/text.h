#pragma once

#include "models/common/vision/execution.h"
#include "models/glimmer/execution/attention.h"
#include "models/glimmer/state/decoder_state.h"
#include "models/glimmer/state/state_image.h"
#include "models/glimmer/state/swa_verify.h"

#include <cstdint>
#include <optional>
#include <span>
#include <variant>

namespace ninfer::models::glimmer::execution {

struct TextExecutionView {
    const Parameters& parameters;
    MemoryArena& workspace;
    CudaExecutionView execution;
    // Paged KV of the 13 full-attention layers (compact layer index).
    const PagedKVCache& cache;
    // StateImages: the cyclic KV of the 39 sliding layers lives in each record (compact index).
    const StateImageViews& states;
};

// Contiguous ids/cache_positions I32 [W,B], RoPE positions I32 [W*B] or [W*B,3],
// valid_columns/kv_table_rows I32 [B], and Device State byte offsets I64 [B] (also for
// SequenceUpdate, whose Host offsets equal row 0). The sliding layers read and update their cyclic
// KV in place in the destination record; the session copies the persistent group into a new
// destination before it differs from the source. Embeddings, when supplied, are immutable BF16
// [H,W,B] with visual replacements already applied. `visual` (B=1 sequence chunks only) holds
// final vision rows that replace the normalized token embeddings at chunk-relative columns.
struct TextInputs {
    Tensor ids;
    Tensor cache_positions;
    Tensor rope_positions;
    Tensor valid_columns;
    Tensor kv_table_rows;
    Tensor state_source_offsets;
    Tensor state_destination_offsets;
    std::optional<Tensor> input_embeddings;
    std::uint32_t active_tokens = 0;
    std::optional<models::vision::EmbeddingView> visual;
};

// SequenceUpdate publishes a complete B=1 sequence; its sole valid extent is W. StepUpdate
// publishes one transition per row, all with valid extent one. ReplayRecords leaves master state
// unchanged and records every valid transition for the caller's later accepted-prefix fold.
// Missing valid_columns means every column is valid (SequenceUpdate/PackedPrefill only).
// Sliding layers: Sequence/Packed run all segments, of any length, through one ragged sliding
// prefill launch that attends over cyclic + new keys and then commits each segment's window tail
// (chunk-invariant numerics; NINFER_GLIMMER_SWA_SUBCHUNK=1 restores the old sub-chunks of 16);
// Step attends then writes its one column for all rows in one launch. ReplayRecords (verify,
// W = 2..16) attends over the read-only cyclic KV of the destination record plus the round's own
// K/V, which it leaves in the SwaVerifyRecords of width W; the cyclic KV is not written, and the
// commit appends each row's accepted prefix. Full layers write all valid verify columns to the
// provisional paged suffix; only the adopted prefix is published by the frontier.
struct SequenceUpdate {
    std::int64_t source_offset;
    std::int64_t destination_offset;
};

// One flat token axis, with KV rows and State offsets indexed by positive-length segment.
// Packed prefill has no per-row valid_columns mask.
struct PackedPrefillUpdate {
    ops::RaggedSequenceView ragged;
};

struct StepUpdate {};

struct ReplayRecords {
    const SwaVerifyRecords& records;
};

using TextStateUpdate =
    std::variant<SequenceUpdate, StepUpdate, ReplayRecords, PackedPrefillUpdate>;

// Selected post-layer residuals concatenate along the feature axis. With residency_slots,
// features is BF16 [H*layers,W,Slots], and valid row prefixes scatter to absolute residency
// slots. Otherwise features is BF16 [H*layers,W*B] and optional positions is I32 [W*B].
// The caller owns storage, the stable layer selection and any later draft context append or
// normalization. Layer IDs are distinct and refer to the model's selected draft configuration.
struct DFlashFeatureSink {
    Tensor features;
    Tensor positions;
    Tensor residency_slots;
    std::span<const std::uint32_t> layers;
};

// One mathematical Main traversal. All borrowed storage stays live through completion or
// cancellation. The arena's residual and pending post-mixer scope remain reserved across
// readiness yields; destroy the traversal before reusing that arena for subsequent work.
class TextRun {
public:
    [[nodiscard]] std::uint32_t active_tokens() const noexcept { return inputs_.active_tokens; }

    TextRun(TextExecutionView execution, TextInputs inputs, TextStateUpdate update,
            ops::ContextBucket bucket, Tensor hidden, const DFlashFeatureSink* features = nullptr);
    ~TextRun();
    TextRun(const TextRun&)            = delete;
    TextRun& operator=(const TextRun&) = delete;

    // True means the complete output chain was submitted, not that the GPU has retired.
    [[nodiscard]] bool start();
    [[nodiscard]] bool poll();
    void cancel();

    // Explicit mathematical segments for rank-owned capture.
    void prefix();
    void mixer(std::uint32_t layer, const CausalAttentionSubmit& = {});
    void bind_attention_readout(std::uint32_t layer, const CausalAttentionSubmit&);
    void post_mixer(std::uint32_t layer);
    void capture_features(std::uint32_t layer);
    void finish();

    [[nodiscard]] Tensor& residual() noexcept { return residual_; }

private:
    enum class Stage : std::uint8_t { Idle, Layer, Done, Cancelled };

    struct Projected {
        Tensor query, key, value, gate, attention;
    };
    // With a verify record, the post-norm key and the value are written into the record block.
    Projected project_attention(const BlockParameters&, std::uint32_t layer,
                                const SwaVerifyRecords::Layer* record = nullptr);
    void attention(const BlockParameters&, std::uint32_t layer, std::uint32_t compact_layer,
                   const CausalAttentionSubmit&);
    void sliding_attention(const BlockParameters&, std::uint32_t layer,
                           std::uint32_t compact_layer);
    void sliding_window(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& positions,
                        const Tensor& valid, const Tensor& offsets, std::uint32_t compact_layer,
                        Tensor& out);
    void attention_tail(const BlockParameters&, std::uint32_t layer, Projected&);
    void dump(const char* name, const Tensor& value, std::uint32_t layer, float scale = 1.0F);
    [[nodiscard]] bool dumping(std::uint32_t layer) const;
    // The causal sliding-window op takes its launch plan from the query width only; a fixed bucket
    // covering the whole context keeps eager and captured launches identical.
    [[nodiscard]] ops::ContextBucket sliding_bucket() const {
        return ops::ContextBucketRange::through(view_.cache.max_context()).last;
    }
    void complete_layer();

    TextExecutionView view_;
    TextInputs inputs_;
    TextStateUpdate update_;
    ops::ContextBucket bucket_;
    Tensor hidden_;
    std::optional<DFlashFeatureSink> features_;
    MemoryArena::Scope traversal_scope_;
    Tensor residual_;
    std::uint32_t layer_ = 0;
    Stage stage_         = Stage::Idle;
};

} // namespace ninfer::models::glimmer::execution
