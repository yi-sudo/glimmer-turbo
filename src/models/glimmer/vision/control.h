#pragma once

#include "models/common/frontend/media.h"
#include "models/common/vision/window.h"
#include "models/glimmer/vision/config.h"
#include "models/glimmer/vision/image.h"

#include <array>
#include <memory>
#include <span>
#include <vector>

namespace ninfer::models::glimmer::vision {

// Host metadata for one encoder launch. Every per-patch vector is indexed over the concatenation
// of the batch's units. "Raster" is the order of the prepared payload; "window" is the order the
// tower runs in; "block" is the 2x2 pixel-shuffle order (4 consecutive patches per merged token).
struct EncoderBatch {
    std::vector<std::span<const std::uint16_t>> patches; // one raster-ordered payload per unit
    std::vector<std::int32_t> positions;                 // [2][patches] window order: col+1, row+1
    std::vector<std::int32_t> window_cu, full_cu;        // segment offsets in window order
    std::vector<std::int32_t> window_columns;            // raster index -> window position
    std::vector<std::int32_t> block_columns;             // window position -> block position
    std::vector<std::array<std::int32_t, 4>> position_indices; // window order
    std::vector<std::array<float, 4>> position_weights;        // window order
    std::uint32_t features = 0;                          // merged tokens produced by the batch
    // Exact attention geometry for planning: longest window / segment counts.
    std::uint32_t max_segments = 0;
};

struct ExecutionInput {
    VisionConfig config;
    std::vector<models::frontend::VisionItem> items;
    std::vector<std::shared_ptr<const models::frontend::PreparedMediaPayload>> payloads;
    std::vector<models::vision::Unit> units;
};

struct WindowInput {
    EncoderBatch batch;
    std::shared_ptr<const ExecutionInput> owner;
};

struct Work {
    models::vision::WindowUse window;
    std::shared_ptr<const WindowInput> input;
};

// Output of the image processor: the patch payload and an item with grid and patch_count set. The
// frontend fills in `patch_begin` (offset in the request's patch stream) and `token_spans` (the
// <|patch|> placeholder run: `geometry.features` tokens after <|image_start|>) and the digest.
struct PreparedImage {
    std::shared_ptr<models::frontend::PreparedMediaPayload> payload;
    models::frontend::VisionItem item;
    ImageGeometry geometry;
};

// Pure compute: `rgb` is a decoded HWC uint8 image (alpha already composited by the decoder).
[[nodiscard]] PreparedImage prepare_image(const std::uint8_t* rgb, std::uint32_t height,
                                          std::uint32_t width, const ProcessorConfig&);

[[nodiscard]] std::uint64_t patches_per_feature(const VisionConfig&) noexcept;

// One unit per image. Video (temporal > 1) is not supported by this component yet.
[[nodiscard]] std::vector<models::vision::Unit>
units(std::span<const models::frontend::VisionItem>, const VisionConfig&);

[[nodiscard]] EncoderBatch prepare_batch(const ExecutionInput&, const models::vision::WindowPlan&);

// The prompt-level fields mirror what the family's prepared prompt carries: `items` and
// `payloads` per media in prompt order, the placeholder-expanded prompt length, the raw patch and
// vision-token totals from preparation statistics.
[[nodiscard]] std::shared_ptr<const ExecutionInput>
prepare_input(std::span<const models::frontend::VisionItem> items,
              std::span<const std::shared_ptr<const models::frontend::PreparedMediaPayload>> payloads,
              std::uint32_t prompt_tokens, std::uint64_t raw_patches, std::uint64_t vision_tokens,
              const VisionConfig&, std::uint32_t feature_capacity);

[[nodiscard]] Work prepare_work(models::vision::WindowUse, std::shared_ptr<const ExecutionInput>);

} // namespace ninfer::models::glimmer::vision
