#pragma once

#include "models/common/frontend/digest.h"
#include "models/common/frontend/media_cache.h"
#include "models/common/frontend/prompt.h"
#include "models/glimmer/vision/image.h"

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace ninfer::models::glimmer {

struct ProcessedMedia {
    std::vector<models::frontend::VisionItem> items;
    std::vector<std::shared_ptr<const models::frontend::PreparedMediaPayload>> payloads;
};

// MuseGlimmerImageProcessor for images: decode, token-capped Lanczos resize and 14x14 patches
// (vision/image.h), cached by encoded-content digest. Video is rejected.
class Processor {
public:
    Processor(vision::ProcessorConfig config, const models::frontend::FrontendOptions& options);

    // Grid and patch counts from the image header only (token counting).
    [[nodiscard]] std::vector<models::frontend::VisionItem>
    inspect(std::span<const OwnedMedia* const> sources,
            const PreparationControl& control = {}) const;

    // Items carry grid, patch_count, patch_begin and content_digest; token_spans are filled by
    // the prompt encoder. Payloads are BF16 [patch_count][1176] rows in raster patch order.
    [[nodiscard]] ProcessedMedia prepare(std::span<const OwnedMedia* const> sources,
                                         models::frontend::PrepareStats& stats,
                                         const PreparationControl& control = {}) const;

    [[nodiscard]] MediaCacheSummary media_cache_summary() const;
    [[nodiscard]] std::uint32_t merge_size() const noexcept { return config_.merge_size; }
    [[nodiscard]] models::frontend::Sha256Digest preparation_digest() const noexcept {
        return digest_;
    }

private:
    vision::ProcessorConfig config_;
    std::uint32_t max_context_ = 0;
    std::size_t live_bytes_    = 0;
    std::shared_ptr<models::frontend::MediaPreprocessCache> cache_;
    models::frontend::Sha256Digest digest_{};
};

} // namespace ninfer::models::glimmer
