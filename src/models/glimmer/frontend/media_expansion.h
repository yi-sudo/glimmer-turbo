#pragma once

#include "models/common/frontend/media.h"
#include "models/glimmer/frontend/prompt_layout.h"

#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::models::glimmer {

struct MediaExpansionConfig {
    // Spatial merge applied by the vision tower: one placeholder per merge_size^2 patches.
    std::uint32_t merge_size = 2;
};

// Number of placeholder tokens one image occupies between its start and end tokens.
[[nodiscard]] std::size_t image_token_count(const models::frontend::VisionItem& item,
                                            const MediaExpansionConfig& config);
// Number of "<|video|>" tokens in each temporal group of a video.
[[nodiscard]] std::size_t video_group_token_count(const models::frontend::VisionItem& item,
                                                  const MediaExpansionConfig& config);

// Replaces each bare placeholder the template emitted with the sequence the model was trained on:
//   image: <|image_start|> + N x <|patch|> + <|image_end|>
//   video: <|vid_start|>, then per temporal group "Time: T.Ts" + K x <|video|> followed by
//          <|vid_frame_separator|> between groups or <|vid_end|> after the last
// Offsets in `chat` and `boundaries` are remapped. Returns, per item, the byte spans of its
// placeholder runs (one for an image, one per group for a video) for prefix identity.
std::vector<std::vector<text::ByteSpan>>
expand_media(RenderedChat& chat, PromptBoundaries& boundaries,
             std::span<const models::frontend::VisionItem> items,
             const MediaExpansionConfig& config = {});

} // namespace ninfer::models::glimmer
