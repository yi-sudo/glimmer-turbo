#pragma once

// Host-side index math for one vision unit (an image, or later one video clip). Everything here
// depends only on the patch grid and the vision config; the encoder uploads the results.
// Conventions follow the shipped reference modeling code (hf-meta/ref/modeling_muse_glimmer.py).
#include "models/glimmer/vision/config.h"

#include <array>
#include <cstdint>
#include <vector>

namespace ninfer::models::glimmer::vision {

struct UnitLayout {
    std::int32_t frames = 1, height = 0, width = 0; // grid_thw
    std::int32_t patches = 0;                       // frames * height * width

    // Window order: position -> raster index (HF `window_index`), and its inverse.
    std::vector<std::int32_t> window_index;    // [patches]
    std::vector<std::int32_t> window_position; // [patches] raster index -> window position
    // Attention segment lengths. Windows: raster tiles of window_patches^2 per frame, empty tiles
    // dropped (HF unique_consecutive); full attention: one segment per frame.
    std::vector<std::int32_t> window_lengths;
    std::vector<std::int32_t> frame_lengths;
    // Position in 2x2 pixel-shuffle block order (block-row-major, raster inside the block),
    // for each raster index. Merged token m owns block positions 4m..4m+3.
    std::vector<std::int32_t> block_position; // [patches]
    // 2-D RoPE coordinates in window order: axis 0 = column + 1, axis 1 = row + 1.
    std::vector<std::int32_t> rope_axis0, rope_axis1; // [patches]
    // Learned-position-table taps in window order: four table rows and weights per patch.
    std::vector<std::array<std::int32_t, 4>> table_rows;
    std::vector<std::array<float, 4>> table_weights;
};

// `reference_transposed_taps` = !VisionConfig::use_ij_pos_encoding.
// false ("ij", Glimmer 1.5, the default for this checkpoint): the natural per-axis (row, column) lookup.
// true ("xy", Glimmer 1.0): the interpolation helper is handed grid (t, w, h) and decodes the raster
// index p as (p / h, p % h) against axis sizes (w, h) -- the behaviour of the ref copy hf-meta/ref/
// modeling_muse_glimmer.py and of SGLang with use_ij_pos_encoding=False. Equal to "ij" for square grids.
[[nodiscard]] UnitLayout make_unit_layout(std::int32_t frames, std::int32_t height,
                                          std::int32_t width, const VisionConfig&,
                                          bool reference_transposed_taps);

} // namespace ninfer::models::glimmer::vision
