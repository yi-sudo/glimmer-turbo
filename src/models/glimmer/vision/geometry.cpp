#include "models/glimmer/vision/geometry.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ninfer::models::glimmer::vision {
namespace {

struct AxisTaps {
    std::array<std::int32_t, 2> tap{};
    std::array<float, 2> weight{};
};

// transformers.vision_utils._interpolation_axis_taps_weights (bilinear, align_corners=False,
// padding="zeros") in float32: taps floor(src), floor(src)+1 clamped into the table; a tap outside
// [0, side) keeps zero weight.
AxisTaps axis_taps(std::int32_t index, std::int32_t size, std::int32_t side) {
    const float src   = (float(index) + 0.5F) * float(side) / float(size) - 0.5F;
    const float floor = std::floor(src);
    AxisTaps t;
    for (int k = 0; k < 2; ++k) {
        const std::int32_t raw = std::int32_t(floor) + k;
        t.tap[k]               = std::clamp(raw, 0, side - 1);
        const float distance   = std::abs(src - floor - float(k));
        const float weight     = std::max(1.0F - distance, 0.0F);
        t.weight[k]            = (raw >= 0 && raw <= side - 1) ? weight : 0.0F;
    }
    return t;
}

} // namespace

UnitLayout make_unit_layout(std::int32_t frames, std::int32_t height, std::int32_t width,
                            const VisionConfig& c, bool reference_transposed_taps) {
    const auto m = std::int32_t(c.merge_size);
    if (frames <= 0 || height <= 0 || width <= 0 || height % m || width % m)
        throw std::invalid_argument("Glimmer Vision grid must be positive and merge-aligned");
    UnitLayout u;
    u.frames  = frames;
    u.height  = height;
    u.width   = width;
    const std::int64_t per_frame = std::int64_t(height) * width;
    if (per_frame * frames > std::numeric_limits<std::int32_t>::max())
        throw std::overflow_error("Glimmer Vision grid exceeds int32");
    u.patches = std::int32_t(per_frame * frames);
    const auto n = std::size_t(u.patches);
    u.window_index.reserve(n);
    u.window_position.assign(n, -1);
    u.block_position.resize(n);
    u.rope_axis0.resize(n);
    u.rope_axis1.resize(n);
    u.table_rows.resize(n);
    u.table_weights.resize(n);

    // Windows: tiles of win x win patches in raster order of tiles, raster order inside a tile.
    const std::int32_t win = std::int32_t(c.window_patches);
    for (std::int32_t f = 0; f < frames; ++f) {
        const std::int32_t base = std::int32_t(per_frame) * f;
        for (std::int32_t wr = 0; wr * win < height; ++wr)
            for (std::int32_t wc = 0; wc * win < width; ++wc) {
                const std::int32_t r1 = std::min(height, (wr + 1) * win),
                                   c1 = std::min(width, (wc + 1) * win);
                u.window_lengths.push_back((r1 - wr * win) * (c1 - wc * win));
                for (std::int32_t r = wr * win; r < r1; ++r)
                    for (std::int32_t col = wc * win; col < c1; ++col)
                        u.window_index.push_back(base + r * width + col);
            }
        u.frame_lengths.push_back(std::int32_t(per_frame));
    }
    for (std::int32_t pos = 0; pos < u.patches; ++pos) u.window_position[u.window_index[pos]] = pos;

    const std::int32_t side = std::int32_t(c.posemb_grid);
    for (std::int32_t f = 0; f < frames; ++f)
        for (std::int32_t r = 0; r < height; ++r)
            for (std::int32_t col = 0; col < width; ++col) {
                const std::int32_t within = r * width + col;
                const std::int32_t raster = f * std::int32_t(per_frame) + within;
                u.block_position[raster] =
                    f * std::int32_t(per_frame) +
                    ((r / m) * (width / m) + col / m) * m * m + (r % m) * m + col % m;
                const std::int32_t pos = u.window_position[raster];
                u.rope_axis0[pos]      = col + 1;
                u.rope_axis1[pos]      = r + 1;
                AxisTaps rows, cols;
                if (reference_transposed_taps) {
                    // Helper input (t, w, h): heights' = w, widths' = h, merge 1.
                    rows = axis_taps(within / height, width, side);
                    cols = axis_taps(within % height, height, side);
                } else {
                    rows = axis_taps(r, height, side);
                    cols = axis_taps(col, width, side);
                }
                auto& index  = u.table_rows[pos];
                auto& weight = u.table_weights[pos];
                for (int a = 0; a < 2; ++a)
                    for (int b = 0; b < 2; ++b) {
                        index[a * 2 + b]  = rows.tap[a] * side + cols.tap[b];
                        weight[a * 2 + b] = rows.weight[a] * cols.weight[b];
                    }
            }
    return u;
}

} // namespace ninfer::models::glimmer::vision
