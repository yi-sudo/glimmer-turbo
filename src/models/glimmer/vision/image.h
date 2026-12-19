#pragma once

// Image preprocessing for Muse Glimmer 1.5 (MuseGlimmerImageProcessor): token-capped aspect-ratio
// resize (Lanczos, antialiased), (v-127.5)/127.5 normalization, temporal duplication and 14x14
// patchification into BF16 [patch_count][1176] rows. Pure CPU, no dependency outside the standard
// library; decoding and caching belong to the frontend.
#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace ninfer::models::glimmer::vision {

struct ProcessorConfig {
    std::uint32_t patch_size        = 14;
    std::uint32_t temporal_patch    = 2;
    std::uint32_t merge_size        = 2;
    std::uint32_t max_image_tokens  = 4096; // cap on merged (post-shuffle) tokens
    std::array<float, 3> mean{0.5F, 0.5F, 0.5F};
    std::array<float, 3> std{0.5F, 0.5F, 0.5F};
    double rescale_factor = 1.0 / 255.0;

    [[nodiscard]] std::uint32_t features_per_patch() const noexcept {
        return temporal_patch * 3U * patch_size * patch_size; // 1176
    }
};

// Parses processor_config.json (the "image_processor" object); rejects settings the exact
// fixed-point pipeline below does not implement (non-0.5 mean/std, rescale != 1/255, ...).
[[nodiscard]] ProcessorConfig parse_processor_config(std::string_view json);

struct ImageGeometry {
    std::uint32_t source_height = 0, source_width = 0;
    std::uint32_t resized_height = 0, resized_width = 0; // pixels, multiples of patch*merge
    std::int32_t grid_height = 0, grid_width = 0;        // in patches
    std::uint64_t patch_count = 0;                       // grid_height * grid_width
    std::uint64_t features    = 0;                       // merged tokens = patch_count / merge^2
};

// The HF `smart_resize` grid choice, including CPython's set-iteration tie-break (see image.cpp).
[[nodiscard]] ImageGeometry plan_image(std::uint32_t height, std::uint32_t width,
                                       const ProcessorConfig&);

// Exact torchvision v2 uint8 LANCZOS antialias resize of an interleaved RGB image (HWC).
void resize_lanczos_rgb(const std::uint8_t* source, std::uint32_t source_height,
                        std::uint32_t source_width, std::uint8_t* destination,
                        std::uint32_t destination_height, std::uint32_t destination_width);

// Writes geometry.patch_count * features_per_patch BF16 bit patterns. `rgb` is HWC uint8 with the
// source dimensions recorded in `geometry`. Patches are row-major over the grid; each patch is
// flattened (temporal, channel, py, px) with every temporal slice identical for images.
void prepare_image_patches(const std::uint8_t* rgb, const ImageGeometry& geometry,
                           const ProcessorConfig&, std::uint16_t* patches);

} // namespace ninfer::models::glimmer::vision
