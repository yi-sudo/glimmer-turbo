#include "models/glimmer/vision/image.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ninfer::models::glimmer::vision {
namespace {

// --- CPython set iteration order -------------------------------------------------------------
// HF's smart_resize builds `list(set(itertools.product([floor,ceil],[floor,ceil])))` and takes
// `min(..., key=aspect_error)`, so exact ties are resolved by the set's iteration order (slot
// order of an 8-slot table). Reproduce it: 64-bit tuple hash (CPython >= 3.8, xxHash-based), open
// addressing with perturbation (no linear probing at mask 7), first-wins on duplicates.

constexpr std::uint64_t kPrime1 = 11400714785074694791ULL;
constexpr std::uint64_t kPrime2 = 14029467366897019727ULL;
constexpr std::uint64_t kPrime5 = 2870177450012600261ULL;

std::uint64_t rotl31(std::uint64_t x) { return (x << 31) | (x >> 33); }

std::uint64_t int_hash(std::int64_t v) {
    // hash(int) = value mod (2^61 - 1), sign preserved, -1 mapped to -2.
    constexpr std::uint64_t modulus = (1ULL << 61) - 1;
    const bool negative             = v < 0;
    std::uint64_t magnitude         = negative ? std::uint64_t(-v) : std::uint64_t(v);
    magnitude %= modulus;
    std::uint64_t h = negative ? std::uint64_t(0) - magnitude : magnitude;
    if (h == std::uint64_t(-1)) h = std::uint64_t(-2);
    return h;
}

std::uint64_t tuple_hash(std::int64_t a, std::int64_t b) {
    std::uint64_t acc = kPrime5;
    for (const auto lane : {int_hash(a), int_hash(b)}) {
        acc += lane * kPrime2;
        acc = rotl31(acc);
        acc *= kPrime1;
    }
    acc += 2ULL ^ (kPrime5 ^ 3527539ULL);
    if (acc == std::uint64_t(-1)) return 1546275796ULL;
    return acc;
}

using Grid = std::pair<std::int64_t, std::int64_t>;

// Distinct entries of `set(product([a0,a1],[b0,b1]))`, in iteration order.
std::vector<Grid> python_set_order(std::int64_t a0, std::int64_t a1, std::int64_t b0,
                                   std::int64_t b1) {
    struct Slot {
        bool used = false;
        std::uint64_t hash = 0;
        Grid key;
    };
    constexpr std::uint64_t mask = 7;
    std::array<Slot, 8> table{};
    for (const Grid key : {Grid{a0, b0}, Grid{a0, b1}, Grid{a1, b0}, Grid{a1, b1}}) {
        const auto hash = tuple_hash(key.first, key.second);
        std::uint64_t perturb = hash, i = hash & mask;
        for (;;) {
            auto& slot = table[i];
            if (!slot.used) {
                slot = {true, hash, key};
                break;
            }
            if (slot.hash == hash && slot.key == key) break;
            perturb >>= 5;
            i = (i * 5 + 1 + perturb) & mask;
        }
    }
    std::vector<Grid> out;
    for (const auto& slot : table)
        if (slot.used) out.push_back(slot.key);
    return out;
}

// HF smart_resize(height, width, factor, max_tokens) -> (grid_h, grid_w) in `factor` units.
Grid smart_resize_grid(std::uint32_t height, std::uint32_t width, std::uint32_t factor,
                       std::uint32_t max_tokens) {
    double ideal_h = double(height) / double(factor);
    double ideal_w = double(width) / double(factor);
    const double ratio = ideal_h > 0 ? ideal_w / ideal_h : 1.0;
    if (ideal_h * ideal_w > double(max_tokens)) {
        ideal_h = std::pow(double(max_tokens) / ratio, 0.5);
        ideal_w = ideal_h * ratio;
    }
    const auto candidates = python_set_order(std::int64_t(std::floor(ideal_h)),
                                             std::int64_t(std::ceil(ideal_h)),
                                             std::int64_t(std::floor(ideal_w)),
                                             std::int64_t(std::ceil(ideal_w)));
    std::vector<Grid> kept;
    for (const auto& g : candidates)
        if (g.first >= 1 && g.second >= 1 && g.first * g.second <= std::int64_t(max_tokens))
            kept.push_back(g);
    if (kept.empty())
        kept.push_back({std::max<std::int64_t>(1, std::int64_t(std::nearbyint(ideal_h))),
                        std::max<std::int64_t>(1, std::int64_t(std::nearbyint(ideal_w)))});
    const double target = double(height) / double(width);
    Grid best           = kept.front();
    double best_error   = std::abs(double(best.first) / double(best.second) - target);
    for (std::size_t i = 1; i < kept.size(); ++i) {
        const double e = std::abs(double(kept[i].first) / double(kept[i].second) - target);
        if (e < best_error) {
            best       = kept[i];
            best_error = e;
        }
    }
    return best;
}

// --- Lanczos-3 resize, fixed-point, bit-compatible with torchvision v2 (uint8, antialias) ------

double sinc(double x) { return x == 0.0 ? 1.0 : std::sin(M_PI * x) / (M_PI * x); }

double lanczos3(double x) {
    x = std::abs(x);
    return x < 3.0 ? sinc(x) * sinc(x / 3.0) : 0.0;
}

struct Taps {
    std::vector<std::int32_t> start, count;
    std::vector<std::int32_t> weights; // row-major [out][max_count], zero padded
    std::int32_t max_count = 0;
    int precision          = 0;
};

Taps make_taps(std::uint32_t in, std::uint32_t out) {
    const double scale    = double(in) / double(out);
    const double invscale = scale >= 1.0 ? 1.0 / scale : 1.0;
    const double support  = 3.0 * (scale >= 1.0 ? scale : 1.0);
    Taps t;
    t.start.resize(out);
    t.count.resize(out);
    std::vector<std::vector<double>> w(out);
    double max_weight = 0;
    for (std::uint32_t i = 0; i < out; ++i) {
        const double center = scale * (double(i) + 0.5);
        const auto xmin     = std::max<std::int64_t>(std::int64_t(center - support + 0.5), 0);
        const auto xmax     = std::min<std::int64_t>(std::int64_t(center + support + 0.5), in);
        const auto xsize    = xmax - xmin;
        t.start[i]          = std::int32_t(xmin);
        t.count[i]          = std::int32_t(xsize);
        double sum          = 0;
        w[i].resize(std::size_t(xsize));
        for (std::int64_t j = 0; j < xsize; ++j) {
            w[i][j] = lanczos3((double(j + xmin) - center + 0.5) * invscale);
            sum += w[i][j];
        }
        for (auto& v : w[i]) {
            v /= sum;
            max_weight = std::max(max_weight, v);
        }
        t.max_count = std::max<std::int32_t>(t.max_count, std::int32_t(xsize));
    }
    int p = 0;
    for (; p < 22; ++p)
        if (std::int64_t(0.5 + max_weight * double(1 << (p + 1))) >= (1 << 15)) break;
    t.precision = p;
    t.weights.assign(std::size_t(out) * t.max_count, 0);
    for (std::uint32_t i = 0; i < out; ++i)
        for (std::size_t j = 0; j < w[i].size(); ++j) {
            const double v = w[i][j] * double(1 << p);
            t.weights[std::size_t(i) * t.max_count + j] = std::int32_t(v + (w[i][j] < 0 ? -0.5 : 0.5));
        }
    return t;
}

std::uint16_t float_to_bf16(float value) {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    return static_cast<std::uint16_t>((bits + 0x7fffU + ((bits >> 16U) & 1U)) >> 16U);
}

} // namespace

ProcessorConfig parse_processor_config(std::string_view text) {
    const auto root = nlohmann::json::parse(text);
    const auto& j   = root.contains("image_processor") ? root["image_processor"] : root;
    ProcessorConfig c;
    const auto get = [&](const char* key, std::uint32_t& out) {
        if (!j.contains(key) || !j[key].is_number_integer() || j[key].get<std::int64_t>() <= 0)
            throw std::invalid_argument(std::string("Glimmer image processor: invalid ") + key);
        out = j[key].get<std::uint32_t>();
    };
    get("patch_size", c.patch_size);
    get("temporal_patch_size", c.temporal_patch);
    get("merge_size", c.merge_size);
    get("max_image_tokens", c.max_image_tokens);
    const auto triple = [&](const char* key) {
        if (!j.contains(key) || !j[key].is_array() || j[key].size() != 3)
            throw std::invalid_argument(std::string("Glimmer image processor: invalid ") + key);
        return std::array<float, 3>{j[key][0].get<float>(), j[key][1].get<float>(),
                                    j[key][2].get<float>()};
    };
    c.mean = triple("image_mean");
    c.std  = triple("image_std");
    if (j.contains("rescale_factor")) c.rescale_factor = j["rescale_factor"].get<double>();
    for (int i = 0; i < 3; ++i)
        if (c.mean[i] != 0.5F || c.std[i] != 0.5F)
            throw std::invalid_argument("Glimmer image processor: only mean = std = 0.5 is implemented");
    if (std::abs(c.rescale_factor - 1.0 / 255.0) > 1e-12)
        throw std::invalid_argument("Glimmer image processor: rescale_factor must be 1/255");
    if (j.value("do_resize", true) != true || j.value("do_normalize", true) != true ||
        j.value("do_rescale", true) != true || j.value("resample", 1) != 1)
        throw std::invalid_argument("Glimmer image processor: unsupported pipeline flags");
    if (c.temporal_patch != 2 || c.merge_size == 0 || c.patch_size == 0)
        throw std::invalid_argument("Glimmer image processor: unsupported patch geometry");
    return c;
}

ImageGeometry plan_image(std::uint32_t height, std::uint32_t width, const ProcessorConfig& c) {
    if (!height || !width) throw std::invalid_argument("Glimmer image has no pixels");
    const auto factor = c.patch_size * c.merge_size;
    const auto grid   = smart_resize_grid(height, width, factor, c.max_image_tokens);
    ImageGeometry g;
    g.source_height  = height;
    g.source_width   = width;
    g.resized_height = std::uint32_t(grid.first) * factor;
    g.resized_width  = std::uint32_t(grid.second) * factor;
    g.grid_height    = std::int32_t(std::uint32_t(grid.first) * c.merge_size);
    g.grid_width     = std::int32_t(std::uint32_t(grid.second) * c.merge_size);
    g.patch_count    = std::uint64_t(g.grid_height) * std::uint64_t(g.grid_width);
    g.features       = std::uint64_t(grid.first) * std::uint64_t(grid.second);
    return g;
}

void resize_lanczos_rgb(const std::uint8_t* source, std::uint32_t sh, std::uint32_t sw,
                        std::uint8_t* destination, std::uint32_t dh, std::uint32_t dw) {
    // Horizontal pass into a uint8 intermediate, then the vertical pass (the order torch uses).
    std::vector<std::uint8_t> mid(std::size_t(sh) * dw * 3);
    {
        const auto t = make_taps(sw, dw);
        const std::int64_t rounding = std::int64_t(1) << (t.precision - 1);
        for (std::uint32_t y = 0; y < sh; ++y) {
            const std::uint8_t* row = source + std::size_t(y) * sw * 3;
            std::uint8_t* out       = mid.data() + std::size_t(y) * dw * 3;
            for (std::uint32_t x = 0; x < dw; ++x) {
                const auto* w = &t.weights[std::size_t(x) * t.max_count];
                for (int c = 0; c < 3; ++c) {
                    std::int64_t acc = rounding;
                    for (std::int32_t j = 0; j < t.count[x]; ++j)
                        acc += std::int64_t(w[j]) * row[std::size_t(t.start[x] + j) * 3 + c];
                    out[std::size_t(x) * 3 + c] = std::uint8_t(std::clamp<std::int64_t>(acc >> t.precision, 0, 255));
                }
            }
        }
    }
    {
        const auto t = make_taps(sh, dh);
        const std::int64_t rounding = std::int64_t(1) << (t.precision - 1);
        for (std::uint32_t y = 0; y < dh; ++y) {
            const auto* w = &t.weights[std::size_t(y) * t.max_count];
            std::uint8_t* out = destination + std::size_t(y) * dw * 3;
            for (std::size_t i = 0; i < std::size_t(dw) * 3; ++i) {
                std::int64_t acc = rounding;
                for (std::int32_t j = 0; j < t.count[y]; ++j)
                    acc += std::int64_t(w[j]) * mid[std::size_t(t.start[y] + j) * dw * 3 + i];
                out[i] = std::uint8_t(std::clamp<std::int64_t>(acc >> t.precision, 0, 255));
            }
        }
    }
}

void prepare_image_patches(const std::uint8_t* rgb, const ImageGeometry& g, const ProcessorConfig& c,
                           std::uint16_t* patches) {
    std::vector<std::uint8_t> resized;
    const std::uint8_t* pixels = rgb;
    if (g.resized_height != g.source_height || g.resized_width != g.source_width) {
        resized.resize(std::size_t(g.resized_height) * g.resized_width * 3);
        resize_lanczos_rgb(rgb, g.source_height, g.source_width, resized.data(), g.resized_height,
                           g.resized_width);
        pixels = resized.data();
    }
    // (v - 127.5f) / 127.5f in float32: torchvision's fused rescale+normalize, then RNE to BF16.
    std::array<std::array<std::uint16_t, 256>, 3> lut{};
    for (int ch = 0; ch < 3; ++ch) {
        const float mean = c.mean[ch] * 255.0F, scale = c.std[ch] * 255.0F;
        for (int v = 0; v < 256; ++v) lut[ch][v] = float_to_bf16((float(v) - mean) / scale);
    }
    const std::uint32_t p = c.patch_size, features = c.features_per_patch();
    const std::size_t plane = std::size_t(3) * p * p;
    for (std::int32_t gy = 0; gy < g.grid_height; ++gy)
        for (std::int32_t gx = 0; gx < g.grid_width; ++gx) {
            std::uint16_t* dst = patches + (std::size_t(gy) * g.grid_width + gx) * features;
            for (int ch = 0; ch < 3; ++ch)
                for (std::uint32_t py = 0; py < p; ++py)
                    for (std::uint32_t px = 0; px < p; ++px) {
                        const std::size_t source_index =
                            ((std::size_t(gy) * p + py) * g.resized_width + std::size_t(gx) * p + px) * 3 + ch;
                        dst[ch * p * p + py * p + px] = lut[ch][pixels[source_index]];
                    }
            for (std::uint32_t t = 1; t < c.temporal_patch; ++t)
                std::copy(dst, dst + plane, dst + t * plane);
        }
}

} // namespace ninfer::models::glimmer::vision
