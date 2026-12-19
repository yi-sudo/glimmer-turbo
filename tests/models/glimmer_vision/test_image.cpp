// GPU-free checks of the Glimmer vision front half against the oracle's exported vectors:
//   smart_resize grid choice (12.9k sizes, CPython set tie-break), bit-exact Lanczos resize,
//   bit-exact normalized BF16 patches, and window / RoPE / position-table geometry.
// Usage: ninfer_glimmer_vision_image_test [oracle_dir]   (default: reference-vision under the port root)
#include "models/glimmer/vision/config.h"
#include "models/glimmer/vision/geometry.h"
#include "models/glimmer/vision/image.h"
#include "models/glimmer/vision/weights.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace ninfer::models::glimmer::vision;
namespace fs = std::filesystem;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL %s\n", what.c_str());
    }
}

template <class T>
std::vector<T> read_bin(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path.string());
    in.seekg(0, std::ios::end);
    const auto size = std::size_t(in.tellg());
    in.seekg(0);
    std::vector<T> out(size / sizeof(T));
    in.read(reinterpret_cast<char*>(out.data()), std::streamsize(out.size() * sizeof(T)));
    return out;
}

} // namespace

namespace {
// Compile-time check that prepare_vision_parameters accepts a family ModelShard-shaped object.
struct MockShard {
    ninfer::ops::WeightInput input(ninfer::models::WeightUseId) const { throw std::logic_error("mock"); }
    const ninfer::models::BoundWeight& weight(ninfer::models::WeightId) const { throw std::logic_error("mock"); }
};
[[maybe_unused]] auto instantiate = &prepare_vision_parameters<MockShard>;

void test_config_parser() {
    const char* good = R"({"num_hidden_layers":2,"hidden_size":1536,"num_attention_heads":16,"intermediate_size":8960,
      "patch_size":14,"patch_temporal":2,"merge_size":2,"pos_emb_height":32,"pos_emb_width":32,"window_size_pixels":448,
      "projector_hidden_size":4096,"output_width":6656,"out_hidden_size":6144,"merger_input_order":"token_major",
      "layer_norm_eps":1e-5,"use_ij_pos_encoding":true,"rope_parameters":{"rope_theta":10000.0,"rope_type":"axial"},
      "layer_types":["window_attention","full_attention"]})";
    const auto c = parse_vision_config(good, 1e-5F);
    check(c.depth == 2 && c.head_dim == 96 && c.window_patches == 32 && c.full_layer[1] && !c.full_layer[0] &&
              c.patch_width() == 1176 && c.merge_width() == 6144,
          "config parse");
    std::string bad = good;
    bad.replace(bad.find("token_major"), 11, "channel_major");
    bool threw = false;
    try { (void)parse_vision_config(bad, 1e-5F); } catch (const std::invalid_argument&) { threw = true; }
    check(threw, "channel_major merger order refused");
    check(c.use_ij_pos_encoding, "use_ij_pos_encoding parsed");
    std::string missing = good;
    missing.replace(missing.find("\"use_ij_pos_encoding\":true,"), 27, "");
    threw = false;
    try { (void)parse_vision_config(missing, 1e-5F); } catch (const std::invalid_argument&) { threw = true; }
    check(threw, "missing use_ij_pos_encoding refused");
    std::string off = good;
    off.replace(off.find("\"use_ij_pos_encoding\":true"), 26, "\"use_ij_pos_encoding\":false");
    check(!parse_vision_config(off, 1e-5F).use_ij_pos_encoding, "use_ij_pos_encoding=false parsed");
}
} // namespace

int main(int argc, char** argv) {
    test_config_parser();
    const fs::path oracle =
        argc > 1 ? fs::path(argv[1])
                 : fs::path(std::getenv("HOME")) / "projects/glimmer-port/reference-vision";
    if (!fs::exists(oracle / "out")) {
        std::printf("SKIP: oracle outputs not found at %s\n", oracle.string().c_str());
        return 77;
    }
    const ProcessorConfig pc;
    const auto config = default_vision_config();

    // --- smart_resize ------------------------------------------------------------------------
    {
        std::ifstream table(oracle / "smart_resize_table.txt");
        check(bool(table), "smart_resize_table.txt readable");
        std::uint32_t h, w;
        std::int32_t gh, gw;
        std::size_t count = 0, bad = 0;
        while (table >> h >> w >> gh >> gw) {
            const auto g = plan_image(h, w, pc);
            if (g.grid_height != gh || g.grid_width != gw) {
                if (++bad <= 5)
                    std::printf("smart_resize %ux%u: got %dx%d want %dx%d\n", h, w, g.grid_height,
                                g.grid_width, gh, gw);
            }
            ++count;
        }
        std::printf("smart_resize: %zu sizes, %zu mismatches\n", count, bad);
        check(count > 10000 && bad == 0, "smart_resize grid choice");
    }

    // --- per-image: resize, patches, geometry ----------------------------------------------
    for (const auto& entry : fs::directory_iterator(oracle / "out")) {
        if (!entry.is_directory()) continue;
        const auto dir  = entry.path();
        const auto stem = dir.filename().string();
        const auto manifest = nlohmann::json::parse(std::ifstream(dir / "manifest.json"));
        const auto src_h = manifest["source_size_hw"][0].get<std::uint32_t>(),
                   src_w = manifest["source_size_hw"][1].get<std::uint32_t>();
        const auto source  = read_bin<std::uint8_t>(dir / "source_rgb_u8.bin");
        const auto grid    = read_bin<std::int32_t>(dir / "grid_thw.bin");
        const auto resized = read_bin<std::uint8_t>(dir / "resized_rgb_u8.bin");
        const auto patches = read_bin<std::uint16_t>(dir / "patches_bf16.bin");
        check(source.size() == std::size_t(src_h) * src_w * 3, stem + " source size");

        const auto g = plan_image(src_h, src_w, pc);
        check(g.grid_height == grid[1] && g.grid_width == grid[2], stem + " grid");
        check(g.resized_height == manifest["resized_hw"][0].get<std::uint32_t>() &&
                  g.resized_width == manifest["resized_hw"][1].get<std::uint32_t>(),
              stem + " resized size");
        check(g.features == std::uint64_t(g.patch_count) / 4 && g.features <= pc.max_image_tokens,
              stem + " token count");

        std::vector<std::uint8_t> mine(std::size_t(g.resized_height) * g.resized_width * 3);
        if (g.resized_height == src_h && g.resized_width == src_w)
            mine = source;
        else
            resize_lanczos_rgb(source.data(), src_h, src_w, mine.data(), g.resized_height,
                               g.resized_width);
        check(mine == resized, stem + " lanczos resize bit-exact");

        std::vector<std::uint16_t> mine_patches(g.patch_count * pc.features_per_patch());
        prepare_image_patches(source.data(), g, pc, mine_patches.data());
        check(mine_patches == patches, stem + " patches bit-exact");

        // geometry vs the official helpers
        // Both position-table paths against the official helper: "ij" (use_ij_pos_encoding=true, Glimmer 1.5)
        // takes grid_thw unswapped, "xy" (false, Glimmer 1.0) takes grid_thw[:, [0,2,1]].
        const auto layout = make_unit_layout(1, g.grid_height, g.grid_width, config, false);
        const auto n      = std::size_t(layout.patches);
        const auto wi     = read_bin<std::int32_t>(dir / "geo_window_index.i32.bin");
        check(wi.size() == n && std::equal(wi.begin(), wi.end(), layout.window_index.begin()),
              stem + " window_index");
        const auto cu = read_bin<std::int32_t>(dir / "geo_cu_window.i32.bin");
        std::vector<std::int32_t> mine_cu{0};
        for (const auto length : layout.window_lengths) mine_cu.push_back(mine_cu.back() + length);
        check(cu == mine_cu, stem + " cu_window_seqlens");
        const auto rope = read_bin<std::int32_t>(dir / "geo_rope_pos_raster.i32.bin"); // [N][2]
        std::size_t rope_bad = 0;
        for (std::size_t pos = 0; pos < n; ++pos) {
            const auto raster = std::size_t(layout.window_index[pos]);
            rope_bad += layout.rope_axis0[pos] != rope[raster * 2] ||
                        layout.rope_axis1[pos] != rope[raster * 2 + 1];
        }
        check(rope_bad == 0, stem + " rope positions");
        float max_weight_diff = 0;
        std::size_t differing_taps = 0;
        for (const bool transposed : {false, true}) {
            const auto tag = transposed ? "_xy" : "";
            const auto lay = make_unit_layout(1, g.grid_height, g.grid_width, config, transposed);
            const auto idx = read_bin<std::int32_t>(dir / (std::string("geo_interp_idx") + tag + "_raster.i32.bin")); // [N][4]
            const auto wgt = read_bin<float>(dir / (std::string("geo_interp_w") + tag + "_raster.f32.bin"));
            std::size_t idx_bad = 0, weight_bad = 0;
            for (std::size_t pos = 0; pos < n; ++pos) {
                const auto raster = std::size_t(lay.window_index[pos]);
                for (int k = 0; k < 4; ++k) {
                    idx_bad += lay.table_rows[pos][k] != idx[raster * 4 + k];
                    const float diff = std::abs(lay.table_weights[pos][k] - wgt[raster * 4 + k]);
                    max_weight_diff  = std::max(max_weight_diff, diff);
                    weight_bad += diff > 1e-6F;
                    differing_taps += transposed && lay.table_rows[pos][k] != layout.table_rows[pos][k];
                }
            }
            check(idx_bad == 0, stem + " interpolation indices" + tag);
            check(weight_bad == 0, stem + " interpolation weights" + tag);
        }
        // the two modes must differ exactly when the grid is not square
        check((differing_taps != 0) == (g.grid_height != g.grid_width), stem + " ij and xy differ iff non-square");
        // pixel-shuffle block order is a permutation grouping 2x2 neighbourhoods
        std::vector<char> seen(n, 0);
        bool permutation = true, grouped = true;
        for (std::size_t r = 0; r < n; ++r) {
            const auto b = std::size_t(layout.block_position[r]);
            permutation &= b < n && !seen[b];
            if (b < n) seen[b] = 1;
            const auto row = r / g.grid_width, col = r % g.grid_width;
            const auto expect =
                ((row / 2) * (g.grid_width / 2) + col / 2) * 4 + (row % 2) * 2 + col % 2;
            grouped &= b == expect;
        }
        check(permutation && grouped, stem + " block order");
        std::printf("%-16s grid %dx%d  resize/patch bit-exact  windows %zu  max |dw| %.2e\n",
                    stem.c_str(), g.grid_height, g.grid_width, layout.window_lengths.size(),
                    max_weight_diff);
    }
    std::printf(failures ? "FAILED (%d)\n" : "OK\n", failures);
    return failures ? 1 : 0;
}
