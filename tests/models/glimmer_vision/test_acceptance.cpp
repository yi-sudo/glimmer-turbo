// Glimmer vision acceptance test: real checkpoint weights (packed by reference-vision/pack_vision.py)
// through the NInfer encoder, compared with the oracle (reference-vision/oracle.py).
//
// Usage: ninfer_glimmer_vision_acceptance_test [--oracle DIR] [--pack DIR] [--xy] [stem ...]
//   --xy: Glimmer 1.0 position lookup (use_ij_pos_encoding=false) against oracle dir out_xy; default is ij against out.
//   no stems = every oracle image, one encode each, plus one multi-image batch encode.
// Exit 0 when every stage is within its tolerance (see `Criterion`), 77 when CUDA or the data are absent.
#include "models/common/vision/resources.h"
#include "models/glimmer/vision/control.h"
#include "models/glimmer/vision/execution.h"
#include "models/glimmer/vision/geometry.h"

#include "core/weight_view.h"
#include "cuda_fixture.h"
#include "ops/op_tester.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;
using namespace ninfer::models::glimmer::vision;
namespace fs = std::filesystem;

namespace {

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

std::vector<float> bf16_to_floats(const std::vector<std::uint16_t>& in) {
    std::vector<float> out(in.size());
    for (std::size_t i = 0; i < in.size(); ++i) out[i] = bf16_to_f32(in[i]);
    return out;
}

// ---------------------------------------------------------------------------------- weights

struct Entry {
    std::string kind;
    std::vector<std::uint64_t> shape;
    std::uint64_t offset = 0, bytes = 0, scale_offset = 0;
    float matrix_scale = 0;
};

// Owns the device payloads and the native Weight views over them.
class WeightStore {
public:
    WeightStore(const fs::path& dir, Device device) : device_(device) {
        const auto index = nlohmann::json::parse(std::ifstream(dir / "vision_pack.json"));
        blob_            = read_bin<std::uint8_t>(dir / "vision_pack.bin");
        for (const auto& [name, e] : index.items()) {
            Entry entry;
            entry.kind   = e["kind"].get<std::string>();
            entry.shape  = e["shape"].get<std::vector<std::uint64_t>>();
            entry.offset = e["offset"].get<std::uint64_t>();
            entry.bytes  = e["bytes"].get<std::uint64_t>();
            if (e.contains("scale_offset")) entry.scale_offset = e["scale_offset"].get<std::uint64_t>();
            if (e.contains("matrix_scale")) entry.matrix_scale = e["matrix_scale"].get<float>();
            entries_[name] = entry;
        }
    }

    Tensor vector(const std::string& name) {
        const auto& e = at(name, "bf16");
        auto& slot    = buffers_.emplace_back(upload(e, e.bytes));
        return Tensor(slot.span(), DType::BF16, {std::int32_t(e.shape[0])});
    }

    Tensor table(const std::string& name) { // [rows, cols] row-major = Tensor [cols, rows]
        const auto& e = at(name, "bf16");
        auto& slot    = buffers_.emplace_back(upload(e, e.bytes));
        return Tensor(slot.span(), DType::BF16, {std::int32_t(e.shape[1]), std::int32_t(e.shape[0])});
    }

    ops::SingleProjectionWeight linear(const std::string& name) {
        const auto& e = entries_.at(name);
        const QType type = e.kind == "bf16"   ? QType::BF16
                           : e.kind == "mxfp8" ? QType::MXFP8
                                               : QType::NVFP4_MUL;
        const QuantLayout layout = e.kind == "bf16"    ? QuantLayout::Contiguous
                                   : e.kind == "mxfp8" ? QuantLayout::RowGroupScale
                                                       : QuantLayout::BlockScaleK16M128x4;
        auto geometry = std::make_unique<WeightGeometry>(weight_geometry(type, layout, e.shape));
        if (geometry->bytes < e.bytes || (e.kind != "bf16" && geometry->scale_offset != e.scale_offset))
            throw std::runtime_error(name + ": pack layout differs from NInfer's weight geometry");
        std::vector<std::uint8_t> payload(geometry->bytes, 0);
        std::copy_n(blob_.begin() + std::ptrdiff_t(e.offset), e.bytes, payload.begin());
        auto scales = std::make_unique<std::vector<float>>();
        if (geometry->matrix_scale_count) {
            scales->push_back(e.matrix_scale);
            std::memcpy(payload.data() + geometry->matrix_scale_offset, &e.matrix_scale, 4);
        }
        auto& slot = buffers_.emplace_back(to_device(payload));
        auto parent = std::make_unique<WeightParent>(WeightParent{
            *geometry, device_, static_cast<const std::byte*>(slot.data()), std::span<const float>(*scales)});
        Weight w = native_weight({e.shape, {{parent.get(), 0, geometry->elements}}});
        geometries_.push_back(std::move(geometry));
        scale_storage_.push_back(std::move(scales));
        parents_.push_back(std::move(parent));
        return {w, ops::LinearPolicy::A16Only};
    }

private:
    const Entry& at(const std::string& name, const char* kind) const {
        const auto& e = entries_.at(name);
        if (e.kind != kind) throw std::runtime_error(name + ": unexpected kind");
        return e;
    }

    DeviceBuffer upload(const Entry& e, std::uint64_t bytes) {
        std::vector<std::uint8_t> host(blob_.begin() + std::ptrdiff_t(e.offset),
                                       blob_.begin() + std::ptrdiff_t(e.offset + bytes));
        return to_device(host);
    }

    Device device_;
    std::vector<std::uint8_t> blob_;
    std::map<std::string, Entry> entries_;
    std::vector<DeviceBuffer> buffers_;
    std::vector<std::unique_ptr<WeightGeometry>> geometries_;
    std::vector<std::unique_ptr<std::vector<float>>> scale_storage_;
    std::vector<std::unique_ptr<WeightParent>> parents_;
};

VisionParameters load_parameters(WeightStore& s, const VisionConfig& c) {
    VisionParameters p;
    p.patch              = s.linear("vision/patch_embedding");
    p.position_embedding = s.table("vision/position_embedding");
    p.pre_norm_weight    = s.vector("vision/pre_norm_weight");
    p.pre_norm_bias      = s.vector("vision/pre_norm_bias");
    p.post_norm_weight   = s.vector("vision/post_norm_weight");
    p.post_norm_bias     = s.vector("vision/post_norm_bias");
    for (std::uint32_t i = 0; i < c.depth; ++i) {
        const auto q = "vision/layers/" + std::to_string(i) + "/";
        VisionLayerParameters l;
        l.norm1_weight = s.vector(q + "norm1_weight");
        l.norm1_bias   = s.vector(q + "norm1_bias");
        l.norm2_weight = s.vector(q + "norm2_weight");
        l.norm2_bias   = s.vector(q + "norm2_bias");
        l.query        = s.linear(q + "attention/query");
        l.key          = s.linear(q + "attention/key");
        l.value        = s.linear(q + "attention/value");
        l.output       = s.linear(q + "attention/output");
        l.query_bias   = s.vector(q + "attention/query_bias");
        l.key_bias     = s.vector(q + "attention/key_bias");
        l.value_bias   = s.vector(q + "attention/value_bias");
        l.output_bias  = s.vector(q + "attention/output_bias");
        l.fc1          = s.linear(q + "mlp/fc1");
        l.fc1_bias     = s.vector(q + "mlp/fc1_bias");
        l.fc2          = s.linear(q + "mlp/fc2");
        l.fc2_bias     = s.vector(q + "mlp/fc2_bias");
        p.layers.push_back(std::move(l));
    }
    p.merger_fc1         = s.linear("vision/merger/fc1");
    p.merger_fc2         = s.linear("vision/merger/fc2");
    p.projection         = s.linear("vision/merger/projection");
    p.output_norm_weight = s.vector("vision/output_norm_weight");
    return p;
}

std::vector<double> to_double(const std::vector<float>& v) { return {v.begin(), v.end()}; }

// ---------------------------------------------------------------------------------- metrics

struct Stat {
    double rel_l2 = 0, max_abs = 0, token_median = 0, token_p99 = 0, min_cos = 1;
};

// a, b: [rows][width]. Per-row (token) relative error and cosine give robust companions to the
// global rel_l2, which a few high-norm tokens dominate in late tower layers.
Stat compare(const std::vector<double>& a, const std::vector<float>& b, std::size_t rows, std::size_t width) {
    Stat s;
    double num = 0, den = 0;
    std::vector<double> token;
    for (std::size_t r = 0; r < rows; ++r) {
        double n = 0, d = 0, dot = 0, na = 0;
        for (std::size_t i = 0; i < width; ++i) {
            const double x = a[r * width + i], y = b[r * width + i], e = x - y;
            n += e * e;
            d += y * y;
            dot += x * y;
            na += x * x;
            s.max_abs = std::max(s.max_abs, std::abs(e));
        }
        num += n;
        den += d;
        token.push_back(d > 0 ? std::sqrt(n / d) : std::sqrt(n));
        if (d > 0 && na > 0) s.min_cos = std::min(s.min_cos, dot / std::sqrt(na * d));
    }
    s.rel_l2 = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
    std::sort(token.begin(), token.end());
    s.token_median = token[token.size() / 2];
    s.token_p99    = token[std::min(token.size() - 1, token.size() * 99 / 100)];
    return s;
}

std::vector<float> to_float(const std::vector<double>& v) { return {v.begin(), v.end()}; }

struct Failure {
    int count = 0;
    void require(bool ok, const std::string& what) {
        if (!ok) {
            ++count;
            std::printf("  FAIL %s\n", what.c_str());
        }
    }
};

// ---------------------------------------------------------------------------------- the run

struct Case {
    std::string stem;
    fs::path dir;
    std::uint32_t source_h = 0, source_w = 0;
    std::vector<std::uint8_t> source;
    PreparedImage prepared;
};

int run(const fs::path& oracle, const std::string& out_name, bool use_ij, const fs::path& pack,
        std::vector<std::string> stems, bool batch_only_extra) {
    auto& env = cuda_environment();
    auto config = default_vision_config();
    config.use_ij_pos_encoding = use_ij;
    std::printf("position table lookup: %s (oracle dir %s)\n", use_ij ? "ij (use_ij_pos_encoding=true)" : "xy (use_ij_pos_encoding=false)", out_name.c_str());
    const ProcessorConfig processor;
    std::printf("loading %s\n", pack.string().c_str());
    WeightStore store(pack, env.context.device());
    auto params        = load_parameters(store, config);
    const auto profile = describe_vision(params);
    cuda_synchronize();

    if (stems.empty())
        for (const auto& e : fs::directory_iterator(oracle / out_name))
            if (e.is_directory()) stems.push_back(e.path().filename().string());
    std::sort(stems.begin(), stems.end());

    std::map<std::string, Case> cases;
    for (const auto& stem : stems) {
        Case c;
        c.stem = stem;
        c.dir  = oracle / out_name / stem;
        const auto manifest = nlohmann::json::parse(std::ifstream(c.dir / "manifest.json"));
        c.source_h = manifest["source_size_hw"][0].get<std::uint32_t>();
        c.source_w = manifest["source_size_hw"][1].get<std::uint32_t>();
        c.source   = read_bin<std::uint8_t>(c.dir / "source_rgb_u8.bin");
        c.prepared = prepare_image(c.source.data(), c.source_h, c.source_w, processor);
        cases.emplace(stem, std::move(c));
    }

    Failure failure;

    // One encode over `group` (images laid out one after another in one prompt).
    const auto encode_group = [&](const std::vector<std::string>& group, bool taps_on) {
        std::printf("\n== encode [");
        for (const auto& g : group) std::printf(" %s", g.c_str());
        std::printf(" ]\n");
        std::vector<models::frontend::VisionItem> items;
        std::vector<std::shared_ptr<const models::frontend::PreparedMediaPayload>> payloads;
        std::size_t patches = 0, tokens = 0, prompt = 0;
        for (const auto& name : group) {
            auto& c    = cases.at(name);
            auto item  = c.prepared.item;
            item.patch_begin = patches;
            item.token_spans = {{prompt + 1, std::size_t(c.prepared.geometry.features)}};
            patches += item.patch_count;
            tokens += c.prepared.geometry.features;
            prompt += c.prepared.geometry.features + 2; // <|image_start|> ... <|image_end|>
            items.push_back(item);
            payloads.push_back(c.prepared.payload);
        }
        const auto capacity_features = std::uint32_t(tokens);
        const auto input = prepare_input(items, payloads, std::uint32_t(prompt), patches, tokens, config,
                                         capacity_features);
        const auto plan = models::vision::plan_window(input->units, 0, std::uint32_t(prompt),
                                                      capacity_features, 1);
        failure.require(plan->features == tokens, "window plan covers every image");
        models::vision::WindowUse use{1, {}, plan, true};
        const auto work = prepare_work(use, input);
        const auto& batch = work.input->batch;

        const auto capacity = plan_resources(config, profile, capacity_features, 3ULL << 30);
        DeviceBuffer workspace(env.context.device(), capacity.encoder.workspace_bytes);
        models::vision::Storage storage(env.context, capacity);
        auto output = storage.output(0, std::uint32_t(tokens));
        std::printf("  patches %zu  features %zu  workspace %.1f MiB  planned device %.1f MiB\n", patches, tokens,
                    capacity.encoder.workspace_bytes / 1048576.0, capacity.device_bytes() / 1048576.0);

        // taps (window order) for the first tower stages
        const std::vector<int> tap_layers{0, 3, 24, 49};
        std::map<std::string, DeviceBuffer> tap_buffers;
        std::map<std::string, Tensor> tap_tensors;
        EncodeTaps taps;
        if (taps_on) {
            const auto make = [&](const std::string& name, std::int32_t rows, std::int32_t cols) {
                auto& b = tap_buffers.emplace(name, DeviceBuffer(env.context.device(), std::size_t(rows) * cols * 2))
                              .first->second;
                return &tap_tensors.emplace(name, Tensor(b.span(), DType::BF16, {rows, cols})).first->second;
            };
            const auto n = std::int32_t(patches);
            taps.patch_embed = make("patch_embed", 1536, n);
            taps.ln_pre      = make("ln_pre", 1536, n);
            taps.ln_post     = make("ln_post", 1536, n);
            taps.tower_out   = make("tower_out", 6144, std::int32_t(tokens));
            for (const auto l : tap_layers) taps.layers.emplace_back(l, make("layer" + std::to_string(l), 1536, n));
        }

        const auto t0 = std::chrono::steady_clock::now();
        (void)encode_with_taps(config, params, batch, output, workspace.span(), storage.staging(),
                               env.default_execution, taps);
        CUDA_CHECK(cudaStreamSynchronize(env.default_execution.stream()));
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::printf("  encode wall %.1f ms (first call includes any lazy initialization)\n", ms);

        // Compare image by image against the oracle outputs.
        std::size_t patch_base = 0, token_base = 0;
        for (const auto& name : group) {
            auto& c = cases.at(name);
            const auto n = std::size_t(c.prepared.geometry.patch_count), f = std::size_t(c.prepared.geometry.features);
            std::printf("-- %s  grid %dx%d  patches %zu  tokens %zu\n", name.c_str(), c.prepared.geometry.grid_height,
                        c.prepared.geometry.grid_width, n, f);
            const auto layout = make_unit_layout(1, c.prepared.geometry.grid_height, c.prepared.geometry.grid_width, config,
                                           !config.use_ij_pos_encoding);

            // tower stages: mine is [hidden, n] in window order; oracle is [n, hidden] raster.
            // Pass rule for every tower stage: mine vs the exact-math (f32) oracle must not be worse
            // than 1.5x the official bf16 implementation's own deviation from it (+0.005 absolute
            // slack); stages up to layer 24, before the outlier tokens amplify rounding, must also
            // agree with the official bf16 oracle to 1.5e-2.
            const auto stage = [&](const std::string& tap, const std::string& file, bool early) {
                if (!taps_on) return;
                const auto host = from_device_bf16(tap_tensors.at(tap).data, 1536 * patches);
                std::vector<double> raster(n * 1536);
                for (std::size_t r = 0; r < n; ++r) {
                    const auto pos = std::size_t(layout.window_position[r]) + patch_base;
                    for (std::size_t d = 0; d < 1536; ++d) raster[r * 1536 + d] = host[pos * 1536 + d];
                }
                const auto ob = bf16_to_floats(read_bin<std::uint16_t>(c.dir / (file + ".bf16.bin")));
                const auto of = read_bin<float>(c.dir / (file + ".f32.bin"));
                const auto vb = compare(raster, ob, n, 1536), vf = compare(raster, of, n, 1536);
                const auto gap = compare(to_double(ob), of, n, 1536);
                std::printf("  %-12s vs bf16-oracle rel_l2 %.3e max %.3e | vs f32-oracle rel_l2 %.3e max %.3e tok-med %.2e p99 %.2e mincos %.4f | official bf16 vs f32 %.3e\n",
                            file.c_str(), vb.rel_l2, vb.max_abs, vf.rel_l2, vf.max_abs, vf.token_median, vf.token_p99, vf.min_cos, gap.rel_l2);
                failure.require(vf.rel_l2 <= 1.5 * gap.rel_l2 + 0.005, name + " " + file + " rel_l2 vs f32 within 1.5x official gap");
                if (early) failure.require(vb.rel_l2 <= 1.5e-2, name + " " + file + " rel_l2 vs bf16 oracle <= 1.5e-2");
            };
            stage("patch_embed", "patch_embed", true);
            stage("ln_pre", "ln_pre", true);
            for (const auto l : tap_layers) stage("layer" + std::to_string(l), "layer" + std::to_string(l), l <= 24);
            stage("ln_post", "ln_post", false);

            // merged tower output: oracle is channel-major (d*4+j), mine token-major (j*1536+d).
            if (taps_on) {
                const auto host = from_device_bf16(tap_tensors.at("tower_out").data, 6144 * tokens);
                const auto ob   = bf16_to_floats(read_bin<std::uint16_t>(c.dir / "tower_out.bf16.bin"));
                const auto of   = read_bin<float>(c.dir / "tower_out.f32.bin");
                std::vector<double> mine(f * 6144);
                std::vector<float> ob_t(f * 6144), of_t(f * 6144);
                for (std::size_t m = 0; m < f; ++m)
                    for (std::size_t j = 0; j < 4; ++j)
                        for (std::size_t d = 0; d < 1536; ++d) {
                            mine[m * 6144 + j * 1536 + d] = host[(token_base + m) * 6144 + j * 1536 + d];
                            ob_t[m * 6144 + j * 1536 + d] = ob[m * 6144 + d * 4 + j];
                            of_t[m * 6144 + j * 1536 + d] = of[m * 6144 + d * 4 + j];
                        }
                const auto vb = compare(mine, ob_t, f, 6144), vf = compare(mine, of_t, f, 6144);
                std::printf("  %-12s vs bf16-oracle rel_l2 %.3e max %.3e | vs f32-oracle rel_l2 %.3e max %.3e tok-med %.2e p99 %.2e mincos %.4f\n",
                            "tower_out", vb.rel_l2, vb.max_abs, vf.rel_l2, vf.max_abs, vf.token_median, vf.token_p99, vf.min_cos);
            }

            // projected image features: what replaces the <|patch|> embeddings.
            const auto host = from_device_bf16(output.data, 6656 * tokens);
            std::vector<double> mine(host.begin() + std::ptrdiff_t(token_base * 6656),
                                     host.begin() + std::ptrdiff_t((token_base + f) * 6656));
            const auto ob = bf16_to_floats(read_bin<std::uint16_t>(c.dir / "image_features.bf16.bin"));
            const auto of = read_bin<float>(c.dir / "image_features.f32.bin");
            const auto vb = compare(mine, ob, f, 6656), vf = compare(mine, of, f, 6656);
            const auto gap = compare(to_double(ob), of, f, 6656);
            std::printf("  %-12s vs bf16-oracle rel_l2 %.3e max %.3e tok-med %.2e p99 %.2e mincos %.4f\n",
                        "image_feat", vb.rel_l2, vb.max_abs, vb.token_median, vb.token_p99, vb.min_cos);
            std::printf("  %-12s vs f32-oracle  rel_l2 %.3e max %.3e tok-med %.2e p99 %.2e mincos %.4f\n",
                        "", vf.rel_l2, vf.max_abs, vf.token_median, vf.token_p99, vf.min_cos);
            std::printf("  %-12s official bf16 vs f32: rel_l2 %.3e max %.3e tok-med %.2e p99 %.2e mincos %.4f\n",
                        "", gap.rel_l2, gap.max_abs, gap.token_median, gap.token_p99, gap.min_cos);
            bool finite = true;
            for (const auto v : mine) finite &= std::isfinite(v);
            failure.require(finite, name + " finite features");
            // Yardstick: the official bf16 implementation's own deviation from exact f32 math.
            failure.require(vf.rel_l2 <= 1.5 * gap.rel_l2 + 0.01, name + " image_features rel_l2 vs f32 <= 1.5x official bf16 gap");
            failure.require(vf.token_median <= 1.5 * gap.token_median + 0.01, name + " image_features token-median error vs f32");
            failure.require(vf.token_p99 <= 1.5 * gap.token_p99 + 0.05, name + " image_features token-p99 error vs f32");
            failure.require(vf.min_cos >= gap.min_cos - 0.1, name + " image_features min token cosine vs f32");
            failure.require(vb.rel_l2 <= 0.5, name + " image_features rel_l2 vs bf16 oracle (sanity)");
            patch_base += n;
            token_base += f;
        }
    };

    if (!batch_only_extra)
        for (const auto& s : stems) {
            const bool big = cases.at(s).prepared.geometry.patch_count > 8000;
            encode_group({s}, !big);
        }
    if (stems.size() > 1) {
        std::vector<std::string> group;
        for (const auto& s : stems)
            if (cases.at(s).prepared.geometry.patch_count <= 8000) group.push_back(s);
        if (group.size() > 1) encode_group(group, true);
    }
    std::printf(failure.count ? "\nFAILED (%d checks)\n" : "\nOK\n", failure.count);
    return failure.count ? 1 : 0;
}

} // namespace

int main(int argc, char** argv) {
    fs::path root = fs::path(std::getenv("HOME")) / "projects/glimmer-port/reference-vision";
    fs::path oracle = root, pack = root / "pack";
    std::vector<std::string> stems;
    bool batch_only = false, use_ij = true;
    std::string out_name = "out";
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--oracle" && i + 1 < argc) oracle = argv[++i];
        else if (a == "--pack" && i + 1 < argc) pack = argv[++i];
        else if (a == "--batch") batch_only = true;
        else if (a == "--xy") { use_ij = false; out_name = "out_xy"; }
        else if (a == "--out-name" && i + 1 < argc) out_name = argv[++i]; // after --xy: mismatch probe
        else stems.push_back(a);
    }
    if (ninfer::test::cuda_unavailable() || !fs::exists(oracle / out_name) || !fs::exists(pack / "vision_pack.bin")) {
        std::printf("SKIP: CUDA or oracle/pack data unavailable\n");
        return 77;
    }
    try {
        return run(oracle, out_name, use_ij, pack, stems, batch_only);
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << '\n';
        return 1;
    }
}
