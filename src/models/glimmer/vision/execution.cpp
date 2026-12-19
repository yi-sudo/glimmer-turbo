#include "models/glimmer/vision/execution.h"

#include "core/layout.h"
#include "core/transfer.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/gelu.h"
#include "ninfer/ops/indexing.h"
#include "ninfer/ops/layer_norm.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_bias.h"
#include "ninfer/ops/residual_add.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/rope.h"
#include "ninfer/ops/softmax_attention.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace ninfer::models::glimmer::vision {
namespace {

struct MetadataLayout {
    TensorRegion positions, window_cu, full_cu, window_columns, block_columns, position_indices,
        position_weights;
};

struct Layout {
    MetadataLayout device_metadata, host_metadata;
    LayoutRegion x, y, transient, scratch;
    TensorRegion host_patches;
    std::size_t device_bytes, host_bytes;
};

MetadataLayout metadata_layout(LayoutBuilder& b, int patches, int window_segments,
                               int full_segments) {
    return {b.add_tensor(DType::I32, {patches, 2}, 256, "Vision RoPE coordinates"),
            b.add_tensor(DType::I32, {window_segments + 1}, 256, "Vision window offsets"),
            b.add_tensor(DType::I32, {full_segments + 1}, 256, "Vision image offsets"),
            b.add_tensor(DType::I32, {patches}, 256, "Vision window columns"),
            b.add_tensor(DType::I32, {patches}, 256, "Vision block columns"),
            b.add_tensor(DType::I32, {4, patches}, 256, "Vision interpolation indices"),
            b.add_tensor(DType::FP32, {4, patches}, 256, "Vision interpolation weights")};
}

ops::AttentionHeadGeometry attention_geometry(const VisionConfig& c) {
    return {dimension(c.head_dim), dimension(c.heads), dimension(c.heads)};
}

Layout layout(const VisionConfig& c, const VisionProfile& p, int features, int window_segments,
              int full_segments) {
    const auto patches = dimension(std::uint64_t(features) * patches_per_feature(c));
    const auto h       = dimension(c.hidden);
    const auto width   = dimension(c.patch_width());
    const auto merged  = dimension(c.merge_width());
    const auto mid     = dimension(c.merger_hidden);
    const auto out     = dimension(c.text_hidden);
    const auto bf16    = [](std::uint64_t rows, int columns) {
        return Tensor::metadata(DType::BF16, {dimension(rows), columns}).bytes();
    };
    const auto projection = [](const ops::LinearProfile& w, int columns, bool bias) {
        return bias ? ops::linear_bias_workspace_capacity_bytes(w.qtype, w.n, w.k, w.policy, 1,
                                                                columns)
                    : ops::linear_workspace_capacity_bytes(w.qtype, w.n, w.k, w.policy, 1, columns);
    };
    const int segments = std::min(std::max(window_segments, full_segments), patches);
    auto scratch =
        std::max({projection(p.patch, patches, false), projection(p.merger_fc1, features, false),
                  projection(p.merger_fc2, features, false),
                  projection(p.projection, features, false),
                  ops::packed_softmax_attention_workspace_capacity_bytes(attention_geometry(c), 1,
                                                                         patches, 1, segments)});
    for (const auto& layer : p.layers)
        scratch = std::max({scratch, projection(layer.query, patches, true),
                            projection(layer.key, patches, true),
                            projection(layer.value, patches, true),
                            projection(layer.output, patches, true),
                            projection(layer.fc1, patches, true),
                            projection(layer.fc2, patches, true)});

    LayoutBuilder device, host;
    Layout o;
    o.device_metadata = metadata_layout(device, patches, window_segments, full_segments);
    o.host_metadata   = metadata_layout(host, patches, window_segments, full_segments);
    o.host_patches = host.add_tensor(DType::BF16, {width, patches}, 256, "Vision input patches");
    // x: layer-norm output, later the [4096,f] adapter hidden. y: residual stream.
    // Both planes are [hidden, patches]; [6144, features] and [4096, features] fit the same bytes.
    o.x = device.add(std::max(bf16(h, patches), bf16(mid, features)), 256, "Vision norm output");
    o.y = device.add(std::max(bf16(h, patches), bf16(merged, features)), 256, "Vision residual");
    // transient: patches | q,k,v,attended | MLP hidden + update | adapter fc2 + projection.
    o.transient = device.add(
        std::max({bf16(width, patches), bf16(4ULL * h, patches),
                  bf16(std::uint64_t(c.intermediate) + h, patches),
                  bf16(std::uint64_t(mid) + out, features)}),
        256, "Vision patches, attention, MLP or adapter");
    o.scratch      = device.add(std::max<std::size_t>(1, scratch), 256, "Vision op scratch");
    o.device_bytes = device.finish(256);
    o.host_bytes   = host.finish(256);
    return o;
}

MemorySpan bytes(const Tensor& t) { return {t.data, t.bytes(), t.device}; }

void upload(const void* source, const TensorRegion& device, const TensorRegion& host,
            MemorySpan backing, MemorySpan staging, CudaExecutionView cuda) {
    const auto pinned = host.region.bind(staging);
    std::memcpy(pinned.data, source, pinned.bytes);
    copy_bytes_async(device.region.bind(backing), pinned, cuda);
}

} // namespace

models::vision::Capacity plan_resources(const VisionConfig& c, const VisionProfile& p,
                                        std::uint32_t maximum, std::size_t budget) {
    return models::vision::plan_capacity(
        budget, maximum, dimension(c.text_hidden), [&](std::uint32_t features) {
            // Every legal batch has at most one segment per patch.
            const auto patches = dimension(std::uint64_t(features) * patches_per_feature(c));
            const auto l       = layout(c, p, dimension(features), patches, patches);
            return models::vision::EncoderMemory{l.device_bytes, l.host_bytes};
        });
}

std::size_t encode_with_taps(const VisionConfig& c, const VisionParameters& p,
                             const EncoderBatch& input, Tensor& output, MemorySpan backing,
                             MemorySpan staging, CudaExecutionView cuda, const EncodeTaps& taps) {
    const auto f  = dimension(input.features);
    const auto s  = dimension(input.patches.size());
    const auto n  = dimension(std::uint64_t(f) * patches_per_feature(c));
    const auto h  = dimension(c.hidden);
    const auto ws = dimension(input.window_cu.size() - 1), fs = dimension(input.full_cu.size() - 1);
    if (!f || !s || s > f || input.window_cu.size() < 2 || input.full_cu.size() != std::size_t(s) + 1 ||
        input.window_cu.front() != 0 || input.window_cu.back() != n || input.full_cu.front() != 0 ||
        input.full_cu.back() != n || input.positions.size() != 2ULL * n ||
        input.position_indices.size() != std::size_t(n) ||
        input.position_weights.size() != std::size_t(n) ||
        input.window_columns.size() != std::size_t(n) || input.block_columns.size() != std::size_t(n))
        throw std::invalid_argument("Glimmer Vision metadata does not cover its patches");
    if (output.dtype != DType::BF16 || output.ne[0] != dimension(c.text_hidden) ||
        output.ne[1] != f || output.ne[2] != 1 || output.ne[3] != 1 || !output.is_contiguous() ||
        output.device != cuda.device() || backing.device != cuda.device() ||
        staging.device != Device::cpu() || !staging.host_pinned || p.layers.size() != c.depth ||
        p.layers.empty() || c.full_layer.size() != c.depth)
        throw std::invalid_argument("Glimmer Vision operands differ from the prepared geometry");
    const auto base = reinterpret_cast<std::uintptr_t>(backing.data);
    const auto dst  = reinterpret_cast<std::uintptr_t>(output.data);
    if (dst < base + backing.bytes && base < dst + output.bytes())
        throw std::invalid_argument("Glimmer Vision output overlaps encoder workspace");

    const int first_length = input.full_cu[1];
    bool equal             = true;
    for (int i = 0; i < s; ++i) {
        const auto length = input.full_cu[i + 1] - input.full_cu[i];
        if (length <= 0 || input.patches[i].size() != std::uint64_t(length) * c.patch_width())
            throw std::invalid_argument("Glimmer Vision image differs from its packed segment");
        equal &= length == first_length;
    }
    const auto l = layout(c, describe_vision(p), f, ws, fs);
    if (backing.bytes < l.device_bytes || staging.bytes < l.host_bytes)
        throw std::invalid_argument("Glimmer Vision workspace or staging is too small");

    const auto transient = l.transient.bind(backing);
    const auto matrix    = [&](int rows, int columns, std::size_t begin = 0) {
        return Tensor(transient.subspan(begin, transient.bytes - begin), DType::BF16,
                      {rows, columns});
    };
    auto patches              = matrix(dimension(c.patch_width()), n);
    const auto pinned_patches = l.host_patches.region.bind(staging);
    auto* patch_dst           = static_cast<std::byte*>(pinned_patches.data);
    for (const auto part : input.patches) {
        std::memcpy(patch_dst, part.data(), part.size_bytes());
        patch_dst += part.size_bytes();
    }
    copy_bytes_async(bytes(patches), pinned_patches, cuda);
    const auto& d = l.device_metadata;
    const auto& a = l.host_metadata;
    upload(input.positions.data(), d.positions, a.positions, backing, staging, cuda);
    upload(input.window_cu.data(), d.window_cu, a.window_cu, backing, staging, cuda);
    upload(input.full_cu.data(), d.full_cu, a.full_cu, backing, staging, cuda);
    upload(input.window_columns.data(), d.window_columns, a.window_columns, backing, staging, cuda);
    upload(input.block_columns.data(), d.block_columns, a.block_columns, backing, staging, cuda);
    upload(input.position_indices.data(), d.position_indices, a.position_indices, backing, staging,
           cuda);
    upload(input.position_weights.data(), d.position_weights, a.position_weights, backing, staging,
           cuda);

    auto buffer_x = Tensor(l.x.bind(backing), DType::BF16, {h, n});
    auto buffer_y = Tensor(l.y.bind(backing), DType::BF16, {h, n});
    MemoryArena scratch(l.scratch.bind(backing));
    // Patch embedding (raster order), moved to window order, plus the interpolated position table.
    ops::linear(patches, p.patch.weight, buffer_x, p.patch.policy, scratch, cuda);
    ops::scatter(buffer_x, d.window_columns.bind(backing), buffer_y, cuda);
    ops::embedding_interpolate_add(p.position_embedding, d.position_indices.bind(backing),
                                   d.position_weights.bind(backing), buffer_y, cuda);
    if (taps.patch_embed) copy_bytes_async(bytes(*taps.patch_embed), bytes(buffer_y), cuda);
    // ln_pre produces the first residual stream (buffer_x); buffer_y becomes the norm output.
    ops::layer_norm(buffer_y, p.pre_norm_weight, p.pre_norm_bias, c.norm_epsilon, buffer_x, cuda);
    Tensor residual = buffer_x, x = buffer_y;
    if (taps.ln_pre) copy_bytes_async(bytes(*taps.ln_pre), bytes(residual), cuda);
    ops::layer_norm(residual, p.layers.front().norm1_weight, p.layers.front().norm1_bias,
                    c.norm_epsilon, x, cuda);

    const auto plane = Tensor::metadata(DType::BF16, {h, n}).bytes();
    const std::array qkv{matrix(h, n), matrix(h, n, plane), matrix(h, n, 2 * plane)};
    const auto geometry = attention_geometry(c);
    const std::array<std::int32_t, 3> shape{dimension(c.head_dim), dimension(c.heads), n};
    auto q = qkv[0].view({shape[0], shape[1], shape[2]}), k = qkv[1].view({shape[0], shape[1], shape[2]}),
         v = qkv[2].view({shape[0], shape[1], shape[2]});
    auto attended         = matrix(h, n, 3 * plane);
    auto attended_heads   = attended.view({shape[0], shape[1], shape[2]});
    auto attention_update = qkv[0];
    auto mid              = matrix(dimension(c.intermediate), n);
    auto mlp_update       = matrix(h, n, mid.bytes());
    const auto scale      = 1.0F / std::sqrt(float(c.head_dim));
    const auto positions  = d.positions.bind(backing);
    const auto window_cu  = d.window_cu.bind(backing);
    const auto full_cu    = d.full_cu.bind(backing);
    for (std::size_t i = 0; i < p.layers.size(); ++i) {
        const auto& layer = p.layers[i];
        auto qv = qkv[0], kv = qkv[1], vv = qkv[2];
        ops::linear_bias(x, layer.query.weight, layer.query_bias, qv, layer.query.policy, scratch,
                         cuda);
        ops::linear_bias(x, layer.key.weight, layer.key_bias, kv, layer.key.policy, scratch, cuda);
        ops::linear_bias(x, layer.value.weight, layer.value_bias, vv, layer.value.policy, scratch,
                         cuda);
        ops::rope(positions, dimension(c.head_dim), c.rope_theta, q, k, cuda);
        if (!c.full_layer[i])
            ops::packed_softmax_attention(q, k, v, geometry, scale, window_cu, scratch,
                                          attended_heads, cuda);
        else if (equal)
            ops::packed_softmax_attention(q, k, v, geometry, scale, first_length, attended_heads,
                                          cuda);
        else
            ops::packed_softmax_attention(q, k, v, geometry, scale, full_cu, scratch,
                                          attended_heads, cuda);
        ops::linear_bias(attended, layer.output.weight, layer.output_bias, attention_update,
                         layer.output.policy, scratch, cuda);
        ops::residual_add(attention_update, residual, cuda);
        ops::layer_norm(residual, layer.norm2_weight, layer.norm2_bias, c.norm_epsilon, x, cuda);
        ops::linear_bias(x, layer.fc1.weight, layer.fc1_bias, mid, layer.fc1.policy, scratch, cuda);
        ops::gelu(mid, ops::GeluMode::Exact, cuda);
        ops::linear_bias(mid, layer.fc2.weight, layer.fc2_bias, mlp_update, layer.fc2.policy,
                         scratch, cuda);
        ops::residual_add(mlp_update, residual, cuda);
        for (const auto& [index, target] : taps.layers)
            if (std::size_t(index) == i && target)
                copy_bytes_async(bytes(*target), bytes(residual), cuda);
        if (i + 1 < p.layers.size()) {
            const auto& next = p.layers[i + 1];
            ops::layer_norm(residual, next.norm1_weight, next.norm1_bias, c.norm_epsilon, x, cuda);
        }
    }

    // ln_post, then window order -> 2x2 block order: merged token m owns columns 4m..4m+3.
    ops::layer_norm(residual, p.post_norm_weight, p.post_norm_bias, c.norm_epsilon, x, cuda);
    if (taps.ln_post) copy_bytes_async(bytes(*taps.ln_post), bytes(x), cuda);
    ops::scatter(x, d.block_columns.bind(backing), residual, cuda);
    const auto merged_width = dimension(c.merge_width());
    auto merged = Tensor(residual.view({merged_width, f}));
    if (taps.tower_out) copy_bytes_async(bytes(*taps.tower_out), bytes(merged), cuda);

    // Adapter: gelu(fc2(gelu(fc1(.)))), then the text-space projection and weightless RMSNorm.
    const auto mid_width = dimension(c.merger_hidden), out_width = dimension(c.text_hidden);
    auto hidden1 = Tensor(x.data, x.device, DType::BF16, {mid_width, f});
    ops::linear(merged, p.merger_fc1.weight, hidden1, p.merger_fc1.policy, scratch, cuda);
    ops::gelu(hidden1, ops::GeluMode::Exact, cuda);
    auto hidden2 = matrix(mid_width, f);
    ops::linear(hidden1, p.merger_fc2.weight, hidden2, p.merger_fc2.policy, scratch, cuda);
    ops::gelu(hidden2, ops::GeluMode::Exact, cuda);
    auto projected = matrix(out_width, f, hidden2.bytes());
    ops::linear(hidden2, p.projection.weight, projected, p.projection.policy, scratch, cuda);
    ops::rmsnorm(projected, p.output_norm_weight, c.output_norm_epsilon, false, output, cuda);
    return l.device_bytes;
}

std::size_t encode(const VisionConfig& c, const VisionParameters& p, const EncoderBatch& input,
                   Tensor& output, MemorySpan workspace, MemorySpan staging,
                   CudaExecutionView cuda) {
    return encode_with_taps(c, p, input, output, workspace, staging, cuda, {});
}

} // namespace ninfer::models::glimmer::vision
