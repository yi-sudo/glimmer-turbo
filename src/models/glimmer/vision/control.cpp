#include "models/glimmer/vision/control.h"

#include "models/glimmer/vision/geometry.h"

#include <algorithm>

namespace ninfer::models::glimmer::vision {

PreparedImage prepare_image(const std::uint8_t* rgb, std::uint32_t height, std::uint32_t width,
                            const ProcessorConfig& processor) {
    PreparedImage out;
    out.geometry = plan_image(height, width, processor);
    out.payload  = std::make_shared<models::frontend::PreparedMediaPayload>();
    const auto elements = std::size_t(out.geometry.patch_count) * processor.features_per_patch();
    out.payload->patches.reset(new std::uint16_t[elements]);
    out.payload->patch_elements    = elements;
    out.payload->features_per_patch = processor.features_per_patch();
    prepare_image_patches(rgb, out.geometry, processor, out.payload->patches.get());
    out.item.modality    = models::frontend::Modality::Image;
    out.item.grid        = {1, out.geometry.grid_height, out.geometry.grid_width};
    out.item.patch_count = std::size_t(out.geometry.patch_count);
    return out;
}

std::uint64_t patches_per_feature(const VisionConfig& c) noexcept { return c.patches_per_feature(); }

std::vector<models::vision::Unit> units(std::span<const models::frontend::VisionItem> items,
                                        const VisionConfig& c) {
    std::vector<models::vision::Unit> out;
    out.reserve(items.size());
    for (const auto& item : items) {
        const auto& g = item.grid;
        if (item.modality != models::frontend::Modality::Image || g.temporal != 1 ||
            g.height <= 0 || g.width <= 0 || !c.merge_size || g.height % c.merge_size ||
            g.width % c.merge_size || item.token_spans.size() != 1)
            throw std::invalid_argument(
                "Glimmer Vision requires one merge-aligned grid per image (video is not supported)");
        const auto patches = dimension(std::uint64_t(g.height) * g.width);
        const auto& span   = item.token_spans.front();
        if (item.patch_count != std::size_t(patches) ||
            span.count != patches / patches_per_feature(c) || span.begin > INT32_MAX)
            throw std::invalid_argument(
                "Glimmer Vision image grid differs from its patch or token span");
        out.push_back({static_cast<std::uint32_t>(out.size()), 0, 0,
                       static_cast<std::uint32_t>(patches), static_cast<std::uint32_t>(span.begin),
                       static_cast<std::uint32_t>(span.count), std::uint64_t(patches) * patches});
    }
    return out;
}

EncoderBatch prepare_batch(const ExecutionInput& input, const models::vision::WindowPlan& plan) {
    EncoderBatch out;
    out.features = plan.features;
    const auto n = dimension(std::uint64_t(plan.features) * patches_per_feature(input.config));
    out.patches.reserve(plan.placements.size());
    out.positions.resize(2ULL * n);
    out.window_columns.reserve(n);
    out.block_columns.resize(n);
    out.position_indices.resize(n);
    out.position_weights.resize(n);
    out.window_cu.push_back(0);
    out.full_cu.push_back(0);
    std::int32_t base = 0;
    for (const auto& placement : plan.placements) {
        const auto& unit = plan.units.at(placement.unit);
        const auto& g    = input.items.at(unit.item).grid;
        const auto layout = make_unit_layout(g.temporal, g.height, g.width, input.config,
                                            !input.config.use_ij_pos_encoding);
        if (std::uint32_t(layout.patches) != unit.patches)
            throw std::logic_error("Glimmer Vision unit differs from its grid");
        out.patches.push_back(input.payloads.at(unit.item)->span());
        for (std::int32_t pos = 0; pos < layout.patches; ++pos) {
            out.positions[base + pos]                    = layout.rope_axis0[pos];
            out.positions[std::size_t(n) + base + pos]   = layout.rope_axis1[pos];
            out.block_columns[base + pos] = base + layout.block_position[layout.window_index[pos]];
            out.position_indices[base + pos] = layout.table_rows[pos];
            out.position_weights[base + pos] = layout.table_weights[pos];
        }
        for (std::int32_t raster = 0; raster < layout.patches; ++raster)
            out.window_columns.push_back(base + layout.window_position[raster]);
        for (const auto length : layout.window_lengths)
            out.window_cu.push_back(out.window_cu.back() + length);
        for (const auto length : layout.frame_lengths)
            out.full_cu.push_back(out.full_cu.back() + length);
        base += layout.patches;
    }
    out.max_segments = std::uint32_t(std::max(out.window_cu.size(), out.full_cu.size()) - 1);
    return out;
}

std::shared_ptr<const ExecutionInput>
prepare_input(std::span<const models::frontend::VisionItem> items,
              std::span<const std::shared_ptr<const models::frontend::PreparedMediaPayload>> payloads,
              std::uint32_t prompt_tokens, std::uint64_t raw_patches, std::uint64_t vision_tokens,
              const VisionConfig& config, std::uint32_t capacity) {
    if (payloads.size() != items.size())
        throw std::invalid_argument("Glimmer Vision input has incomplete media payloads");
    auto out      = std::make_shared<ExecutionInput>();
    out->config   = config;
    out->payloads.assign(payloads.begin(), payloads.end());
    out->items.assign(items.begin(), items.end());
    out->units = units(out->items, config);
    models::vision::validate_units(out->units, capacity, prompt_tokens);

    std::size_t patches = 0, features = 0;
    const auto width = config.patch_width();
    for (const auto& unit : out->units) {
        const auto& item    = out->items[unit.item];
        const auto& payload = out->payloads[unit.item];
        if (!payload || item.patch_begin != patches || payload->features_per_patch != width ||
            payload->span().size() != std::uint64_t(unit.patches) * width)
            throw std::invalid_argument("Glimmer Vision patch payload differs from its media grid");
        patches += unit.patches;
        features += unit.features;
    }
    if (patches != raw_patches || features != vision_tokens)
        throw std::invalid_argument("Glimmer Vision metadata does not cover its prepared prompt");
    return out;
}

Work prepare_work(models::vision::WindowUse use, std::shared_ptr<const ExecutionInput> source) {
    Work out{std::move(use), {}};
    if (!out.window.produce) return out;
    if (!source) throw std::logic_error("Glimmer Vision production has no prepared input");
    auto batch = prepare_batch(*source, *out.window.plan);
    out.input  = std::make_shared<WindowInput>(WindowInput{std::move(batch), std::move(source)});
    return out;
}

} // namespace ninfer::models::glimmer::vision
