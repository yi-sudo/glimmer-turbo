#include "models/glimmer/frontend/processor.h"

#include "media/decode/decode.h"
#include "runtime/contract/request.h"

#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <limits>
#include <optional>
#include <stdexcept>

namespace ninfer::models::glimmer {
namespace {
namespace common = models::frontend;
using Clock      = std::chrono::steady_clock;

// PIL convert("RGB") drops alpha; transformers' image loading applies EXIF orientation.
constexpr media::decode::ImageDecodeOptions kDecodeOptions{
    .alpha                  = media::decode::AlphaComposite::Drop,
    .apply_exif_orientation = true,
    .repair_jpeg_eoi        = true,
};

[[noreturn]] void budget(std::string message) {
    throw RequestError(RequestErrorKind::MediaBudgetExceeded, std::move(message));
}

[[noreturn]] void invalid(std::string message) {
    throw RequestError(RequestErrorKind::InvalidMedia, std::move(message));
}

std::size_t mul(std::size_t a, std::size_t b) {
    if (a && b > std::numeric_limits<std::size_t>::max() / a)
        budget("Glimmer media geometry exceeds addressable capacity");
    return a * b;
}

media::decode::Policy decode_policy(const PreparationControl& control) {
    return {.checkpoint = [control] { common::check_preparation_control(control); }};
}

vision::ImageGeometry plan(std::uint32_t height, std::uint32_t width, const OwnedMedia& source,
                           const vision::ProcessorConfig& config) {
    const auto geometry = vision::plan_image(height, width, config);
    if (source.image_resize_policy == ImageResizePolicy::RejectOversized) {
        auto uncapped             = config;
        uncapped.max_image_tokens = std::numeric_limits<std::uint32_t>::max() / 4;
        if (vision::plan_image(height, width, uncapped).features > geometry.features)
            invalid("image exceeds the Glimmer Vision token cap and oversized_image is set to "
                    "'error'");
    }
    return geometry;
}

common::VisionItem item_of(const vision::ImageGeometry& g) {
    common::VisionItem item;
    item.modality    = common::Modality::Image;
    item.grid        = {1, g.grid_height, g.grid_width};
    item.patch_count = std::size_t(g.patch_count);
    return item;
}

common::VisionItem inspect_one(const OwnedMedia& source, const vision::ProcessorConfig& config,
                               const PreparationControl& control) {
    const auto image =
        media::decode::inspect_image(source.bytes, decode_policy(control), kDecodeOptions);
    if (image.height <= 0 || image.width <= 0) invalid("Glimmer image has no pixels");
    return item_of(plan(std::uint32_t(image.height), std::uint32_t(image.width), source, config));
}

common::PreparedMedia materialize(const OwnedMedia& source, const common::VisionItem& item,
                                  const vision::ProcessorConfig& config,
                                  common::MediaPreprocessCache& cache,
                                  const PreparationControl& control) {
    auto payload = cache.allocate_payload(item.patch_count, config.features_per_patch(), control);
    const auto decoded =
        media::decode::decode_image(source.bytes, decode_policy(control), kDecodeOptions);
    const auto geometry =
        vision::plan_image(std::uint32_t(decoded.height), std::uint32_t(decoded.width), config);
    if (geometry.grid_height != item.grid.height || geometry.grid_width != item.grid.width ||
        std::size_t(geometry.patch_count) != item.patch_count)
        invalid("decoded Glimmer image differs from its inspected header");
    common::check_preparation_control(control);
    vision::prepare_image_patches(decoded.rgb.data(), geometry, config, payload->patches.get());
    return {item, std::move(payload)};
}

void validate_sources(std::span<const OwnedMedia* const> sources) {
    std::size_t bytes = 0;
    for (const auto* source : sources) {
        if (source->kind != MediaKind::Image)
            invalid("Muse Glimmer video input is not supported yet");
        if (source->bytes.empty()) invalid("Glimmer image input is empty");
        if (source->bytes.size() > kMaximumPromptMediaBytes - bytes)
            budget("encoded Glimmer prompt media exceeds the request byte budget");
        bytes += source->bytes.size();
    }
}

[[noreturn]] void decode_error(const media::decode::Error& error) {
    if (error.kind() == media::decode::ErrorKind::BudgetExceeded) budget(error.what());
    invalid(std::string("cannot decode Glimmer image: ") + error.what());
}

} // namespace

Processor::Processor(vision::ProcessorConfig config, const common::FrontendOptions& options)
    : config_(config), max_context_(options.max_context), live_bytes_(options.media_live_bytes),
      cache_(std::make_shared<common::MediaPreprocessCache>(
          options.media_cache_bytes, options.media_live_bytes, options.media_preprocess_threads)) {
    digest_ = common::sha256(
        nlohmann::ordered_json::array({"glimmer_image_v1", config_.patch_size,
                                       config_.temporal_patch, config_.merge_size,
                                       config_.max_image_tokens, config_.mean, config_.std,
                                       config_.rescale_factor})
            .dump());
}

std::vector<common::VisionItem> Processor::inspect(std::span<const OwnedMedia* const> sources,
                                                   const PreparationControl& control) const {
    validate_sources(sources);
    std::vector<common::VisionItem> result;
    std::size_t cursor = 0;
    try {
        for (const auto* source : sources) {
            auto item        = inspect_one(*source, config_, control);
            item.patch_begin = cursor;
            cursor += item.patch_count;
            result.push_back(std::move(item));
        }
    } catch (const media::decode::Error& error) { decode_error(error); }
    return result;
}

MediaCacheSummary Processor::media_cache_summary() const { return cache_->stats().public_stats(); }

ProcessedMedia Processor::prepare(std::span<const OwnedMedia* const> sources,
                                  common::PrepareStats& stats,
                                  const PreparationControl& control) const {
    validate_sources(sources);
    auto permit      = cache_->acquire_request(control);
    const auto start = Clock::now();
    std::vector<common::VisionItem> items(sources.size());
    std::vector<common::PendingMedia> pending;
    pending.reserve(sources.size());
    std::vector<std::optional<common::PendingMedia>> ready(sources.size());
    std::vector<common::MediaCacheKey> keys(sources.size());
    std::atomic<bool> stopped{false};
    const PreparationControl worker{.deadline     = control.deadline,
                                    .cancellation = CancellationView([&] {
                                        return stopped.load(std::memory_order_relaxed) ||
                                               control.cancellation.requested();
                                    })};
    ProcessedMedia output;
    common::MediaCacheRequestStats cache_stats;
    std::exception_ptr error;
    const auto per_feature = std::size_t(config_.merge_size) * config_.merge_size;
    try {
        for (std::size_t i = 0; i < sources.size(); ++i) {
            const auto& source = *sources[i];
            keys[i]            = {
                common::sha256(source.bytes, [&] { common::check_preparation_control(control); }),
                common::Modality::Image};
            // A cached entry was planned without the oversized check; re-inspect when it matters.
            if (source.image_resize_policy != ImageResizePolicy::RejectOversized)
                ready[i] = cache_->find_ready(keys[i]);
            if (ready[i])
                items[i] = ready[i]->ready.item;
            else
                items[i] = inspect_one(source, config_, control);
            items[i].content_digest = keys[i].digest;
            stats.raw_patches += items[i].patch_count;
            stats.media_bytes += source.bytes.size();
            stats.vision_tokens = stats.raw_patches / per_feature;
            stats.patch_bytes   = mul(stats.raw_patches,
                                      mul(config_.features_per_patch(), sizeof(std::uint16_t)));
            if (stats.patch_bytes > live_bytes_)
                budget("Glimmer request patches exceed media live-byte capacity");
            if (stats.vision_tokens > max_context_) {
                throw RequestError(
                    RequestErrorKind::ContextLengthExceeded,
                    runtime::context_length_error_message(stats.vision_tokens, max_context_, true));
            }
            stats.attention_pairs += mul(items[i].patch_count, items[i].patch_count);
        }
        for (std::size_t i = 0; i < sources.size(); ++i) {
            if (ready[i]) {
                pending.push_back(std::move(*ready[i]));
            } else {
                pending.push_back(cache_->begin_prepare(keys[i], worker, [&, i] {
                    return materialize(*sources[i], items[i], config_, *cache_, worker);
                }));
            }
        }
        std::size_t cursor = 0;
        for (const auto& entry : pending) {
            auto media             = cache_->await(entry, control, cache_stats);
            media.item.patch_begin = cursor;
            cursor += media.item.patch_count;
            output.items.push_back(std::move(media.item));
            output.payloads.push_back(std::move(media.payload));
        }
    } catch (...) { error = std::current_exception(); }
    if (error) {
        stopped.store(true, std::memory_order_relaxed);
        for (const auto& entry : pending) {
            try {
                common::MediaCacheRequestStats discarded;
                (void)cache_->await(entry, {}, discarded);
            } catch (...) {}
        }
        try {
            std::rethrow_exception(error);
        } catch (const media::decode::Error& caught) { decode_error(caught); }
    }
    stats.media_items                   = sources.size();
    stats.media_preprocess_seconds      = std::chrono::duration<double>(Clock::now() - start).count();
    stats.media_preprocess_work_seconds = cache_stats.build_seconds;
    stats.media_cache_hits              = cache_stats.hits;
    stats.media_cache_misses            = cache_stats.misses;
    stats.media_singleflight_waits      = cache_stats.singleflight_waits;
    stats.built_patch_bytes             = cache_stats.built_patch_bytes;
    stats.reused_patch_bytes            = cache_stats.reused_patch_bytes;
    return output;
}

} // namespace ninfer::models::glimmer
