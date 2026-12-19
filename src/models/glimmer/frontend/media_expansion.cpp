#include "models/glimmer/frontend/media_expansion.h"

#include "models/glimmer/frontend/resources.h"

#include <cstdio>
#include <stdexcept>

namespace ninfer::models::glimmer {
namespace {
using models::frontend::Modality;
using models::frontend::VisionItem;

std::size_t merged(const VisionItem& item, const MediaExpansionConfig& config) {
    if (!config.merge_size) throw std::invalid_argument("media merge size must be nonzero");
    const auto cells = std::size_t(item.grid.height) * std::size_t(item.grid.width);
    const auto unit  = std::size_t(config.merge_size) * config.merge_size;
    if (item.grid.height <= 0 || item.grid.width <= 0 || cells % unit != 0)
        throw std::invalid_argument("media grid is not divisible by the spatial merge size");
    return cells / unit;
}

std::string timestamp_text(double seconds) {
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "Time: %.1fs", seconds);
    return buffer;
}

void repeat(std::string& text, std::string_view token, std::size_t count) {
    text.reserve(text.size() + token.size() * count);
    for (std::size_t i = 0; i < count; ++i) text.append(token);
}

} // namespace

std::size_t image_token_count(const VisionItem& item, const MediaExpansionConfig& config) {
    if (item.grid.temporal <= 0) throw std::invalid_argument("image grid needs a temporal extent");
    return std::size_t(item.grid.temporal) * merged(item, config);
}

std::size_t video_group_token_count(const VisionItem& item, const MediaExpansionConfig& config) {
    return merged(item, config);
}

std::vector<std::vector<text::ByteSpan>>
expand_media(RenderedChat& chat, PromptBoundaries& boundaries, std::span<const VisionItem> items,
             const MediaExpansionConfig& config) {
    if (items.size() != chat.media.size())
        throw std::logic_error("Glimmer media placeholder count mismatch");
    std::vector<std::vector<text::ByteSpan>> spans(items.size());
    std::string expanded;

    struct Edit {
        text::ByteSpan before;
        text::ByteSpan after;
    };
    std::vector<Edit> edits;
    std::size_t cursor = 0;

    for (std::size_t i = 0; i < items.size(); ++i) {
        const auto& item = items[i];
        const auto old   = chat.media[i].bytes;
        const bool video = chat.media[i].kind == MediaKind::Video;
        if (video != (item.modality == Modality::Video))
            throw std::invalid_argument("media item modality does not match its placeholder");
        if (old.begin < cursor) throw std::logic_error("Glimmer media placeholders are unordered");
        expanded.append(chat.output.text, cursor, old.begin - cursor);
        const auto after_begin = expanded.size();
        if (!video) {
            expanded.append(kImageStart);
            const auto run_begin = expanded.size();
            repeat(expanded, kImagePlaceholder, image_token_count(item, config));
            spans[i].push_back({run_begin, expanded.size()});
            expanded.append(kImageEnd);
        } else {
            const auto groups = std::size_t(item.grid.temporal);
            if (!groups || item.timestamps.size() != groups)
                throw std::invalid_argument(
                    "video needs one timestamp per temporal group of its grid");
            const auto per_group = video_group_token_count(item, config);
            expanded.append(kVideoStart);
            for (std::size_t g = 0; g < groups; ++g) {
                expanded.append(timestamp_text(item.timestamps[g]));
                const auto run_begin = expanded.size();
                repeat(expanded, kVideoPlaceholder, per_group);
                spans[i].push_back({run_begin, expanded.size()});
                expanded.append(g + 1 < groups ? kVideoFrameSeparator : kVideoEnd);
            }
        }
        edits.push_back({old, {after_begin, expanded.size()}});
        cursor = old.end;
    }
    expanded.append(chat.output.text, cursor, std::string::npos);

    const auto map = [&](std::size_t position) {
        std::size_t old_end = 0, new_end = 0;
        for (const auto& edit : edits) {
            if (position <= edit.before.begin) break;
            if (position < edit.before.end)
                throw std::logic_error("Glimmer boundary lies inside a media placeholder");
            old_end = edit.before.end;
            new_end = edit.after.end;
        }
        return new_end + (position - old_end);
    };
    for (auto& span : chat.output.literal_spans) span = {map(span.begin), map(span.end)};
    for (auto& region : chat.output.regions) {
        region.begin = map(region.begin);
        region.end   = map(region.end);
    }
    for (auto& bm : chat.output.boundary_mappings) bm.offset = map(bm.offset);
    for (auto& v : boundaries.semantic) v = map(v);
    for (auto& v : boundaries.structural) v = map(v);
    for (auto& v : boundaries.markers)
        if (v) *v = map(*v);
    if (boundaries.rewrite) boundaries.rewrite->frontier = map(boundaries.rewrite->frontier);
    for (std::size_t i = 0; i < edits.size(); ++i) chat.media[i].bytes = edits[i].after;
    chat.output.text = std::move(expanded);
    return spans;
}

} // namespace ninfer::models::glimmer
