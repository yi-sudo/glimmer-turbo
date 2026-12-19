#pragma once

#include "core/cyclic_kv_cache.h"
#include "core/state_image.h"

#include <optional>

namespace ninfer::models::glimmer {

struct DFlashLocalStateSpec {
    std::uint32_t layers   = 0;
    std::uint32_t capacity = 0;
    std::int32_t kv_heads  = 0;
    std::int32_t head_dim  = 0;
};

// Cyclic KV of the main model's sliding-window layers (compact sliding index).
struct SlidingStateSpec {
    std::uint32_t layers   = 0;
    std::uint32_t capacity = 0; // sliding_window
    std::int32_t kv_heads  = 0;
    std::int32_t head_dim  = 0;
};

// Image = continuation hidden, then the main sliding-window cyclic KV, then the optional DFlash
// local cyclic KV. Both cyclic regions are mutated in place, so they form one contiguous
// persistent-copy group that Fork/Capture/Restore copy into a new destination image.
struct StateImageSpec {
    std::int32_t hidden = 0;
    SlidingStateSpec sliding;
    std::optional<DFlashLocalStateSpec> dflash_local;
};

struct StateImageDeviceLayout {
    StateImageLayout images;
    StateField continuation_hidden;
    CyclicKVCacheLayout sliding;
    std::optional<CyclicKVCacheLayout> dflash_local;
    LayoutRegion persistent_copy;
};

[[nodiscard]] StateImageDeviceLayout plan_state_image_layout(const StateImageSpec& spec);

class StateImageViews {
public:
    StateImageViews(MemorySpan arena, const StateImageDeviceLayout& layout);

    [[nodiscard]] StateImageStorage& storage() noexcept { return storage_; }

    [[nodiscard]] const StateImageStorage& storage() const noexcept { return storage_; }

    [[nodiscard]] Tensor continuation_hidden(std::int64_t offset) const;
    [[nodiscard]] StateFieldView continuation_hidden(const Tensor& offsets) const;

    // One sliding layer (compact index) of the records selected by device I64 byte offsets.
    [[nodiscard]] CyclicKVCacheLayerView sliding_layer(std::uint32_t layer,
                                                       const Tensor& offsets) const;

    [[nodiscard]] CyclicKVCacheView* dflash_local() noexcept;
    [[nodiscard]] const CyclicKVCacheView* dflash_local() const noexcept;

    [[nodiscard]] LayoutRegion persistent_group() const noexcept { return persistent_; }

    [[nodiscard]] TransferWork persistent_transfer_work() const {
        return {.payload_bytes = persistent_.bytes, .copy_operations = 1};
    }

private:
    StateImageStorage storage_;
    StateField hidden_;
    CyclicKVCacheView sliding_;
    std::optional<CyclicKVCacheView> dflash_local_;
    LayoutRegion persistent_;
};

} // namespace ninfer::models::glimmer
