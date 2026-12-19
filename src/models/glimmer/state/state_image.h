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

// GLIMMER-TODO(M1b): the cyclic KV of the 39 sliding layers (plan_cyclic_kv_cache(39, 2048, 2, 128))
// must be planned here, contiguous with the DFlash-local region so that one persistent copy group
// covers both (see inkling2/state/context.cpp:36-44). Until then the image carries only the
// continuation hidden state and the DFlash local KV.
struct StateImageSpec {
    std::int32_t hidden = 0;
    std::optional<DFlashLocalStateSpec> dflash_local;
};

struct StateImageDeviceLayout {
    StateImageLayout images;
    StateField continuation_hidden;
    std::optional<CyclicKVCacheLayout> dflash_local;
};

[[nodiscard]] StateImageDeviceLayout plan_state_image_layout(const StateImageSpec& spec);

class StateImageViews {
public:
    StateImageViews(MemorySpan arena, const StateImageDeviceLayout& layout);

    [[nodiscard]] StateImageStorage& storage() noexcept { return storage_; }

    [[nodiscard]] const StateImageStorage& storage() const noexcept { return storage_; }

    [[nodiscard]] Tensor continuation_hidden(std::int64_t offset) const;
    [[nodiscard]] StateFieldView continuation_hidden(const Tensor& offsets) const;

    [[nodiscard]] CyclicKVCacheView* dflash_local() noexcept;
    [[nodiscard]] const CyclicKVCacheView* dflash_local() const noexcept;
    [[nodiscard]] TransferWork dflash_local_transfer_work() const;

    [[nodiscard]] LayoutRegion dflash_local_group() const { return dflash_group_.value(); }

private:
    StateImageStorage storage_;
    StateField hidden_;
    std::optional<CyclicKVCacheView> dflash_local_;
    std::optional<LayoutRegion> dflash_group_;
};

} // namespace ninfer::models::glimmer
