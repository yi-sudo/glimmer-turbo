#include "models/glimmer/state/state_image.h"

#include <stdexcept>

namespace ninfer::models::glimmer {

StateImageDeviceLayout plan_state_image_layout(const StateImageSpec& spec) {
    if (!spec.sliding.layers) throw std::invalid_argument("Glimmer State needs sliding layers");
    StateImageBuilder builder;
    StateImageDeviceLayout layout;
    layout.continuation_hidden = builder.add(DType::BF16, {spec.hidden}, 1, "Continuation hidden");
    const auto& s              = spec.sliding;
    layout.sliding =
        plan_cyclic_kv_cache(builder, s.layers, s.capacity, s.kv_heads, s.head_dim);
    layout.persistent_copy = layout.sliding.group;
    if (spec.dflash_local) {
        const auto& local   = *spec.dflash_local;
        layout.dflash_local = plan_cyclic_kv_cache(builder, local.layers, local.capacity,
                                                   local.kv_heads, local.head_dim);
        layout.persistent_copy = builder.group(layout.sliding.k, layout.dflash_local->v);
    }
    layout.images = builder.finish();
    return layout;
}

StateImageViews::StateImageViews(MemorySpan backing, const StateImageDeviceLayout& layout)
    : storage_(backing, layout.images), hidden_(layout.continuation_hidden),
      sliding_(storage_, layout.sliding), persistent_(layout.persistent_copy) {
    if (layout.dflash_local) dflash_local_.emplace(storage_, *layout.dflash_local);
}

Tensor StateImageViews::continuation_hidden(std::int64_t offset) const {
    return storage_.tensor(hidden_, offset);
}

StateFieldView StateImageViews::continuation_hidden(const Tensor& offsets) const {
    return storage_.field(hidden_, offsets);
}

CyclicKVCacheLayerView StateImageViews::sliding_layer(std::uint32_t layer,
                                                      const Tensor& offsets) const {
    return sliding_.layer_view(layer, offsets);
}

CyclicKVCacheView* StateImageViews::dflash_local() noexcept {
    return dflash_local_ ? &*dflash_local_ : nullptr;
}

const CyclicKVCacheView* StateImageViews::dflash_local() const noexcept {
    return dflash_local_ ? &*dflash_local_ : nullptr;
}

} // namespace ninfer::models::glimmer
