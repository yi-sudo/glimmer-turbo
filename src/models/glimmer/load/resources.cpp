#include "models/glimmer/load/bindings.h"

#include <algorithm>

namespace ninfer::models::glimmer::loading {

FrontendResources bind_resources(artifact::Binder& binder, const Config& config) {
    auto out = glimmer::bind_resources(binder, config.text.unpadded_vocab_size,
                                       config.vision.has_value());
    // The registered sampling pipeline has an exact top-20 candidate domain (resolved top_k is
    // validated to [1,20]), while the checkpoint recommends top_k 64: clamp the default to the
    // engine limit. top_p and temperature are unchanged.
    constexpr std::int32_t kEngineMaxTopK = 20;
    out.sampling.top_k                    = std::min(out.sampling.top_k, kEngineMaxTopK);
    if (config.draft && config.draft->dflash2 &&
        config.draft->dflash2->selector_top_k > out.text.public_token_count) {
        throw artifact::ArtifactError("DFlash2 selector_top_k exceeds public token domain");
    }
    return out;
}

} // namespace ninfer::models::glimmer::loading
