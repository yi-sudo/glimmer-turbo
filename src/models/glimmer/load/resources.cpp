#include "models/glimmer/load/bindings.h"

namespace ninfer::models::glimmer::loading {

FrontendResources bind_resources(artifact::Binder& binder, const Config& config) {
    auto out = glimmer::bind_resources(binder, config.text.unpadded_vocab_size,
                                       config.vision.has_value());
    if (config.draft && config.draft->dflash2 &&
        config.draft->dflash2->selector_top_k > out.text.public_token_count) {
        throw artifact::ArtifactError("DFlash2 selector_top_k exceeds public token domain");
    }
    return out;
}

} // namespace ninfer::models::glimmer::loading
