#pragma once

#include "models/common/bindings.h"
#include "models/common/qwen/frontend/resources.h"
#include "models/glimmer/config.h"
#include "models/glimmer/weights.h"

#include <string>

namespace ninfer::models::glimmer::loading {

// GLIMMER-TODO(frontend): Qwen frontend resources are a placeholder until glimmer/frontend exists.
[[nodiscard]] qwen::FrontendResources bind_resources(artifact::Binder& binder,
                                                     const Config& config);

[[nodiscard]] AttentionWeights bind_attention(Bindings& bindings, const TextConfig& config,
                                              const std::string& prefix);
[[nodiscard]] BlockWeights bind_block(Bindings& bindings, const TextConfig& config,
                                      const std::string& prefix);
[[nodiscard]] TextWeights bind_text(Bindings& bindings, const TextConfig& config,
                                    const LoadOptions& options);

[[nodiscard]] ProposalWeights bind_proposal(Bindings& bindings, const artifact::Proposal& proposal,
                                            const TextConfig& target, const LoadOptions& options,
                                            std::uint32_t public_tokens);

} // namespace ninfer::models::glimmer::loading
