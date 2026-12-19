#pragma once

#include "models/glimmer/definition.h"

#include <string>

namespace ninfer::models::glimmer {

// Measurement applicability, independent of checkpoint names, object IDs, payload values and
// device addresses. This key never selects or admits an execution implementation.
[[nodiscard]] std::string prefill_signature(const ModelDefinition& model,
                                            std::uint32_t chunk = 0);

} // namespace ninfer::models::glimmer
