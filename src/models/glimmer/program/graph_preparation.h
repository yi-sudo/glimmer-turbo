#pragma once

#include "models/common/graph_preparation.h"
#include "ninfer/types.h"

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace ninfer::models::glimmer {
namespace execution {
class Parameters;
}

struct GraphPreparationPlan {
    std::vector<std::uint32_t> target_widths;
    friend bool operator==(const GraphPreparationPlan&, const GraphPreparationPlan&) = default;
};

struct GraphCalibration {
    GraphPreparationPlan plan;
    GraphMemorySummary memory;
};

[[nodiscard]] GraphPreparationPlan describe_graph_preparation(const EngineOptions&,
                                                              std::span<const std::uint32_t> = {});
// The loaded model outlives calibration. No probe resources survive this call.
[[nodiscard]] GraphCalibration calibrate_graphs(const execution::Parameters&, DeviceContext&,
                                                const EngineOptions&,
                                                std::span<const std::uint32_t> = {});

} // namespace ninfer::models::glimmer
