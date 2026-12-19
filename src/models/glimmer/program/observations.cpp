#include "models/glimmer/program/internal.h"

#include <algorithm>

namespace ninfer::models::glimmer::detail {

RankExecutionObservation RankProgramImpl::retirement_observation() const noexcept {
    RankExecutionObservation out;
    const auto peak = std::max(
        {resources.work.peak_used(), workspace_peak, graphs ? graphs->workspace_peak() : 0});
    out.workspace_peak_bytes   = std::max(workspace_lifetime_peak, peak);
    out.measurement_peak_bytes = peak;
    return out;
}

RankMemoryUsage RankProgramImpl::observe_resources() const {
    const auto& weights = parameters.model.storage_stats();
    RankMemoryUsage out;
    auto& a                    = out.allocations;
    a.device_weights_bytes     = weights.device_capacity_bytes;
    a.host_weights_bytes       = weights.host_capacity_bytes;
    a.registered_weights_bytes = weights.registered_host_bytes;
    a.context_device_bytes     = resources.context.size();
    a.persistent_device_bytes  = resources.persistent.size();
    a.workspace_device_bytes   = resources.workspace_storage.size();
    a.io_pinned_bytes          = resources.frame.host_storage.size() + context_counts.size() +
                        compute_actions->pinned_bytes() + context_actions->pinned_bytes();
    a.host_context_bytes = resources.host_context.size();
    const auto peak = std::max(
        {resources.work.peak_used(), workspace_peak, graphs ? graphs->workspace_peak() : 0});
    out.workspace = {resources.work.used(), std::max(workspace_lifetime_peak, peak), peak};
    if (resources.vision) {
        out.vision = resources.vision->observe();
        a.persistent_device_bytes += resources.vision->capacity().output_bytes;
        a.io_pinned_bytes += resources.vision->capacity().encoder.host_staging_bytes;
    }
    return out;
}

void RankProgramImpl::reset_measurement_peaks() noexcept {
    workspace_lifetime_peak = retirement_observation().workspace_peak_bytes;
    resources.work.reset_peak();
    if (graphs) graphs->reset_workspace_peak();
    workspace_peak = 0;
    if (resources.vision) resources.vision->reset_peaks();
}

} // namespace ninfer::models::glimmer::detail
