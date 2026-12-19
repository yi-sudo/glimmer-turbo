#include "models/glimmer/startup.h"
#include "models/glimmer/execution/profile.h"
#include "models/glimmer/measurement.h"
#include "core/platform.h"

#include <algorithm>

namespace ninfer::models::glimmer {
Startup::Startup(const artifact::Reader& definition_source, const artifact::Reader& rank_source,
                 const EngineOptions& options, Device device)
    : reader_(rank_source), definition_(read_definition(definition_source, load_options(options))),
      architecture_(definition_->config().text.architecture) {
    if (options.deployment) {
        const auto& deployment = *options.deployment;
        const auto& parallel   = deployment.parallel;
        if (deployment.ranks.size() != 1 || parallel.tp != 1 || parallel.ep != 1 ||
            parallel.dp != 1 || parallel.pp != 1 || parallel.adp != 1)
            throw std::invalid_argument(
                "Glimmer model preparation supports one rank with TP=EP=DP=PP=ADP=1");
    }
    profile       = execution::describe_model(*definition_);
    auto resident = resolve_load(reader_, definition_, device);
    placements_.push_back({WeightPlacement::Resident,
                           resident.materialization().device_capacity_bytes,
                           resident.materialization().host_capacity_bytes});
}

std::optional<Startup::ExecutionPlan>
Startup::plan(DeviceContext& device, const EngineOptions& options, WeightPlacement placement,
              std::size_t available, std::size_t available_host_bytes,
              std::span<const std::uint32_t> target_widths) const {
    using runtime::resolve_context_capacity;
    if (placement != WeightPlacement::Resident) return {};
    auto trial = options;
    const auto chunk =
        std::min(options.max_context, options.prefill_chunk ? options.prefill_chunk : 1024U);
    trial.prefill_chunk          = chunk;
    const auto& policy           = options.context_capacity;
    constexpr bool shared_memory = NINFER_SHARED_PHYSICAL_MEMORY != 0;
    auto planner                 = make_sequence_planner(profile, device, trial, target_widths);
    const auto& capacity_plan    = planner.capacity_plan();
    const auto required_context  = policy.mode == ContextCapacityMode::Explicit
                                       ? runtime::ContextCapacity{policy.explicit_bytes}
                                       : capacity_plan.minimum_capacity();
    const auto required_bytes    = capacity_plan.reservation_bytes(required_context) +
                                (shared_memory ? capacity_plan.control_bytes(required_context) : 0);
    if (required_bytes > available) return std::nullopt;
    auto resolution = resolve_context_capacity(policy, capacity_plan, available,
                                               available_host_bytes, shared_memory);
    return ExecutionPlan{std::move(planner).finalize(resolution.capacity()),
                         resolution,
                         placement,
                         chunk,
                         {{target_widths.begin(), target_widths.end()}}};
}

std::vector<std::uint32_t> Startup::narrow_target_widths(const EngineOptions& options,
                                                         WeightPlacement placement) const {
    if (!options.use_cuda_graph ||
        options.speculative.length_policy != SpeculativeLengthPolicy::Adaptive ||
        !is_masked_draft_backend(options.speculative.backend) ||
        options.speculative.draft_tokens < 5)
        return {};
    const auto full_width = options.speculative.draft_tokens + 1;
    (void)placement;
    return std::vector{4U, full_width};
}

std::size_t Startup::upper_context_bytes(DeviceContext& device, const EngineOptions& options,
                                         const ExecutionPlan& candidate, std::size_t available,
                                         std::size_t available_host_bytes) const {
    // Resolve the full-width layout before charging graph memory.
    const auto baseline =
        plan(device, options, candidate.placement, available, available_host_bytes);
    return baseline ? baseline->capacity.device_bytes : 0;
}

std::unique_ptr<ModelShard> Startup::materialize(DeviceContext& device, WeightPlacement placement,
                                                 const StartupObserver& observer) {
    (void)placement;
    auto resolved = resolve_load(reader_, definition_, device.device());
    return materialize_model(std::move(resolved), device, &observer);
}

qwen::Frontend Startup::frontend(const EngineOptions& options) const {
    return qwen::make_frontend(definition_->resources(),
                               {.chat_template_path       = options.chat_template_path,
                                .grammar_cache_bytes      = options.grammar_cache_bytes,
                                .vision_enabled           = options.enable_vision,
                                .max_context              = options.max_context,
                                .media_cache_bytes        = options.media_cache_bytes,
                                .media_live_bytes         = options.media_live_bytes,
                                .media_preprocess_threads = options.media_preprocess_threads},
                               default_sampling(architecture_));
}

GraphPreparationPlan Startup::graph_plan(const EngineOptions& options,
                                         const ExecutionPreparation& preparation) const {
    return describe_graph_preparation(options, preparation.target_widths);
}

Startup::Calibration Startup::calibrate(const execution::Parameters& parameters,
                                        DeviceContext& device, const EngineOptions& options,
                                        const ExecutionPreparation& preparation) const {
    return calibrate_graphs(parameters, device, options, preparation.target_widths);
}

std::string Startup::prefill_signature(const ExecutionPreparation&,
                                       std::uint32_t chunk) const {
    return glimmer::prefill_signature(*definition_, chunk);
}

} // namespace ninfer::models::glimmer
