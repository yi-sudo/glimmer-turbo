#pragma once

#include "models/glimmer/definition.h"

namespace ninfer::models::glimmer {

class ResolvedLoadPlan;

// Local immutable weight storage. Borrowers finish before its backing is released.
class ModelShard {
public:
    ~ModelShard();
    ModelShard(const ModelShard&)            = delete;
    ModelShard& operator=(const ModelShard&) = delete;

    [[nodiscard]] const ModelDefinition& definition() const { return *definition_; }

    [[nodiscard]] const BoundWeight& weight(WeightId id) const { return bound_.at(id.index); }

    [[nodiscard]] ops::WeightInput input(WeightId id) const { return weight_input(bound_, id); }

    [[nodiscard]] ops::WeightInput input(WeightUseId id) const { return weight_input(bound_, id); }

    [[nodiscard]] std::span<const BoundWeight> weight_data() const { return bound_; }

    [[nodiscard]] const artifact::MaterializationStats& storage_stats() const {
        return backing_.stats();
    }

private:
    friend std::unique_ptr<ModelShard> materialize_model(ResolvedLoadPlan&&, DeviceContext&,
                                                         const StartupObserver*);
    ModelShard(std::shared_ptr<const ModelDefinition>, artifact::MaterializedArtifact,
               std::vector<BoundWeight>);

    std::shared_ptr<const ModelDefinition> definition_;
    artifact::MaterializedArtifact backing_;
    std::vector<BoundWeight> bound_;
};

} // namespace ninfer::models::glimmer
