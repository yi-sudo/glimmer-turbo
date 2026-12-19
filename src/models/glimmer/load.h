#pragma once

#include "models/glimmer/model.h"

namespace ninfer::models::glimmer {

// One local materialization. The Reader remains alive until materialize_model returns;
// the definition and all resulting storage survive independently of it.
class ResolvedLoadPlan {
public:
    ResolvedLoadPlan(ResolvedLoadPlan&&) noexcept            = default;
    ResolvedLoadPlan& operator=(ResolvedLoadPlan&&) noexcept = default;
    ResolvedLoadPlan(const ResolvedLoadPlan&)                = delete;
    ResolvedLoadPlan& operator=(const ResolvedLoadPlan&)     = delete;

    [[nodiscard]] const ModelDefinition& definition() const { return *definition_; }

    [[nodiscard]] const artifact::MaterializationPlan& materialization() const {
        return materialization_;
    }

private:
    friend ResolvedLoadPlan resolve_load(const artifact::Reader&,
                                         std::shared_ptr<const ModelDefinition>, Device);
    friend std::unique_ptr<ModelShard> materialize_model(ResolvedLoadPlan&&, DeviceContext&,
                                                         const StartupObserver*);
    ResolvedLoadPlan(const artifact::Reader&, std::shared_ptr<const ModelDefinition>,
                     artifact::MaterializationPlan, std::vector<Device>);
    const artifact::Reader* reader_;
    std::shared_ptr<const ModelDefinition> definition_;
    artifact::MaterializationPlan materialization_;
    std::vector<Device> devices_;
};

[[nodiscard]] ResolvedLoadPlan resolve_load(const artifact::Reader&,
                                            std::shared_ptr<const ModelDefinition>, Device);
[[nodiscard]] std::unique_ptr<ModelShard> materialize_model(ResolvedLoadPlan&&, DeviceContext&,
                                                            const StartupObserver* = nullptr);

} // namespace ninfer::models::glimmer
