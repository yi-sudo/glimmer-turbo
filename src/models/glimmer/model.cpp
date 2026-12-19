#include "models/glimmer/model.h"

namespace ninfer::models::glimmer {

ModelShard::ModelShard(std::shared_ptr<const ModelDefinition> definition,
                       artifact::MaterializedArtifact backing, std::vector<BoundWeight> bound)
    : definition_(std::move(definition)), backing_(std::move(backing)), bound_(std::move(bound)) {}

ModelShard::~ModelShard() = default;

} // namespace ninfer::models::glimmer
