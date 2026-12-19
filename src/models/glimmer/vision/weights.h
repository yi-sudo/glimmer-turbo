#pragma once

// Logical weight identities and prepared (execution) parameters of the Glimmer vision component.
// The logical names (binding.cpp) are the converter contract; see notes/vision-contract.md.
#include "models/common/weights.h"
#include "models/glimmer/vision/config.h"
#include "ninfer/ops/projection_weights.h"
#include "ninfer/ops/weight_input.h"

#include <optional>
#include <vector>

namespace ninfer::models {
class Bindings;
}

namespace ninfer::models::glimmer::vision {

struct VisionLayerWeights {
    WeightId norm1_weight, norm1_bias, norm2_weight, norm2_bias;
    WeightId query, key, value, query_bias, key_bias, value_bias;
    WeightId output, output_bias;
    WeightId fc1, fc1_bias, fc2, fc2_bias;
};

struct VisionWeights {
    WeightId patch_embedding, position_embedding;
    WeightId pre_norm_weight, pre_norm_bias, post_norm_weight, post_norm_bias;
    std::vector<VisionLayerWeights> layers;
    WeightId merger_fc1, merger_fc2, projection;
    WeightId output_norm_weight; // all-ones [text_hidden]: the weightless perception RMSNorm
};

// Declares every vision parameter on `bindings` (names, shapes, formats, uses) and returns ids.
[[nodiscard]] VisionWeights bind_vision(Bindings&, const VisionConfig&);

using LinearParameters = ops::SingleProjectionWeight;

struct VisionLayerParameters {
    Tensor norm1_weight, norm1_bias, norm2_weight, norm2_bias;
    LinearParameters query, key, value, output, fc1, fc2;
    Tensor query_bias, key_bias, value_bias, output_bias, fc1_bias, fc2_bias;
};

struct VisionParameters {
    LinearParameters patch, merger_fc1, merger_fc2, projection;
    Tensor position_embedding;
    Tensor pre_norm_weight, pre_norm_bias, post_norm_weight, post_norm_bias, output_norm_weight;
    std::vector<VisionLayerParameters> layers;
};

struct VisionLayerProfile {
    ops::LinearProfile query, key, value, output, fc1, fc2;
};

struct VisionProfile {
    ops::LinearProfile patch, merger_fc1, merger_fc2, projection;
    std::vector<VisionLayerProfile> layers;
};

[[nodiscard]] inline VisionProfile describe_vision(const VisionParameters& p) {
    VisionProfile out{ops::linear_profile(p.patch), ops::linear_profile(p.merger_fc1),
                      ops::linear_profile(p.merger_fc2), ops::linear_profile(p.projection), {}};
    for (const auto& l : p.layers)
        out.layers.push_back({ops::linear_profile(l.query), ops::linear_profile(l.key),
                              ops::linear_profile(l.value), ops::linear_profile(l.output),
                              ops::linear_profile(l.fc1), ops::linear_profile(l.fc2)});
    return out;
}

// Prepares execution parameters from a loaded model. `Shard` is the family's ModelShard: it must
// provide `ops::WeightInput input(WeightUseId) const` and `const BoundWeight& weight(WeightId) const`
// (the interface Inkling2's parameter preparation uses).
template <class Shard>
[[nodiscard]] VisionParameters prepare_vision_parameters(const Shard& model, const VisionWeights& w) {
    const auto linear = [&](WeightId id) {
        const auto input = model.input(WeightUseId{id, 0});
        return ops::prepare_linear_weight({&input, 1});
    };
    const auto tensor = [&](WeightId id) { return parameter_tensor(model.weight(id)); };
    VisionParameters out{linear(w.patch_embedding), linear(w.merger_fc1), linear(w.merger_fc2),
                         linear(w.projection),      tensor(w.position_embedding),
                         tensor(w.pre_norm_weight), tensor(w.pre_norm_bias),
                         tensor(w.post_norm_weight), tensor(w.post_norm_bias),
                         tensor(w.output_norm_weight), {}};
    out.layers.reserve(w.layers.size());
    for (const auto& l : w.layers)
        out.layers.push_back({tensor(l.norm1_weight), tensor(l.norm1_bias), tensor(l.norm2_weight),
                              tensor(l.norm2_bias), linear(l.query), linear(l.key), linear(l.value),
                              linear(l.output), linear(l.fc1), linear(l.fc2), tensor(l.query_bias),
                              tensor(l.key_bias), tensor(l.value_bias), tensor(l.output_bias),
                              tensor(l.fc1_bias), tensor(l.fc2_bias)});
    return out;
}

} // namespace ninfer::models::glimmer::vision
