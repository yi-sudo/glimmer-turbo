#pragma once

#include "models/common/vision/resources.h"
#include "models/glimmer/vision/control.h"
#include "models/glimmer/vision/weights.h"

namespace ninfer::models::glimmer::vision {

// Capacity for up to `maximum_features` merged tokens within `memory_budget` device bytes.
[[nodiscard]] models::vision::Capacity plan_resources(const VisionConfig&, const VisionProfile&,
                                                      std::uint32_t maximum_features,
                                                      std::size_t memory_budget);

// Runs patch embedding, the 50-layer tower, the pixel-shuffle merge and the adapter/projection.
// `output` is BF16 [text_hidden, features]: the final perception-normalized rows that replace the
// placeholder token embeddings (no embedding scale). Returns the workspace bytes used.
[[nodiscard]] std::size_t encode(const VisionConfig&, const VisionParameters&, const EncoderBatch&,
                                 Tensor& output, MemorySpan workspace, MemorySpan staging,
                                 CudaExecutionView);

// Debug taps for acceptance tests: when non-null, receives a copy of the named stage (BF16
// [hidden, patches] in WINDOW order, i.e. the order the tower runs in) after the stage completes. Not used in production.
struct EncodeTaps {
    Tensor* patch_embed = nullptr; // after patch embedding + position table
    Tensor* ln_pre      = nullptr;
    std::vector<std::pair<int, Tensor*>> layers; // residual stream after layer i
    Tensor* ln_post     = nullptr;
    Tensor* tower_out   = nullptr; // BF16 [6144, features], merged order
};
[[nodiscard]] std::size_t encode_with_taps(const VisionConfig&, const VisionParameters&,
                                           const EncoderBatch&, Tensor& output, MemorySpan workspace,
                                           MemorySpan staging, CudaExecutionView,
                                           const EncodeTaps&);

} // namespace ninfer::models::glimmer::vision
