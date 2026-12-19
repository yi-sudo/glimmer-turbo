// Glimmer DFlash-2 drafter fused q/k/v projection: one NVFP4 [4096+1024+1024, 6656] parent
// split into query (4096), key (1024) and value (1024). The drafter attention is W4A16, so only
// the A16 route is registered. An AllowA4 policy still runs A16 (more accurate, no workspace).
#include "ops/linear/split/nvfp4/shapes/n6144_k6656/launch.h"

namespace ninfer::ops::detail::linear_split::nvfp4_n6144_k6656 {
namespace {
void launch(const Tensor& x, Weights weights, std::span<const Tensor> outputs, MemoryArena*,
            cudaStream_t stream) {
    launch_a16(x, weights.first, outputs, stream);
}
} // namespace
} // namespace ninfer::ops::detail::linear_split::nvfp4_n6144_k6656

namespace ninfer::ops::detail::linear_split {
const SplitShape kNvfp4SplitN6144K6656{6144, 6656, kSplitRows<4096, 1024, 1024>,
                                       nvfp4_n6144_k6656::launch, nullptr};
} // namespace ninfer::ops::detail::linear_split
