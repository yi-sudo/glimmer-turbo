#pragma once
#include "ops/linear/split/dispatch.h"
#include "ops/linear/kernels/nvfp4/nvfp4_operands.h"

namespace ninfer::ops::detail::linear_split::nvfp4_n6144_k6656 {
void launch_a16(const Tensor&, const Weight&, std::span<const Tensor>, cudaStream_t);
} // namespace ninfer::ops::detail::linear_split::nvfp4_n6144_k6656
