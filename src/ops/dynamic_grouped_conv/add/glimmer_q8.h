#pragma once

#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_runtime.h>

namespace ninfer::ops::detail::dynamic_grouped_conv::add {
// Glimmer 1.5 DFlash-2 drafter (H=6656) projections served by the split-K W8A16 MMA.
bool glimmer_q8_split_route(int hidden, int input_rows, int columns);
void launch_glimmer_q8_split(const Tensor& x, const Weight& weight, Tensor& out,
                             cudaStream_t stream);
} // namespace ninfer::ops::detail::dynamic_grouped_conv::add
