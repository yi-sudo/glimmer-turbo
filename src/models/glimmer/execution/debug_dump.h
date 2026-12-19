#pragma once

// Test-only activation dump for comparison against the reference oracle
// (~/projects/glimmer-port/reference, compare.py). Enabled only when the environment variable
// NINFER_GLIMMER_DUMP names an output .safetensors path. Off by default; when off every entry is a
// cheap check and no device synchronization happens.
//
// Arrays (fp32, rows = absolute positions in increasing order):
//   embed_out, resid.N, final_norm             rows = NINFER_GLIMMER_DUMP_POS_RESID (or all seen)
//   L{N}.<branch> for layers 0..3              rows = NINFER_GLIMMER_DUMP_POS_DEBUG (or all seen)
//   logits_raw_last, logits_final_last         last prompt position, unpadded vocabulary
//   positions_resid, positions_debug           I32
// Position lists are comma separated integers or ranges "a-b" (inclusive). The file is written
// when the first sampled logits after a prefill are captured (the prompt's last position).

#include "core/device.h"
#include "core/tensor.h"

#include <cstdint>

namespace ninfer::models::glimmer::execution::debug {

[[nodiscard]] bool enabled();

// value is BF16 [C, T] (T columns; any column stride), positions is Device I32 [T] with the
// absolute position of each column. host_scale multiplies the values on the host (used to report
// q after the qk_scale_factor that the engine folds into the softmax scale).
void capture(const char* name, const Tensor& value, const Tensor& positions,
             CudaExecutionView execution, float host_scale = 1.0F);

// Logits of the last prompt position ([rows] first entries of a BF16/FP32 vector): raw head output
// first, then the final (multiplied, softcapped) logits, which also writes the file. Later calls
// are ignored.
void capture_logits_raw(const Tensor& raw, std::int32_t rows, CudaExecutionView execution);
void capture_logits_final(const Tensor& final, std::int32_t rows, CudaExecutionView execution);

// Test-only drafter dump: when NINFER_GLIMMER_DRAFT_DUMP names a directory, the first value seen
// under each name is synchronized and written as <dir>/<name>.<f32|i32> (BF16 widened to FP32)
// with its shape in <name>.shape. Use eager execution (no CUDA graph). Off: one cheap check.
void draft_capture(const char* name, const Tensor& value, CudaExecutionView execution);

// Test-only: with NINFER_GLIMMER_DUMP_EMBED naming a directory, every sequence-update chunk writes
// the residual stream entering layer 0 (token rows after embed_norm, vision rows scattered) to
// <dir>/embed_<first position>_<columns>.bin: i32 rows, i32 columns, i32 positions[columns], then
// BF16 [columns][rows]. Synchronizes the execution stream; off by default.
[[nodiscard]] bool embed_dump_enabled();
void dump_embeddings(const Tensor& value, const Tensor& positions, CudaExecutionView execution);

// Layer branches are dumped for layers [0, kBranchLayers).
inline constexpr std::uint32_t kBranchLayers = 4;

} // namespace ninfer::models::glimmer::execution::debug
