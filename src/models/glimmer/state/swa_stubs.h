#pragma once

// Placeholders for the speculative-verify half of the Glimmer sliding-window state. The main cyclic
// KV (39 layers, W=2048, Hkv=2, D=128) is real and lives in the StateImage (state/state_image.*);
// what remains exists only so that the family compiles; every entry point throws std::logic_error,
// and startup rejects speculative backends so none is reachable.
//
// GLIMMER-TODO(M2): replace by the real design (see notes/family-diff.md, sections 2 and 3):
//   * per-width verify records (K/V [128, 2, W, B] per sliding layer, widths 2..16)
//   * accepted-prefix commit fold of the verify records into the cyclic KV
// The pattern to transplant is inkling2: state/context.cpp, execution/batch.h RecordWindow and
// program/commit.cpp:86-136.

#include "core/device.h"
#include "core/tensor.h"

#include <cstdint>
#include <stdexcept>

namespace ninfer::models::glimmer {

struct SwaVerifyRecordSpec {
    std::int32_t width = 0; // largest verify width W
};

// GLIMMER-TODO(M2): verify records for one width; empty placeholder.
struct SwaVerifyRecords {};

// GLIMMER-TODO(M2): fold the accepted prefix of the verify records into the cyclic KV.
class SwaCommitFold {
public:
    void execute(const Tensor& /*source_offsets*/, const Tensor& /*destination_offsets*/,
                 const Tensor& /*accepted_columns*/, CudaExecutionView /*execution*/) const {
        // GLIMMER-TODO(M2): sliding-window verify-record commit fold
        throw std::logic_error("glimmer: sliding-window commit fold not implemented");
    }
};

} // namespace ninfer::models::glimmer
