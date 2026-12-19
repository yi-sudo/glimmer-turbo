#pragma once

// Speculative verify records of the Glimmer sliding-window layers.
//
// The main cyclic KV (one record per sliding layer in the StateImage, window W) is the committed
// history. A verify traversal of width T <= 16 must not write it: storing column j at slot
// (F+j) mod W overwrites position F+j-W, which a later round still needs when column j is
// rejected. Verify therefore attends over the read-only cyclic context plus the round's own
// temporary K/V (causal_sliding_window_attention) and leaves that temporary K/V here, one dense
// BF16 [head_dim, kv_heads, T, B] block per sliding layer. Commit appends only the accepted prefix
// of every row into its destination cyclic KV, exactly what T single-token steps would have
// written. All verify widths alias one region sized for the largest width and batch.

#include "core/layout.h"
#include "core/tensor.h"

#include <cstdint>
#include <stdexcept>

namespace ninfer::models::glimmer {

struct SwaVerifyRecordSpec {
    std::int32_t width    = 0; // largest verify width T
    std::int32_t batch    = 0; // largest verify batch B
    std::int32_t layers   = 0; // sliding layers (compact index)
    std::int32_t kv_heads = 0;
    std::int32_t head_dim = 0;
};

struct SwaVerifyRecordLayout {
    SwaVerifyRecordSpec spec;
    TensorRegion keys;   // BF16 [head_dim*kv_heads, width*batch, layers]
    TensorRegion values; // same shape
};

[[nodiscard]] inline SwaVerifyRecordLayout plan_swa_verify_records(LayoutBuilder& builder,
                                                                   const SwaVerifyRecordSpec& s) {
    if (s.width < 2 || s.width > 16 || s.batch <= 0 || s.layers <= 0 || s.kv_heads <= 0 ||
        s.head_dim <= 0)
        throw std::invalid_argument("Glimmer sliding verify records have invalid geometry");
    SwaVerifyRecordLayout out{s, {}, {}};
    out.keys   = builder.add_tensor(DType::BF16, {s.head_dim * s.kv_heads, s.width * s.batch, s.layers},
                                    256, "Glimmer sliding verify keys");
    out.values = builder.add_tensor(DType::BF16, {s.head_dim * s.kv_heads, s.width * s.batch, s.layers},
                                    256, "Glimmer sliding verify values");
    return out;
}

// Records of one verify width. layer() returns the leading dense [D,Hkv,T,B] block of a layer.
class SwaVerifyRecords {
public:
    struct Layer {
        Tensor keys;
        Tensor values;
    };

    SwaVerifyRecords() = default;
    SwaVerifyRecords(MemorySpan backing, const SwaVerifyRecordLayout& layout, std::int32_t width)
        : spec_(layout.spec), width_(width), keys_(layout.keys.bind(backing)),
          values_(layout.values.bind(backing)) {
        if (width < 2 || width > spec_.width)
            throw std::invalid_argument("Glimmer sliding verify width exceeds its records");
    }

    [[nodiscard]] std::int32_t width() const noexcept { return width_; }

    [[nodiscard]] Layer layer(std::uint32_t compact_layer, std::int32_t batch) const {
        if (batch <= 0 || batch > spec_.batch ||
            compact_layer >= static_cast<std::uint32_t>(spec_.layers))
            throw std::invalid_argument("Glimmer sliding verify record is outside its capacity");
        const auto shape = std::initializer_list<std::int32_t>{spec_.head_dim, spec_.kv_heads,
                                                               width_, batch};
        return {block(keys_, compact_layer, batch, shape), block(values_, compact_layer, batch, shape)};
    }

private:
    [[nodiscard]] Tensor block(const Tensor& all, std::uint32_t layer, std::int32_t batch,
                               std::initializer_list<std::int32_t> shape) const {
        const auto stride = std::size_t(all.nb[2]);
        const auto bytes  = std::size_t(spec_.head_dim) * spec_.kv_heads * width_ * batch *
                           dtype_size(DType::BF16);
        auto* base = static_cast<std::uint8_t*>(all.data) + stride * layer;
        return Tensor({base, bytes, all.device}, DType::BF16, shape);
    }

    SwaVerifyRecordSpec spec_{};
    std::int32_t width_ = 0;
    Tensor keys_, values_;
};

} // namespace ninfer::models::glimmer
