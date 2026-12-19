#pragma once
#include "ops/linear/kernels/nvfp4/nvfp4_launch.h"
#include "ops/linear/kernels/nvfp4/nvfp4_a4_plan.h"

namespace ninfer::ops::detail {
struct Nvfp4LinearShape {
    std::int32_t n, k;
    Nvfp4Launch a16;
    void (*a4)(const Tensor&, const Weight&, Tensor&, Nvfp4A4Workspace, cudaStream_t);
    bool (*uses_a4)(std::int32_t min_tokens, std::int32_t max_tokens);
    // Maximum over the interval, including routes that need less storage at larger T.
    std::size_t (*partial_capacity_bytes)(std::int32_t min_tokens,
                                          std::int32_t max_tokens) = nullptr;
};

extern const Nvfp4LinearShape kNvfp4N12288K4096;
extern const Nvfp4LinearShape kNvfp4N4096K6144;
extern const Nvfp4LinearShape kNvfp4N14336K5120;
extern const Nvfp4LinearShape kNvfp4N16384K5120;
extern const Nvfp4LinearShape kNvfp4N28672K5120;
extern const Nvfp4LinearShape kNvfp4N34816K5120;
extern const Nvfp4LinearShape kNvfp4N5120K6144;
extern const Nvfp4LinearShape kNvfp4N5120K14336;
extern const Nvfp4LinearShape kNvfp4N5120K17408;
extern const Nvfp4LinearShape kNvfp4GlimmerN4096K6656;
extern const Nvfp4LinearShape kNvfp4GlimmerN256K6656;
extern const Nvfp4LinearShape kNvfp4GlimmerN6656K4096;
extern const Nvfp4LinearShape kNvfp4GlimmerN19968K6656;
extern const Nvfp4LinearShape kNvfp4GlimmerN6656K19968;
extern const Nvfp4LinearShape kNvfp4GlimmerN202112K6656;
extern const Nvfp4LinearShape kNvfp4GlimmerN6656K33280;
extern const Nvfp4LinearShape kNvfp4GlimmerN1024K6656;
} // namespace ninfer::ops::detail
