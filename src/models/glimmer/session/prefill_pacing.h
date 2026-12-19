#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace ninfer::models::glimmer::detail {

// Paces a long prompt prefill while other sequences are decoding.
//
// The engine alternates one decode round with one prefill step, so every decoding sequence waits
// for each prefill step. Global-attention cost per prefill token grows with the context already in
// the KV cache: a 1024-token step takes ~130 ms at the start of a prompt and ~375 ms at 250k
// tokens, which leaves decoders at ~3 tokens/s for the whole prefill. For a prefill whose
// remaining work is long (`pace_min`), and only while another sequence is decoding, the pacer
//   (1) lets decode rounds own the device for (1 - share) / share of each prefill step's measured
//       duration before the next prefill step starts, and
//   (2) shortens a step whose predicted duration exceeds `slice`.
// Short prompts, and any prefill with no decoder waiting, run exactly as before.
//
// Chunk boundaries do not change results (prefill is chunking-invariant), so pacing only moves
// time between requests.
//
// NINFER_GLIMMER_PREFILL_SHARE      device share of a paced prefill, (0, 1]; 1 disables waiting.
// NINFER_GLIMMER_PREFILL_SLICE_MS   target duration of a paced step; 0 disables shortening.
// NINFER_GLIMMER_PREFILL_PACE_MIN_MS  minimum predicted prefill time that is paced.
// NINFER_GLIMMER_PREFILL_LOG        log every prefill step's measured duration to stderr.
class PrefillPacer {
public:
    using Clock = std::chrono::steady_clock;

    static constexpr std::uint32_t kAlignment = 128;
    static constexpr std::uint32_t kMinTokens = 256;

    PrefillPacer() {
        share_    = std::clamp(read("NINFER_GLIMMER_PREFILL_SHARE", 0.5), 0.05, 1.0);
        slice_ms_ = std::max(0.0, read("NINFER_GLIMMER_PREFILL_SLICE_MS", 0.0));
        pace_ms_  = std::max(0.0, read("NINFER_GLIMMER_PREFILL_PACE_MIN_MS", 1000.0));
        log_      = std::getenv("NINFER_GLIMMER_PREFILL_LOG") != nullptr;
    }

    [[nodiscard]] bool enabled() const noexcept { return share_ < 1.0 || slice_ms_ > 0.0; }

    // Predicted device time of one step of `tokens` tokens after `context` cached tokens.
    // Measured on RTX PRO 6000 (SM120), BF16 KV, one sequence; linear in context for each size.
    [[nodiscard]] static double predict_ms(std::uint32_t tokens, std::uint32_t context) noexcept {
        struct Point {
            double tokens, base_ms, per_kcontext_ms;
        };
        static constexpr std::array<Point, 5> table{{{256, 43.8, 0.352},
                                                     {512, 70.5, 0.580},
                                                     {1024, 126.1, 1.000},
                                                     {2048, 242.6, 1.830},
                                                     {4096, 446.0, 3.890}}};
        const double t = std::max(1.0, double(tokens));
        const double k = double(context) / 1024.0;
        if (t <= table.front().tokens) {
            const auto& p = table.front();
            return (p.base_ms + p.per_kcontext_ms * k) * t / p.tokens;
        }
        for (std::size_t i = 1; i < table.size(); ++i) {
            const auto& a = table[i - 1];
            const auto& b = table[i];
            if (t <= b.tokens) {
                const double w = (t - a.tokens) / (b.tokens - a.tokens);
                return (a.base_ms + w * (b.base_ms - a.base_ms)) +
                       (a.per_kcontext_ms + w * (b.per_kcontext_ms - a.per_kcontext_ms)) * k;
            }
        }
        const auto& p = table.back();
        return (p.base_ms + p.per_kcontext_ms * k) * t / p.tokens;
    }

    // Whether a prefill covering [begin, end) is long enough to be paced.
    [[nodiscard]] bool paces(std::uint32_t begin, std::uint32_t end,
                             std::uint32_t chunk) const noexcept {
        if (!enabled() || end <= begin || chunk == 0) return false;
        const double steps = double(end - begin) / double(chunk);
        const double mean  = predict_ms(chunk, begin + (end - begin) / 2);
        return steps * mean >= pace_ms_;
    }

    // Largest step, at most `chunk`, that fits the slice at `context`.
    [[nodiscard]] std::uint32_t limit(std::uint32_t context, std::uint32_t chunk) const noexcept {
        if (slice_ms_ <= 0.0 || chunk <= kMinTokens) return chunk;
        std::uint32_t tokens = chunk;
        while (tokens > kMinTokens && scale_ * predict_ms(tokens, context) > slice_ms_)
            tokens = tokens - kAlignment >= kMinTokens ? tokens - kAlignment : kMinTokens;
        return tokens;
    }

    // True while decode rounds own the device after the previous paced prefill step.
    [[nodiscard]] bool waiting(Clock::time_point now) const noexcept {
        return share_ < 1.0 && now < resume_;
    }

    void submitted(std::uint32_t tokens, std::uint32_t context, bool paced,
                   Clock::time_point now) noexcept {
        pending_ = true;
        paced_   = paced;
        started_ = now;
        tokens_  = tokens;
        context_ = context;
    }

    void completed(Clock::time_point now) noexcept {
        if (!pending_) return;
        pending_               = false;
        const double actual    = std::chrono::duration<double, std::milli>(now - started_).count();
        const double predicted = predict_ms(tokens_, context_);
        if (tokens_ >= kMinTokens && predicted > 0.0)
            scale_ = 0.8 * scale_ + 0.2 * std::clamp(actual / predicted, 0.5, 2.0);
        if (log_) {
            const auto at = std::chrono::duration<double>(started_.time_since_epoch()).count();
            std::fprintf(stderr,
                         "[glimmer prefill] start %.6f tokens %u context %u ms %.2f "
                         "predicted %.2f paced %d scale %.3f\n",
                         at, tokens_, context_, actual, predicted, int(paced_), scale_);
        }
        resume_ = paced_ && share_ < 1.0
                      ? now + std::chrono::duration_cast<Clock::duration>(
                                  std::chrono::duration<double, std::milli>(actual * (1.0 - share_) /
                                                                            share_))
                      : now;
    }

private:
    static double read(const char* name, double fallback) {
        const char* value = std::getenv(name);
        if (!value || !*value) return fallback;
        try {
            return std::stod(value);
        } catch (...) {
            return fallback;
        }
    }

    double share_          = 0.5;
    double slice_ms_       = 0.0;
    double pace_ms_        = 1000.0;
    double scale_          = 1.0;
    bool log_              = false;
    bool pending_          = false;
    bool paced_            = false;
    std::uint32_t tokens_  = 0;
    std::uint32_t context_ = 0;
    Clock::time_point started_{};
    Clock::time_point resume_{};
};

} // namespace ninfer::models::glimmer::detail
