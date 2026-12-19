// Glimmer prefill pacing: cost model, which prefills are paced, step shortening and the decode window.
#include "models/glimmer/session/prefill_pacing.h"

#include <chrono>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

using ninfer::models::glimmer::detail::PrefillPacer;
using namespace std::chrono_literals;

void check(bool condition, const std::string& what) {
    if (!condition) throw std::runtime_error("check failed: " + what);
}

void clear_environment() {
    for (const char* name : {"NINFER_GLIMMER_PREFILL_SHARE", "NINFER_GLIMMER_PREFILL_SLICE_MS",
                             "NINFER_GLIMMER_PREFILL_PACE_MIN_MS", "NINFER_GLIMMER_PREFILL_LOG"})
        unsetenv(name);
}

void cost_model() {
    check(PrefillPacer::predict_ms(1024, 0) > 100.0 && PrefillPacer::predict_ms(1024, 0) < 150.0,
          "1024 tokens at an empty context");
    double previous = 0.0;
    for (std::uint32_t tokens = 128; tokens <= 8192; tokens += 128) {
        const double value = PrefillPacer::predict_ms(tokens, 65536);
        check(value > previous, "cost grows with tokens at " + std::to_string(tokens));
        previous = value;
    }
    for (std::uint32_t context = 0; context < 600000; context += 50000)
        check(PrefillPacer::predict_ms(1024, context + 50000) > PrefillPacer::predict_ms(1024, context),
              "cost grows with context");
    // Per-token cost falls with step size: small steps are less efficient.
    check(PrefillPacer::predict_ms(256, 131072) / 256 > PrefillPacer::predict_ms(1024, 131072) / 1024,
          "small steps cost more per token");
}

void defaults() {
    clear_environment();
    const PrefillPacer pacer;
    check(pacer.enabled(), "pacing is on by default");
    check(!pacer.paces(0, 1034, 1024), "a short prompt is never paced");
    check(!pacer.paces(0, 6000, 1024), "a 6k prompt is not paced");
    check(pacer.paces(0, 12000, 1024), "a 12k prompt is paced");
    check(pacer.paces(0, 131072, 1024), "a 128k prompt is paced");
    check(pacer.paces(200000, 204800, 1024), "a 4.8k suffix after 200k cached tokens is paced");
    check(!pacer.paces(5, 5, 1024), "an empty window is not paced");
    check(pacer.limit(400000, 1024) == 1024, "no shortening without a slice");
}

void decode_window() {
    clear_environment();
    PrefillPacer pacer;
    const auto t0 = PrefillPacer::Clock::now();
    check(!pacer.waiting(t0), "nothing to wait for before the first step");
    pacer.submitted(1024, 131072, true, t0);
    pacer.completed(t0 + 250ms);
    check(pacer.waiting(t0 + 300ms), "decoders own the device after a paced step");
    check(!pacer.waiting(t0 + 501ms), "share 0.5 resumes after one step duration");
    pacer.submitted(1024, 132096, false, t0 + 600ms);
    pacer.completed(t0 + 850ms);
    check(!pacer.waiting(t0 + 851ms), "an unpaced step leaves no decode window");
    pacer.completed(t0 + 900ms);  // without a pending step: no effect
    check(!pacer.waiting(t0 + 901ms), "completion without a submitted step");
}

void configured() {
    clear_environment();
    setenv("NINFER_GLIMMER_PREFILL_SHARE", "0.75", 1);
    setenv("NINFER_GLIMMER_PREFILL_SLICE_MS", "250", 1);
    PrefillPacer pacer;
    const auto tokens = pacer.limit(409600, 1024);
    check(tokens >= PrefillPacer::kMinTokens && tokens < 1024, "a slice shortens a long-context step");
    check(tokens % PrefillPacer::kAlignment == 0, "shortened steps stay aligned");
    check(PrefillPacer::predict_ms(tokens, 409600) <= 250.0, "the shortened step fits the slice");
    check(pacer.limit(0, 1024) == 1024, "a step that fits the slice is not shortened");
    check(pacer.limit(0, 256) == 256, "a step at the minimum is not shortened");
    const auto t0 = PrefillPacer::Clock::now();
    pacer.submitted(1024, 0, true, t0);
    pacer.completed(t0 + 300ms);
    check(pacer.waiting(t0 + 350ms) && !pacer.waiting(t0 + 401ms), "share 0.75 waits a third");

    clear_environment();
    setenv("NINFER_GLIMMER_PREFILL_SHARE", "1", 1);
    setenv("NINFER_GLIMMER_PREFILL_SLICE_MS", "0", 1);
    const PrefillPacer off;
    check(!off.enabled() && !off.paces(0, 400000, 1024), "share 1 without a slice disables pacing");
    clear_environment();
}

} // namespace

int main() {
    try {
        cost_model();
        defaults();
        decode_window();
        configured();
        std::cout << "glimmer prefill pacing checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
