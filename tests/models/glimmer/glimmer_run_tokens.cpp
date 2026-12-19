// Test-only driver: runs raw token-id prompts through the public Engine (no frontend/template).
//
//   glimmer_run_tokens [--ids FILE]... [--gen N]... [--delay MS]... [--concurrent] [--no-stop]
//                      [--score-pairs FILE] <ninfer CLI engine options>
//
// Each --ids FILE holds whitespace-separated token ids. --gen N gives the output budget of the
// matching request (default: the CLI --max-tokens). Sampling follows the CLI options (use
// --temperature 0 for greedy). One JSON line per request goes to stdout.
//
// Default (sequential): requests run one after another on the same Engine, so later requests can
// reuse the history/checkpoints of earlier ones. --concurrent submits every request from its own
// thread at once, or --delay MS after the start for the matching request, and waits for all of
// them; the last line is a JSON summary with the total wall time and generated tokens.
// --barrier-ids FILE (with --concurrent): first submits FILE with a 1-token budget and starts the
// measured requests only once it is admitted, so they all queue while the engine is busy with it and
// the scheduler sees them together (deterministic batching for run-to-run comparisons).
// --no-stop drops the model's default stop tokens, so every request generates exactly its budget
// (fixed batch shapes for run-to-run comparisons).
// --score-pairs FILE: each line is "A B id..." (two candidate tokens, then a prefix); prints the
// scored log-probabilities of A and B after the prefix (Engine::score_tokens) and exits.

#include "ninfer/engine.h"
#include "product/config/options.h"

#include <chrono>
#include <cstdio>
#include <exception>
#include <fstream>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

std::vector<ninfer::TokenId> read_ids(const std::string& file) {
    std::ifstream in(file);
    if (!in) throw std::runtime_error("cannot open " + file);
    std::vector<ninfer::TokenId> ids;
    for (long long id; in >> id;) ids.push_back(static_cast<ninfer::TokenId>(id));
    return ids;
}

std::string result_json(std::size_t r, const std::string& file,
                        const ninfer::GenerationResult& result, double wall, double submit_at,
                        double done_at) {
    const auto& t = result.stats.timings;
    std::ostringstream out;
    out << "{\"request\":" << r << ",\"file\":\"" << file
        << "\",\"prompt_tokens\":" << result.prompt.prompt_tokens
        << ",\"reused\":" << result.stats.reused_prompt_tokens
        << ",\"computed_prefill\":" << result.stats.computed_prefill_tokens
        << ",\"prefill_s\":" << t.prefill_seconds << ",\"decode_s\":" << t.decode_seconds
        << ",\"first_token_s\":" << t.first_token_seconds.value_or(-1.0)
        << ",\"reuse_path\":" << static_cast<int>(result.stats.prefix_reuse_path)
        << ",\"preemptions\":" << result.stats.scheduling.preemptions
        << ",\"snapshot_restores\":" << result.stats.scheduling.snapshot_restores
        << ",\"direct_restores\":" << result.stats.scheduling.direct_restores
        << ",\"replay_restores\":" << result.stats.scheduling.replay_restores
        << ",\"replayed_tokens\":" << result.stats.scheduling.replayed_tokens
        << ",\"d2h_bytes\":" << result.stats.scheduling.device_to_host_bytes
        << ",\"h2d_bytes\":" << result.stats.scheduling.host_to_device_bytes
        << ",\"replay_s\":" << t.replay_seconds << ",\"control_s\":" << t.control_seconds
        << ",\"prompt_wall_s\":" << t.prompt_wall_seconds
        << ",\"generation_wall_s\":" << t.generation_wall_seconds << ",\"wall_s\":" << wall
        << ",\"submit_at\":" << submit_at << ",\"done_at\":" << done_at
        << ",\"finish\":" << static_cast<int>(result.finish_reason);
    const auto& spec = result.stats.speculative;
    if (spec.enabled) {
        out << ",\"spec_rounds\":" << spec.rounds << ",\"spec_drafted\":" << spec.drafted_tokens
            << ",\"spec_accepted\":" << spec.accepted_tokens
            << ",\"spec_bypass\":" << spec.bypass_steps
            << ",\"spec_fallback\":" << spec.fallback_steps << ",\"spec_accepted_per_position\":[";
        for (std::size_t i = 0; i < spec.accepted_per_position.size(); ++i)
            out << (i ? "," : "") << spec.accepted_per_position[i];
        out << "],\"spec_attempted_per_position\":[";
        for (std::size_t i = 0; i < spec.attempted_per_position.size(); ++i)
            out << (i ? "," : "") << spec.attempted_per_position[i];
        out << "]";
    }
    out << ",\"ids\":[";
    for (std::size_t i = 0; i < result.generated_token_ids.size(); ++i)
        out << (i ? "," : "") << result.generated_token_ids[i];
    out << "]}";
    return out.str();
}

} // namespace

int main(int argc, char** argv) {
    std::vector<std::string> files;
    std::vector<std::uint32_t> budgets;
    std::vector<double> delays;
    bool concurrent = false;
    bool no_stop    = false;
    std::string score_pairs;
    std::string barrier;
    std::vector<char*> rest{argv[0]};
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--ids" && i + 1 < argc) {
            files.emplace_back(argv[++i]);
        } else if (arg == "--gen" && i + 1 < argc) {
            budgets.push_back(static_cast<std::uint32_t>(std::stoul(argv[++i])));
        } else if (arg == "--delay" && i + 1 < argc) {
            delays.push_back(std::stod(argv[++i]));
        } else if (arg == "--concurrent") {
            concurrent = true;
        } else if (arg == "--barrier-ids" && i + 1 < argc) {
            barrier = argv[++i];
        } else if (arg == "--no-stop") {
            no_stop = true;
        } else if (arg == "--score-pairs" && i + 1 < argc) {
            score_pairs = argv[++i];
        } else {
            rest.push_back(argv[i]);
        }
    }
    try {
        auto cli = ninfer::product::parse_cli_options(static_cast<int>(rest.size()), rest.data());
        if (!score_pairs.empty()) cli.launch.engine.purpose = ninfer::EnginePurpose::CausalScoring;
        ninfer::Engine engine(cli.launch.engine);
        const auto snapshot0 = engine.snapshot();
        for (const auto& rank : snapshot0.ranks) {
            const auto& m = rank.memory.allocations;
            std::fprintf(stderr,
                         "[run] rank %u: weights %.3f GiB persistent %.3f GiB context %.3f GiB "
                         "workspace %.3f GiB device total %.3f GiB\n",
                         rank.rank, m.device_weights_bytes / 1073741824.0,
                         m.persistent_device_bytes / 1073741824.0,
                         m.context_device_bytes / 1073741824.0,
                         m.workspace_device_bytes / 1073741824.0, m.device_bytes() / 1073741824.0);
        }
        const auto options_for = [&](std::size_t r) {
            ninfer::RequestOptions request;
            request.execution.sampling = cli.launch.generation.sampling;
            request.execution.requested_output_tokens =
                r < budgets.size() ? budgets[r] : cli.launch.generation.max_tokens;
            request.output.raw = true;
            if (no_stop) request.stop.include_model_defaults = false;
            return request;
        };
        if (!score_pairs.empty()) {
            std::ifstream in(score_pairs);
            if (!in) throw std::runtime_error("cannot open " + score_pairs);
            std::size_t line_number = 0;
            for (std::string line; std::getline(in, line); ++line_number) {
                std::istringstream fields(line);
                std::vector<ninfer::TokenId> ids;
                for (long long id; fields >> id;) ids.push_back(static_cast<ninfer::TokenId>(id));
                if (ids.size() < 3) continue;
                const auto a = ids[0], b = ids[1];
                std::vector<ninfer::TokenId> prefix(ids.begin() + 2, ids.end());
                const auto first = static_cast<std::uint32_t>(prefix.size());
                auto with_a      = prefix;
                with_a.push_back(a);
                auto with_b = prefix;
                with_b.push_back(b);
                const float la = engine.score_tokens(std::move(with_a), first).at(0);
                const float lb = engine.score_tokens(std::move(with_b), first).at(0);
                std::cout << "{\"pair\":" << line_number << ",\"a\":" << a << ",\"b\":" << b
                          << ",\"logp_a\":" << la << ",\"logp_b\":" << lb
                          << ",\"prefix\":" << first << "}" << std::endl;
            }
            return 0;
        }
        if (!concurrent) {
            for (std::size_t r = 0; r < files.size(); ++r) {
                auto prompt       = engine.prepare_tokens(read_ids(files[r]));
                const auto begin  = Clock::now();
                auto result       = engine.generate(std::move(prompt), options_for(r));
                const double wall = std::chrono::duration<double>(Clock::now() - begin).count();
                std::cout << result_json(r, files[r], result, wall, 0.0, wall) << std::endl;
            }
            return 0;
        }
        std::vector<ninfer::PreparedPrompt> prompts;
        for (const auto& file : files) prompts.push_back(engine.prepare_tokens(read_ids(file)));
        std::vector<std::string> lines(files.size());
        std::vector<std::size_t> generated(files.size(), 0);
        std::vector<std::string> errors(files.size());
        std::optional<ninfer::GenerationHandle> barrier_handle;
        if (!barrier.empty()) {
            auto options                              = options_for(files.size());
            options.execution.requested_output_tokens = 1;
            barrier_handle.emplace(
                engine.submit(engine.prepare_tokens(read_ids(barrier)), std::move(options)));
            barrier_handle->wait_for_admission();
        }
        const auto start = Clock::now();
        std::vector<std::thread> threads;
        for (std::size_t r = 0; r < files.size(); ++r) {
            threads.emplace_back([&, r] {
                try {
                    if (r < delays.size() && delays[r] > 0)
                        std::this_thread::sleep_until(
                            start + std::chrono::duration_cast<Clock::duration>(
                                        std::chrono::duration<double, std::milli>(delays[r])));
                    const auto submitted = Clock::now();
                    auto handle          = engine.submit(std::move(prompts[r]), options_for(r));
                    auto result          = handle.wait();
                    const auto done      = Clock::now();
                    generated[r]         = result.generated_token_ids.size();
                    lines[r]             = result_json(
                        r, files[r], result,
                        std::chrono::duration<double>(done - submitted).count(),
                        std::chrono::duration<double>(submitted - start).count(),
                        std::chrono::duration<double>(done - start).count());
                } catch (const std::exception& error) { errors[r] = error.what(); }
            });
        }
        for (auto& thread : threads) thread.join();
        if (barrier_handle) (void)barrier_handle->wait();
        const double wall = std::chrono::duration<double>(Clock::now() - start).count();
        std::size_t total = 0;
        int failed        = 0;
        for (std::size_t r = 0; r < files.size(); ++r) {
            total += generated[r];
            if (!errors[r].empty()) {
                ++failed;
                std::cerr << "error: request " << r << ": " << errors[r] << '\n';
                continue;
            }
            std::cout << lines[r] << std::endl;
        }
        std::cout << "{\"summary\":true,\"requests\":" << files.size() << ",\"failed\":" << failed
                  << ",\"wall_s\":" << wall << ",\"generated\":" << total << "}" << std::endl;
        return failed ? 1 : 0;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
