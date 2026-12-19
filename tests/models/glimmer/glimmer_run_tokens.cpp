// Test-only driver: runs raw token-id prompts through the public Engine (no frontend/template).
//
//   glimmer_run_tokens [--ids FILE]... [--gen N]... <ninfer CLI engine options>
//
// Each --ids FILE holds whitespace-separated token ids and is submitted in order to the same
// Engine (so later requests can reuse the history/checkpoints of earlier ones). --gen N gives the
// output budget of the matching request (default: the CLI --max-tokens). Sampling follows the CLI
// options (use --temperature 0 for greedy). One JSON line per request goes to stdout.

#include "ninfer/engine.h"
#include "product/config/options.h"

#include <chrono>
#include <cstdio>
#include <exception>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    std::vector<std::string> files;
    std::vector<std::uint32_t> budgets;
    std::vector<char*> rest{argv[0]};
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--ids" && i + 1 < argc) {
            files.emplace_back(argv[++i]);
        } else if (arg == "--gen" && i + 1 < argc) {
            budgets.push_back(static_cast<std::uint32_t>(std::stoul(argv[++i])));
        } else {
            rest.push_back(argv[i]);
        }
    }
    try {
        auto cli = ninfer::product::parse_cli_options(static_cast<int>(rest.size()), rest.data());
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
        for (std::size_t r = 0; r < files.size(); ++r) {
            std::ifstream in(files[r]);
            if (!in) throw std::runtime_error("cannot open " + files[r]);
            std::vector<ninfer::TokenId> ids;
            for (long long id; in >> id;) ids.push_back(static_cast<ninfer::TokenId>(id));
            ninfer::RequestOptions request;
            request.execution.sampling = cli.launch.generation.sampling;
            request.execution.requested_output_tokens =
                r < budgets.size() ? budgets[r] : cli.launch.generation.max_tokens;
            request.output.raw = true;
            auto prompt        = engine.prepare_tokens(std::move(ids));
            const auto begin   = std::chrono::steady_clock::now();
            auto result        = engine.generate(std::move(prompt), std::move(request));
            const double wall =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
            const auto& t = result.stats.timings;
            std::cout << "{\"request\":" << r << ",\"file\":\"" << files[r]
                      << "\",\"prompt_tokens\":" << result.prompt.prompt_tokens
                      << ",\"reused\":" << result.stats.reused_prompt_tokens
                      << ",\"computed_prefill\":" << result.stats.computed_prefill_tokens
                      << ",\"prefill_s\":" << t.prefill_seconds
                      << ",\"decode_s\":" << t.decode_seconds
                      << ",\"prompt_wall_s\":" << t.prompt_wall_seconds
                      << ",\"generation_wall_s\":" << t.generation_wall_seconds
                      << ",\"wall_s\":" << wall << ",\"ids\":[";
            for (std::size_t i = 0; i < result.generated_token_ids.size(); ++i)
                std::cout << (i ? "," : "") << result.generated_token_ids[i];
            std::cout << "]}" << std::endl;
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
