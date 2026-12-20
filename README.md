# Muse Glimmer 1.5 (30B) at 2.3× the throughput of Meta's own serving stack, on one GPU

Meta's 30B dense model on a native C++/CUDA engine: DFlash-2 speculative decoding, multi-request
batching, prefix caching, OpenAI- and Anthropic-compatible HTTP APIs. Same weights as Meta's
reference stack, at 1.7× the throughput with 8 concurrent requests and 2.3× with 16.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/throughput-dark.svg">
  <img src="assets/throughput-light.svg" alt="Output tokens per second at 1, 4, 8 and 16 concurrent requests. This repository: 227, 708, 1,149, 1,833. Meta reference stack: 213, 507, 667, 794." width="880">
</picture>

## The numbers

One RTX PRO 6000 Blackwell (96 GB), power-limited to 450 W. NVFP4 weights, DFlash-2 on,
5,000 output tokens per request (thinking included), coding prompts, temperature 0. Both stacks
ran the same prompts on the same GPU. Reproduce a row with
`python3 tools/bench/glimmer_throughput.py 8080 16 5000 run16` (add `low` for the last column).

### One RTX PRO 6000 Blackwell at 450 W, against Meta's reference stack

| Concurrent requests | This repository (tok/s) | Meta reference: SGLang + DFlash-2 (tok/s) | Difference | This repository at `low` effort (tok/s) |
|---|---|---|---|---|
| 1 | 227 | 213 | +6% | 393 |
| 4 | 708 | 507 | +40% | 1,184 |
| 8 | **1,149** | 667 | **+72%** | 1,969 |
| 16 | **1,833** | 794 | **+131%** | **2,823** |

The comparison columns run both stacks at the model's default reasoning effort (`xhigh`), measured
in the same hour with no other job running on the GPU. The reference is SGLang built from Meta's
pull request [sgl-project/sglang#59492](https://github.com/sgl-project/sglang/pull/59492) with
DFlash-2 at its 16 draft tokens; it was not measured at `low`.

### One RTX 5090 (32 GB, stock 575 W power limit)

| Concurrent requests | `xhigh` reasoning effort, the default (tok/s) | `low` reasoning effort (tok/s) |
|---|---|---|
| 1 | 245 | 429 |
| 4 | 709 | 1,218 |
| 8 | 1,238 | 1,953 |
| 16 | 1,791 | **2,505** |

Same build, same prompts, 5,000 output tokens per request, zero failed requests. At `xhigh` the
5,000 tokens are almost all thinking; at `low` they are almost all code, where the drafter is
accepted more often (4.8–5.8 tokens per decode step against 2.8–3.6).

### Everything else

| Metric | Value |
|---|---|
| 16 concurrent requests with the power cap raised to 550 W | 1,989 tok/s |
| Time per decode step, 1 request | 14.1 ms |
| Weights read per decode step | 14.9 GB |
| Cold prefill, 16k / 32k / 64k-token prompt | 10,265 / 9,528 / 8,371 tok/s |
| First token on a cold 64k-token prompt | 7.5 s |
| 8 agents at once: prompt tokens served from the prefix cache | 97% |
| 8 agents at once: first token on later turns, median / p90 | 0.39 s / 1.9 s |
| RTX 5090 (32 GB), 8 real coding agents at once | 720 tok/s, 32/32 tasks pass |
| Tool-call stress test, well-formed calls | 2,344 / 2,344 |
| GPU memory with a 12 GiB prefix cache | 35 GB |

### Quality against the reference: 951 paired items

Same weights, same prompts, both stacks; each item is compared as a pair.

| Test | Items | Meta reference (2 runs) | This repository | Paired difference in points, 95% interval |
|---|---|---|---|---|
| Coding: HumanEval, tests executed (2 runs) | 164 | 98.2% / 98.8% | 97.0% / 98.2% | −1.2 [−3.6, +1.2] / 0.0 [−1.7, +1.7] |
| Coding at `low` reasoning effort | 164 | 98.2% / 99.4% | 97.6% | −0.6 [−3.3, +2.1] |
| Maths: GSM8K | 150 | 98.7% / 99.3% | 97.3% | −1.3 [−3.2, +0.5] |
| Answers in the requested language, 8 languages | 160 | 98.1% / 98.8% | 98.1% | 0.0 [−2.5, +2.5] |
| Traditional Chinese with no Simplified characters | 80 | 98.8% / 97.5% | 98.8% | 0.0 [−3.5, +3.5] |
| JSON that validates against the schema | 25 | 100% / 100% | 100% | 0.0 |
| Tool calls | 15 | 100% / 100% | 100% | 0.0 |
| Fact retrieval from 16k–128k-token prompts | 9 | 100% | 100% | 0.0 |
| Multi-turn memory, 5 turns | 20 | 95% | 100% | +5.0 [−4.8, +14.8] |
| Coding answers cut off at the 16,000-token limit | 164 | 2 / 1 | 4 / 2 | |

Every interval includes zero (McNemar p ≥ 0.5 on every row): no difference beyond run-to-run noise.

Sampling: temperature 1.0, top-p 0.95, top-k 20, 16 concurrent requests, up to 16,000 tokens per
answer, default reasoning effort unless noted. Code answers are executed against the official tests.

## Quick start

1. Build. Linux x86-64 with an RTX 50-series or RTX PRO Blackwell GPU, a CUDA 13 toolkit,
   CMake 3.28+, Ninja and a C++20 compiler. Libraries: libjpeg, FFmpeg (`libavformat`,
   `libavcodec`, `libavutil`, `libswscale`), hwloc 2.5+, liburing 2.5+, libcurl 7.85+.

   ```bash
   cmake --preset rtx5090-release
   cmake --build build/rtx5090-release -j
   ```

2. Convert Meta's published weights (the result is about 20 GiB):

   ```bash
   python3 -m tools.convert \
     --model /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
     --recipe glimmer_1_5_nvfp4_v2 \
     --source dflash2=/path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
     --components text,vision,dflash2 \
     --device cuda \
     --name muse-glimmer-1.5-30b \
     --out muse-glimmer-1.5-30b-nvfp4-v2.ninfer
   ```

3. Write `glimmer.toml`:

   ```toml
   [model]
   path = "muse-glimmer-1.5-30b-nvfp4-v2.ninfer"
   vision = true

   [engine]
   max_concurrency = 20
   context_capacity = "12GiB"   # prefix cache on the GPU
   cuda_graph = true

   [context_cache]
   host_capacity = "12GiB"      # overflow of the prefix cache in host memory

   [speculative]
   backend = "dflash2"
   draft_tokens = 7
   proposal_head = "full"
   length_policy = "adaptive"

   [server]
   port = 8081
   model_id = "muse-glimmer-1.5-30b"
   ```

4. Run `build/rtx5090-release/apps/ninfer-serve --config glimmer.toml` and point any OpenAI or Anthropic client at the port.
   It needs about 35 GB of GPU memory with this configuration.

Conversion details: [engine-docs/weight-conversion.md](engine-docs/weight-conversion.md#muse-glimmer-15).
Every configuration key: [engine-docs/startup-configuration.md](engine-docs/startup-configuration.md).

## What this repository adds to the engine

- The Muse Glimmer 1.5 model family: 52 layers (39 sliding-window, 13 global), gated attention
  output, the perception encoder for images, and the DFlash-2 drafter.
- A converter for Meta's published NVFP4 package, with nothing requantized in the main model.
- Speculative decoding across many requests at once, with CUDA kernels written for this model's
  layer shapes (attention projections, SwiGLU MLP, drafter, long-prompt prefill).
- Prefix-cache support for the family, so agents that share a system prompt or continue a
  conversation do not recompute it.
- 91 test files covering the kernels, the converter and the model.

## Limits

- Thinking cannot be switched off in this model. A request that asks for no thinking runs at `low`.
- Images are supported, video is not.
- top-k is capped at 20 (Meta's default is 64). Measured on Meta's own stack at top-k 64 over
  31,510 generated tokens: the sampled token falls outside the 20 most likely in 0.08% of
  positions (coding 0.01%, reasoning 0.03%, Chinese prose 0.14%, creative writing 0.20%), and
  coding and maths scores are unchanged.
- Tested on two GPUs only: RTX PRO 6000 Blackwell (96 GB) and RTX 5090 (32 GB).
- A dense 30B model reads all its weights at every step, so one request alone gets about
  230 tok/s. The throughput comes from running requests together.

## Credits and license

Apache-2.0, see [LICENSE](LICENSE).

- Engine: [NInfer](https://github.com/Neroued/ninfer) by Neroued (Apache-2.0). This repository
  starts from its source at commit `10fed7e8` and adds the work listed above. `engine-docs/` is
  the engine's own reference documentation; the engine can run other models, but this repository
  tunes, tests and measures Muse Glimmer 1.5 only.
- Model: Muse Glimmer 1.5 by Meta (Apache-2.0). This project is not affiliated with Meta.
