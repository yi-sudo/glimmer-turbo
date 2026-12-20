# Muse Glimmer 1.5 (30B), 63% faster than Meta's own serving stack, on one GPU

Meta's 30B dense model on a native C++/CUDA engine: DFlash-2 speculative decoding, multi-request
batching, prefix caching, OpenAI- and Anthropic-compatible HTTP APIs. Same weights as Meta's
reference stack, at 1.6× the throughput with 8 concurrent requests.

## The numbers

One RTX PRO 6000 Blackwell (96 GB), power-limited to 450 W. NVFP4 weights, DFlash-2 on,
5,000 output tokens per request (thinking included), coding prompts. Both stacks ran the same
prompts on the same GPU.

### Throughput, default reasoning effort (`xhigh`)

| Concurrent requests | This repository (tok/s) | Meta reference: SGLang + DFlash-2 (tok/s) | Difference |
|---|---|---|---|
| 1 | 230 | 213 | +8% |
| 4 | 715–730 | being measured | |
| 8 | **1,133** | 694 | **+63%** |
| 16 | **1,787** | being measured | |

### Throughput, `low` reasoning effort

Being measured on the final build.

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

### Quality against the reference

Same weights, same prompts, both stacks; each item is compared as a pair.

The table for the final build is being generated (626 paired items: coding, maths, 8 languages,
JSON and tool calls, long context, multi-turn memory).

Sampling: temperature 1.0, top-p 0.95, top-k 20, 16 concurrent requests, up to 16,000 tokens per
answer, default reasoning effort unless noted. Code answers are executed against the official tests.

## Quick start

1. Build the engine: see [README.ninfer.md](README.ninfer.md).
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

4. Run `ninfer-serve --config glimmer.toml` and point any OpenAI or Anthropic client at the port.
   It needs about 35 GB of GPU memory with this configuration.

More detail: [docs/weight-conversion.md](docs/weight-conversion.md).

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
- top-k is capped at 20 (Meta's default is 64). We measured no quality effect.
- Tested on one GPU model only.
- A dense 30B model reads all its weights at every step, so one request alone gets about
  230 tok/s. The throughput comes from running requests together.

## Credits and license

Apache-2.0, see [LICENSE](LICENSE).

- Engine: [NInfer](https://github.com/Neroued/ninfer) by Neroued (Apache-2.0). This repository
  starts from its source at commit `10fed7e8` and adds the work listed above.
- Model: Muse Glimmer 1.5 by Meta (Apache-2.0). This project is not affiliated with Meta.
