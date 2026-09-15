<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="airace/docs/assets/airace-banner-dark.svg">
  <img alt="airace" src="airace/docs/assets/airace-banner-light.svg" width="70%">
</picture>

<p>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue.svg" alt="License: Apache-2.0"></a>
  <img src="https://img.shields.io/badge/base-vLLM%20v0.28.0-3c6df0.svg" alt="Base: vLLM v0.28.0">
  <img src="https://img.shields.io/badge/GPU-1%C3%97%20NVIDIA%20H200-76b900.svg" alt="1x NVIDIA H200">
  <img src="https://img.shields.io/badge/ERS-0.2327%20%E2%86%92%200.8727-success.svg" alt="ERS 0.2327 to 0.8727">
</p>

[Overview](#overview) | [Quick Start](#quick-start) | [Serving Console](#serving-console) | [Results](#results) | [How It Works](#how-it-works) | [Blog](https://www.linkedin.com/pulse/369-baseline-score-single-h200-our-ai-race-2026-llm-inference-nam-gxwwc/) | [Docs](airace/docs/)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="airace/docs/assets/airace-architecture-dark.svg">
  <img alt="airace serving architecture" src="airace/docs/assets/airace-architecture-light.svg" width="100%">
</picture>

</div>

## Overview

`airace` serves `Qwen/Qwen3.8-27B-FP8` on a single NVIDIA H200. It is a fork of
[vLLM](https://github.com/vllm-project/vllm) v0.28.0, built by team MOE for the final round of the
Viettel AI Race 2026, with our changes written directly into the tree.

The benchmark replays recorded agentic coding sessions for 900 seconds. Every turn re-sends a very long,
almost unchanged context: prompts average 112k tokens and the longest one served is around 300k, while the
answers are short. Because so little of each prompt is actually new, the resource that runs out first is
not compute but room for the KV cache, and every megabyte spent elsewhere evicts cached context that then
has to be computed again. That single fact decided most of the design.

We worked on three fronts: a rebuilt FP8 attention kernel, a proxy that shortens prompts before the model
ever sees them, and a set of scheduling and memory fixes. Together they take the score from **0.2327 to
0.8727** and raise the number of requests served in 900 seconds from **138 to 507**, with no errors.

The engineering write-up is the [blog post](https://www.linkedin.com/pulse/369-baseline-score-single-h200-our-ai-race-2026-llm-inference-nam-gxwwc/).
The detail behind it is in [`airace/docs/`](airace/docs/): [KERNELS.md](airace/docs/KERNELS.md) for the
attention work, [ALGORITHMS.md](airace/docs/ALGORITHMS.md) for the proxy and the drafter, and
[SYSTEMS.md](airace/docs/SYSTEMS.md) for scheduling and memory. This README is how to run it.

---

## Quick Start

You need one H200 141 GB (driver 580.x), Docker with the NVIDIA container runtime, and roughly 200 GB of
host RAM for the CPU KV offload store. Your user must be in the `docker` group: the scripts call `docker`
directly, and running them under `sudo` would look for the weights in root's home rather than yours. For
disk, allow about 35 GB for the three checkpoints and 25 GB more for the runtime image. The `FULL=1`
source build wants roughly 85 GB on top of the checkpoints, most of it build cache you can reclaim
afterwards with `docker builder prune`. Steps 2 and 6 expect `hf` and `aiperf` on your `PATH`.

### 1. Clone

```bash
git clone --recurse-submodules https://github.com/damanhduc140902/airace.git
cd airace
```

If you already cloned without the submodule, run `git submodule update --init --recursive`.

### 2. Get the weights

```bash
hf download Qwen/Qwen3.8-27B-FP8      --local-dir ~/models/Qwen3.8-27B-FP8
hf download z-lab/Qwen3.8-27B-DFlash2 --local-dir ~/models/Qwen3.8-27B-DFlash2
hf download Qwen/Qwen2.5-0.5B-Instruct
```

All three are used unmodified: the model itself, the speculative drafter, and the small model the proxy
uses to score prompts.

### 3. Build

```bash
FULL=1 bash airace/scripts/build_image.sh      # from source, ~45 min on 16 cores, kernel included
```

There is also a fast path that layers our Python code on top of the official vLLM image in about fifteen
seconds. It does not contain our attention kernel, so either build that once or copy one you already have
to `third_party/prebuilt/_vllm_fa3_C.d9.so`, creating the directory first. That exact name is what
`serve.sh` looks for; to use any other path, pass `FA_SO=/path/to/kernel.so`.

```bash
bash airace/scripts/build_image.sh             # fast path
bash airace/scripts/build_kernel.sh            # the attention kernel it needs, about 40 minutes
```

### 4. Serve

```bash
bash airace/scripts/serve.sh
```

The engine comes up on port 8001 and the proxy in front of it on port 8000, which is where clients
connect. The first start takes ten to twelve minutes, most of it CUDA graph capture and warm-up. The script
waits until the server is ready and prints the log lines that confirm each part is active. Stop everything
with `bash airace/scripts/stop.sh`.

### 5. Use it

Open **http://localhost:8000/** for the [serving console](#serving-console), or send it ordinary
OpenAI-compatible traffic:

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"Qwen/Qwen3.8-27B-FP8","messages":[{"role":"user","content":"Hello"}]}'
```

### 6. Score it

```bash
bash airace/scripts/bench.sh myrun
```

This runs the organizers' benchmark command unchanged and prints the score with a breakdown of where it
was lost. Results are written to `airace/results/myrun/`. It needs `aiperf` on the host; if it is not on
your `PATH`, pass `AIPERF=/path/to/aiperf`.

### Turning things off

Every technique is an environment switch, so comparing them needs no rebuild:

```bash
KEEP=1           bash airace/scripts/serve.sh   # no prompt shortening
VLLM_ASD_B=0     bash airace/scripts/serve.sh   # exact draft verification
VLLM_NGRAM_N=0   bash airace/scripts/serve.sh   # no n-gram drafts
DEC=0            bash airace/scripts/serve.sh   # no decode quantization
PROXY=0          bash airace/scripts/serve.sh   # engine only, no proxy
```

The full list is at the top of [`vllm/airace/__init__.py`](vllm/airace/__init__.py).

---

## Serving Console

`http://localhost:8000/` is a live page served by the proxy itself. It shows how much of each prompt
survives shortening, how well the cache is holding, how fast tokens are coming out and how often the
drafter is right, each with a three-minute history. There is also a chat box that goes through exactly the
same path as benchmark traffic, so you can paste a long document and watch the numbers move.

The page is read-only and sits off the request path, and a hidden tab stops polling altogether. It is one
self-contained file, [`airace/proxy/dashboard.py`](airace/proxy/dashboard.py), with no CDN and nothing to
install. `python3 airace/tools/test_console.py` renders it and checks both of its routes in about a
second, with no GPU, no engine and no weights.

---

## Results

Measured with the organizers' command: concurrency 20, 900 seconds, one H200.

| | Stock vLLM v0.28 | **airace** | |
|---|---:|---:|---:|
| **Score (ERS)** | 0.2327 | **0.8727** | **3.75×** |
| Requests served in 900 s | 138 | **507** | +267 % |
| Time to first token, p50 | 927 ms | **204 ms** | −78 % |
| Time per output token, p50 | 31.0 ms | **3.24 ms** | −90 % |
| Requests that scored zero | 59 | **0** | |
| Tokens per forward pass | 1.00 | **4.74** | 4.7× |
| Errors and preemptions | 0 | 0 | |

That run is committed at [`airace/results/repo-run/ers.json`](airace/results/repo-run/ers.json) and was
produced by the scripts above. Repeating the same configuration moves the score by about ±0.004, so any
difference smaller than that is noise rather than a result. Nothing errored, nothing was cancelled and
nothing was preempted; of the 507 requests, one was over the 2000 ms first-token ceiling and one over the
50 ms per-token ceiling, and those two components are the only places the score went to nothing.

**The score depends on the host CPU, not only on the GPU.** Running this commit end to end on a second
box, the same H200 but only 8 physical cores, scored **0.7952**. The pipeline behaved identically there:
prefix hit 88.2 % against 88.6 %, draft acceptance 52.5 % against 53.4 %, 4.68 tokens per forward pass
against 4.74, and the same 42k prompt tokens per request after pruning. What changed was speed at
identical work: prefill took 1.43x longer, decode 1.22x, and the queue grew 3.6x, which pushed median
time to first token from 204 ms to 313 ms and accounts for most of the gap. That run is committed at
[`airace/results/repo-run-8core/ers.json`](airace/results/repo-run-8core/ers.json). Prefill here does
real per-step CPU work, so budget cores as well as GPU.

Three findings shaped everything else, and they are the parts worth borrowing:

- **Speculative decoding on its own made things worse**, by 8.4 points. The drafter's weights evict 28.7 %
  of the KV cache, the cache hit rate collapses, and the extra prefill costs more than the faster decoding
  saves. It only becomes a win once prompts are shorter.
- **Shortening prompts beat adding capacity, by three to one.** A shorter prompt helps prefill, per-step
  memory traffic and the queue at the same time, while adding 143 GiB of offload capacity helps only one
  of them.
- **The attention kernel was worth more than any algorithm**, because the baseline was close to collapse.
  Faster attention lets requests finish sooner, which frees the cache that was making them slow.

### Quality

The score measures latency only, so anything lossy is checked separately.

| Check | Reference | airace |
|---|---:|---:|
| GPQA-Diamond, temperature 1 | 0.697 | **0.712** |
| RULER 32k / 128k | 92.3 / 89.7 | 71.0 / 67.0 |
| Questions about real source files, long context | 97.6 % | 70.7 % |

The last two numbers are the price of shortening prompts, and that price is a dial rather than a fixed
cost. `KEEP` is the fraction of a long message that survives. We ship `KEEP=0.20` because the competition
scores latency only. **If you care about accuracy, raise it.** `KEEP=0.5` recovers most of the
long-context quality (RULER 82.4 / 71.2, source-file questions 90.2 %) and is still far faster than stock,
and `KEEP=1` turns shortening off completely:

```bash
KEEP=0.5 bash airace/scripts/serve.sh
```

The full sweep, and why 0.20 is the right choice when only latency is scored, is in
[ALGORITHMS.md](airace/docs/ALGORITHMS.md).

---

## How It Works

| | What we did | Details |
|---|---|---|
| **Attention** | Rebuilt the FP8 attention kernel for this model's head size, and changed how the value cache is laid out so the kernel stops rearranging it at run time. | [KERNELS.md](airace/docs/KERNELS.md) |
| **Prompts** | A proxy scores every long message with a small model, keeps the fifth that matters most, and freezes that choice per message so later turns still hit the cache. | [ALGORITHMS.md](airace/docs/ALGORITHMS.md) |
| **Drafting** | A budgeted rule that accepts near misses from the drafter, plus an n-gram overlay for repetitive text. Neither changes what the model would have said. | [ALGORITHMS.md](airace/docs/ALGORITHMS.md) |
| **Scheduling** | CUDA graphs for the recurrent layers, a cache checkpoint at the end of each prompt, and a fix that made CPU offloading work at all for this model. | [SYSTEMS.md](airace/docs/SYSTEMS.md) |

Our code lives in `vllm/airace/` and `airace/`. The engine is upstream v0.28.0 with small marked edits in
25 files, and this lists every one:

```bash
grep -rln "\[airace\]" vllm setup.py docker cmake --exclude-dir=airace --exclude-dir=__pycache__
```

[CHANGES.md](airace/docs/CHANGES.md) explains each of them, and
[BENCHMARK.md](airace/docs/BENCHMARK.md) covers how to reproduce a number and how far it can be trusted.

```plain
airace/
├── airace/          proxy, serving console, scripts, tools, docs
├── vllm/airace/     our engine-side code, one file per technique
├── third_party/     the attention kernel fork and two small kernel patches
└── docker/          image definitions
```

---

## Acknowledgments

Built on [vLLM](https://github.com/vllm-project/vllm) and its
[FlashAttention fork](https://github.com/vllm-project/flash-attention), with
[DeepGEMM](https://github.com/deepseek-ai/DeepGEMM), [FlashInfer](https://github.com/flashinfer-ai/flashinfer),
[CUTLASS](https://github.com/NVIDIA/cutlass) and [Triton](https://github.com/triton-lang/triton).
The prompt-shortening and draft-verification methods come from
[SpecPrefill](https://arxiv.org/abs/2502.02789) and Approximate Speculative Decoding
([arXiv 2608.03447](https://arxiv.org/abs/2608.03447)). Benchmarked with
[aiperf](https://github.com/ai-dynamo/aiperf), quality checked with
[lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) and
[RULER](https://github.com/NVIDIA/RULER).

Apache-2.0, like the upstream project. [NOTICE](NOTICE) lists every file we changed.
