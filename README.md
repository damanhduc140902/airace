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

[Overview](#overview) | [Quick Start](#quick-start) | [Serving Console](#serving-console) | [How It Works](#how-it-works) | [Results](#results) | [Documentation](#documentation) | [Blog](https://www.linkedin.com/pulse/draft/preview/7505112105193250816)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="airace/docs/assets/airace-architecture-dark.svg">
  <img alt="airace serving architecture" src="airace/docs/assets/airace-architecture-light.svg" width="100%">
</picture>

</div>

## Overview

`airace` is a serving stack for `Qwen/Qwen3.8-27B-FP8` on **one** NVIDIA H200, built by team MOE for the
final round of the Viettel AI Race 2026. It is a fork of **vLLM v0.28.0** with our changes written
directly into the tree rather than bolted on at run time.

The workload is a 900-second replay of recorded agentic coding sessions. Every turn re-sends a very long,
nearly unchanged context: prompts average **110k tokens** and peak at **996k**, while the answers are short
and bursty. Automatic prefix caching already serves 88 % of those tokens, so only about 6 % of a prompt is
genuinely recomputed. That inverts the usual intuition. The scarce resource is not compute, it is
**KV-cache capacity**, and anything that consumes GPU memory pays for itself twice: it evicts the prefix
cache, which forces recomputation, which shows up as latency. The clearest demonstration is that adding
speculative decoding on its own *costs* 8.4 points of score, because the drafter's weights evict 28.7 % of
the cache.

So we attacked the problem on three fronts. **Kernels:** removing FP8 two-level accumulation from the
FlashAttention-3 kernel is worth 2.0–2.5× at head_dim 256, an order of magnitude more than the published
numbers predict, and we store V transposed and pre-permuted in the paged KV cache so the kernel never
transposes it in registers. **Algorithms:** a speculative-prefill proxy prunes long messages with a 0.5B
attention scorer and freezes the cut per message so the prefix cache still hits, which cuts prompts by
62 % and is what finally makes speculative decoding profitable. **Systems:** CUDA graphs for the
gated-delta-net operator, a prefix checkpoint at the end of the prompt, and a fix that made CPU KV
offloading work at all for this hybrid model.

Measured with the organiser's exact command, the stack scores **ERS 0.8727 against a 0.2327 baseline** and
serves **507 requests in 900 seconds instead of 138**, with zero errors and zero preemptions. Everything
here is reproducible from this repository: `serve.sh`, then `bench.sh`.

---

## Quick Start

### Requirements

| | |
|---|---|
| GPU | 1× NVIDIA H200 141 GB (sm90a), driver 580.x |
| Host | ~200 GB RAM (the CPU KV offload store), 16 vCPU, ~60 GB free disk |
| Software | Docker with the NVIDIA container runtime, `git`, and the `hf` CLI for the weights |

### 1. Clone

```bash
git clone --recurse-submodules https://github.com/damanhduc140902/airace.git
cd airace
```

The submodule is CUTLASS, pinned to the commit the attention kernel is built against. If you already
cloned without it: `git submodule update --init --recursive`.

### 2. Weights

Three checkpoints, all used unmodified. The scorer is small and goes into the HuggingFace cache.

```bash
hf download Qwen/Qwen3.8-27B-FP8      --local-dir ~/models/Qwen3.8-27B-FP8
hf download z-lab/Qwen3.8-27B-DFlash2 --local-dir ~/models/Qwen3.8-27B-DFlash2
hf download Qwen/Qwen2.5-0.5B-Instruct
```

### 3. Build

Two ways, and they differ only in where the CUDA extensions come from.

```bash
# A. Overlay (about 15 seconds): our Python tree on top of the official vllm/vllm-openai:v0.28.0 image.
#    The attention kernel is then supplied separately - see step 3b.
bash airace/scripts/build_image.sh

# B. From source (1-2 hours): compiles everything, including the FA3 kernel from third_party/,
#    and needs no separate kernel file. This is the image we submit.
FULL=1 bash airace/scripts/build_image.sh
```

**3b. The attention kernel, only if you took the overlay path.** It is a 182 MB binary, so it is not in
git. Build it once, or drop a copy you already have at that path:

```bash
bash airace/scripts/build_kernel.sh          # ~40 min, writes third_party/prebuilt/_vllm_fa3_C.d9.so
```

### 4. Serve

```bash
bash airace/scripts/serve.sh
```

Two containers come up: the engine on `:8001` and the speculative-prefill proxy on `:8000`. Clients talk
to `:8000`. First start takes 9–10 minutes (weight load, `torch.compile`, CUDA-graph capture, warm-up);
the script waits for readiness and then prints the log line that proves each feature installed itself.
`bash airace/scripts/stop.sh` tears both down.

### 5. Use it

Open **http://localhost:8000/** for the [serving console](#serving-console), or send it OpenAI traffic:

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"Qwen/Qwen3.8-27B-FP8","messages":[{"role":"user","content":"Explain KV-cache eviction."}]}' \
  | python3 -c 'import json,sys; print(json.load(sys.stdin)["choices"][0]["message"]["content"])'
```

### 6. Score it

```bash
bash airace/scripts/bench.sh myrun
```

This runs the organiser's command unchanged — scenario `inferencex-agentx-mvp`, concurrency 20, 900 s,
`--max-context-length 500000`, seed 20260707 — and prints the ERS breakdown plus the server-side metrics.
Results land in `airace/results/myrun/`. It needs `aiperf` on the host; point at it with
`AIPERF=/path/to/aiperf` if it is not on `PATH`.

### Ablations

Every technique is an environment switch, so nothing needs rebuilding:

```bash
VLLM_ASD_B=0     bash airace/scripts/serve.sh   # exact rejection sampling instead of ASD
VLLM_NGRAM_N=0   bash airace/scripts/serve.sh   # no n-gram draft overlay
KEEP=1           bash airace/scripts/serve.sh   # proxy passes through, no pruning
DEC=0            bash airace/scripts/serve.sh   # no decode quantisation
PROXY=0          bash airace/scripts/serve.sh   # engine only, served directly on :8000
VLLM_FIX_GDNCG=0 VLLM_FIX_PTAIL=0 bash airace/scripts/serve.sh
```

The full list is at the top of [`vllm/airace/__init__.py`](vllm/airace/__init__.py).

---

## Serving Console

`http://localhost:8000/` is a live console served by the proxy itself. It answers the question this
workload actually turns on — how much of each prompt ever reaches the model, and what that buys — and it
lets you talk to the served model through exactly the path the benchmark uses.

| Panel | What it shows |
|---|---|
| **Right now** | requests per second, TTFT, TPOT, tokens per forward step, prefix-cache hit, fraction of the prompt kept — each with a three-minute sparkline |
| **Speculative prefill** | how much is pruned and how often a frozen cut is reused, scorer cost per pruned message, BM25 refills, scorer fallbacks |
| **Engine** | prefill and queue time per request, KV recomputed, draft acceptance, preemptions, KV-cache occupancy |
| **Try it** | a streaming chat box; paste a long document and watch the keep ratio move |

It is read-only and off the request path: the page polls `GET /airace/stats`, which reads the proxy's own
counters and scrapes the engine's Prometheus endpoint. Nothing a client sends is routed through it, the
cost during a benchmark is one metrics scrape per second per open tab, and a hidden tab stops polling.
Implementation: [`airace/proxy/dashboard.py`](airace/proxy/dashboard.py), one self-contained HTML page, no
CDN and no build step.

---

## How It Works

Three independent lines of work, each with its own document.

| Line | What it does | Read more |
|---|---|---|
| **Kernels** | FP8 attention at head_dim 256 — two-level accumulation removed (2.0–2.5×) and V pre-permuted in the KV cache so the producer transpose disappears; W4A16 GEMM tuned across the M range that 7-token speculative decoding produces; a Triton FP8 quantiser that is 2.8–3.0× and bitwise identical | [KERNELS.md](airace/docs/KERNELS.md) |
| **Algorithms** | speculative prefill (prompt −62 %), Approximate Speculative Decoding with a per-request regret ledger, and a lossless n-gram draft overlay | [ALGORITHMS.md](airace/docs/ALGORITHMS.md) |
| **Systems** | CUDA graphs for the gated-delta-net operator, a prefix-cache checkpoint at the end of the prompt, the CPU KV offload fix, scheduler policy | [SYSTEMS.md](airace/docs/SYSTEMS.md) |

Everything new lives in `vllm/airace/`; the engine itself is upstream v0.28.0 with small marked call sites
in 24 files under `vllm/`, plus `setup.py`, `docker/Dockerfile` and one cmake file. `grep -rn "\[airace\]" .`
shows every one of them, and [CHANGES.md](airace/docs/CHANGES.md) explains each with its reason.

---

## Results

Organiser's command, concurrency 20, 900 s, `--max-context-length 500000`, seed 20260707, one H200 141 GB.

| | Baseline (stock vLLM v0.28) | **airace** | |
|---|---:|---:|---:|
| **ERS** | 0.2327 | **0.8727** | **3.75×** |
| s_ttft / s_tpot | 0.3062 / 0.1592 | 0.8509 / 0.8946 | |
| Requests served in 900 s | 138 | **507** | +268 % |
| TTFT p50 / p90 | 927 / 4,637 ms | **204 / 484 ms** | −78 % / −90 % |
| TPOT p50 / p90 | 31.01 / 53.47 ms | **3.24 / 5.29 ms** | −89 % |
| Requests scoring 0 (TTFT / TPOT) | 35 / 24 | **1 / 1** | |
| Prefill / queue per request | 3,589 / 815.7 ms | **316 / 2.0 ms** | |
| Tokens per forward step | 1.00 | **4.73** | 4.7× |
| Prefix-cache hit | 78.1 % | **88.6 %** | |
| Errors / preemptions | 0 / 0 | 0 / 0 | |

The run is committed at [`airace/results/repo-run/ers.json`](airace/results/repo-run/ers.json) and was
produced end to end by the scripts above. Run-to-run noise on this configuration is ±0.003–0.005 ERS
(repeats: 0.8726 / 0.8727 / 0.8736 on one host, 0.8668 / 0.8713 / 0.8734 on another), so anything smaller
than that is not a result. [BENCHMARK.md](airace/docs/BENCHMARK.md) explains how the noise floor was
established and why it matters.

### Ablation ladder

Each rung is a full 900-second run; only the server configuration changes. Score = 100 × ERS, and `*`
marks a delta below the 2.04-point noise floor of that measurement session.

| # | Configuration | ERS | Score | Δ |
|---|---|---:|---:|---:|
| K0 | baseline (stock vLLM v0.28) | 0.2327 | 23.27 | – |
| K2 | + FA3 attention package (D9) | 0.4096 | 40.96 | **+17.69** |
| K4 | + W4A16 Humming GEMM | 0.4135 | 41.35 | +0.39 * |
| K5 | + DFlash2 speculative decoding, K=7 | 0.3296 | 32.96 | **−8.39** |
| K6 | + nodrop | 0.3661 | 36.61 | +3.65 |
| K7 | + emit-first | 0.3693 | 36.93 | +0.32 * |
| K8 | + CPU KV offload | 0.4028 | 40.28 | +3.35 |
| K9 | K5 + speculative prefill | 0.5628 | 56.28 | **+23.32** vs K5 |
| K10 | K9 + nodrop + emit + offload | 0.6511 | 65.11 | +8.83 vs K9 |
| — | + the full production stack | **0.8727** | **87.27** | |

Two readings matter more than the ordering. **Speculative decoding is a loss until the prompt shrinks:**
−8.39 alone, +23.76 once speculative prefill frees the cache it was evicting. And **demand reduction beats
capacity:** pruning (+23.32) is worth three times all of our capacity engineering combined (+7.32), because
cutting the prompt shortens prefill, the per-step KV read and the queue at the same time.

### Quality

The score is latency-only, so every lossy technique is gated separately.

| Gate | Reference | airace | |
|---|---:|---:|---|
| GPQA-Diamond CoT, temperature 1, concurrency 8 | 0.697 ± 0.033 | **0.7121 ± 0.032** | decode quantisation |
| RULER 32k / 128k | 92.3 / 89.7 | 71.0 / 67.0 | the price of KEEP = 0.20 |
| Internal long-context QA (41 AST-derived questions) | 97.6 % | 70.7 % | same cause |

Two findings there are worth repeating: a relaxed acceptance rule that looked free under greedy evaluation
was costing **12 GPQA points** under the sampling parameters the workload actually uses, and GPQA cannot
see prompt pruning at all, because its prompts are shorter than the 4096-token threshold at which the
proxy activates.

---

## Repository Layout

```plain
airace/
├── airace/                     everything of ours outside the engine
│   ├── proxy/                  speculative-prefill proxy + the serving console
│   ├── scripts/                build_image · build_kernel · serve · bench · stop
│   ├── tools/                  ERS scorer, loss breakdown, paired comparison, bitwise checks
│   ├── configs/                CUDA-graph sizes, Humming tile tables
│   └── docs/                   CHANGES · KERNELS · ALGORITHMS · SYSTEMS · BENCHMARK
├── vllm/
│   ├── airace/                 our engine-side code, one module per technique
│   └── ...                     vLLM v0.28.0, 24 files with marked [airace] call sites
├── third_party/
│   ├── vllm-flash-attn/        FA3 fork: the D9 attention kernel (+ AIRACE_d9.diff)
│   ├── humming-kernels-patch/  4 patched Humming headers
│   └── deepgemm-k2/            optional DeepGEMM promotion patch
└── docker/Dockerfile.airace    the overlay image used for the measurements
```

---

## Documentation

| Document | Contents |
|---|---|
| [CHANGES.md](airace/docs/CHANGES.md) | every file we touched in vLLM, what changed and why |
| [KERNELS.md](airace/docs/KERNELS.md) | FP8 two-level accumulation, the D9 cache layout, Humming tuning, the Triton quantiser |
| [ALGORITHMS.md](airace/docs/ALGORITHMS.md) | speculative prefill, ASD, the n-gram overlay, the quality gates |
| [SYSTEMS.md](airace/docs/SYSTEMS.md) | GDN CUDA graphs, ptail, KV offload, scheduler policy |
| [BENCHMARK.md](airace/docs/BENCHMARK.md) | how to reproduce a number, the ERS scale, the noise floor |

---

## Acknowledgments

Built on [vLLM](https://github.com/vllm-project/vllm) (Apache-2.0) and its
[FlashAttention fork](https://github.com/vllm-project/flash-attention) (BSD-3-Clause), with
[DeepGEMM](https://github.com/deepseek-ai/DeepGEMM), [FlashInfer](https://github.com/flashinfer-ai/flashinfer),
[CUTLASS](https://github.com/NVIDIA/cutlass), [Triton](https://github.com/triton-lang/triton) and the
`humming-kernels` W4 GEMM. Techniques implemented from their papers:
[SpecPrefill](https://arxiv.org/abs/2502.02789), Approximate Speculative Decoding (arXiv 2608.03447),
[FlashAttention-3](https://arxiv.org/abs/2407.08608). Benchmarked with
[aiperf](https://github.com/ai-dynamo/aiperf); quality gated with
[lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) and
[RULER](https://github.com/NVIDIA/RULER).

Licensed Apache-2.0, like the upstream project. [NOTICE](NOTICE) lists every modified file.
