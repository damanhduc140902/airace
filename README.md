# airace — Qwen3.8-27B-FP8 serving on a single H200

<p align="center">
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-Apache--2.0-blue.svg"></a>
  <img alt="Base" src="https://img.shields.io/badge/base-vLLM%20v0.28.0-3c6df0.svg">
  <img alt="GPU" src="https://img.shields.io/badge/GPU-1%C3%97%20NVIDIA%20H200-76b900.svg">
  <img alt="ERS" src="https://img.shields.io/badge/ERS-0.2327%20%E2%86%92%200.8727-success.svg">
</p>

Team **MOE** — Viettel AI Race 2026, LLM Inference Optimization (final round).

This is our serving stack for `Qwen/Qwen3.8-27B-FP8` on **one** H200, scored on a 900-second replay of
agentic coding traces. It is a fork of **vLLM v0.28.0** with the changes written directly into the tree:
a rebuilt FP8 attention kernel, a W4A16 decode path, a speculative-prefill proxy, and a draft-and-verify
chain that turns speculative decoding from a net loss into the second largest win.

**Result: ERS 0.2327 → 0.8727 (3.75×)** on the organiser's exact command — 507 requests served in 900 s
instead of 138, first token in 204 ms instead of 927 ms, 3.24 ms per output token instead of 31.0 ms.

---

## Contents

1. [Why this workload is hard](#why-this-workload-is-hard)
2. [Results](#results)
3. [Architecture](#architecture)
4. [Quick start](#quick-start)
5. [What we changed in vLLM](#what-we-changed-in-vllm)
6. [Ablation ladder](#ablation-ladder)
7. [Quality](#quality)
8. [Repository layout](#repository-layout)
9. [Documentation](#documentation)
10. [Acknowledgements](#acknowledgements)

---

## Why this workload is hard

The trace is an agentic coding session replayed through `aiperf`: every turn re-sends a very long,
nearly unchanged context. Prompts average **110k tokens** and peak at **996k**, while output is short
and bursty (p50 335 tokens).

| Property | Value | Consequence |
|---|---|---|
| Mean prompt | 110,906 tokens | context, not generation, dominates |
| Prefix-cache hit (final) | 88.5 % | only ~5.8 % of a prompt is really recomputed |
| KV capacity on one H200 | 1.65–3.0 M tokens | **the binding resource** |
| Scoring floor / ceiling | TTFT 100 / 2000 ms, TPOT 1 / 50 ms | a request above the ceiling scores zero; below the floor it cannot improve |

The consequence drives every decision here: **an optimisation must be judged by the KV cache it
displaces, not by the FLOPs it saves.** Speculative decoding, the technique with the strongest published
numbers, costs 8.4 points on its own because the drafter's weights evict 28.7 % of the cache.

---

## Results

Measured with the organiser's command (concurrency 20, 900 s, `--max-context-length 500000`,
seed 20260707), on one H200 141 GB.

| | Baseline (stock vLLM v0.28) | **This repo** | Change |
|---|---:|---:|---:|
| **ERS** | 0.2327 | **0.8727** | **+0.6400 (3.75×)** |
| s_ttft / s_tpot | 0.3062 / 0.1592 | 0.8509 / 0.8946 | |
| Requests served in 900 s | 138 | **507** | +268 % |
| TTFT p50 / p90 | 927 / 4,637 ms | **204 / 484 ms** | −78 % / −90 % |
| TPOT p50 / p90 | 31.01 / 53.47 ms | **3.24 / 5.29 ms** | −89 % |
| Requests scoring 0 (TTFT / TPOT) | 35 / 24 | **1 / 1** | |
| Prefill per request | 3,589 ms | **316 ms** | −91 % |
| Queue per request | 815.7 ms | **2.0 ms** | −99.8 % |
| Tokens per forward step | 1.00 | **4.73** | 4.7× |
| Preemptions / errors | 0 / 0 | 0 / 0 | |

That run is `airace/results/repo-run/ers.json`, produced end to end by the scripts in this repository.
The same code as a patch stack on the same host scored 0.8736 and 0.8726 the day before, so the port is
reproduced to within the noise. Run-to-run noise on this configuration is ±0.003–0.005 ERS (repeats
0.8726 / 0.8727 / 0.8736 here, 0.8668 / 0.8713 / 0.8734 on another host). Anything smaller is not a result.

---

## Architecture

```mermaid
flowchart TB
    C["aiperf / OpenAI client<br/>ISL 4k-500k, streaming"] --> P

    subgraph P["Speculative-prefill proxy  ·  :8000  ·  airace/proxy"]
      direction TB
      P1["messages >= 4096 tokens, first time seen"]
      P2["Qwen2.5-0.5B, 9 layers, window 8192<br/>attention query -> message, layers 6/9"]
      P3["keep HEAD 256 + TAIL 512 + top units to KEEP=0.20<br/>BM25 refill, freeze by sha256(message)"]
      P1 --> P2 --> P3
    end

    P -->|"110,906 -> 41,923 tokens"| E

    subgraph E["vLLM v0.28 engine  ·  :8001  ·  this fork"]
      direction TB
      S["Rust frontend -> V1 scheduler -> chunked prefill<br/>prefix caching 88.5 % · 143 GiB CPU KV offload"]
      subgraph PRE["Prefill"]
        A1["FA3 fp8 attention, D9 column-major V cache"]
        A2["DeepGEMM fp8 + Triton quantiser (2.8-3.0x)"]
        A3["GDN core in CUDA graphs · ptail checkpoint"]
      end
      subgraph DEC["Decode"]
        B1["DFlash2 drafter K=7 (int4) + n-gram overlay"]
        B2["ASD verifier B=16"]
        B3["Humming W4A16 MLP · int8 lm_head"]
      end
      S --> PRE --> DEC
    end

    E -->|"TTFT p50 202 ms · TPOT p50 3.30 ms"| C
```

Three independent lines of work, each with its own document:

| Line | What it does | Doc |
|---|---|---|
| **Kernels** | FP8 attention at head_dim 256 (2.0–2.5× by removing two-level accumulation, plus a column-major V cache that deletes the producer transpose), W4A16 GEMM tuned across the speculative-decoding M-range, a Triton FP8 quantiser | [KERNELS.md](airace/docs/KERNELS.md) |
| **Algorithms** | Speculative prefill (prompt −62 %), Approximate Speculative Decoding, an n-gram draft overlay | [ALGORITHMS.md](airace/docs/ALGORITHMS.md) |
| **Systems** | GDN CUDA graphs, prefix checkpointing at the end of the prompt, CPU KV offload fixes, scheduler policy | [SYSTEMS.md](airace/docs/SYSTEMS.md) |

---

## Quick start

Requirements: one H200 (sm90a), NVIDIA driver 580.x, Docker, ~200 GB host RAM for the CPU KV offload,
and the model weights.

```bash
git clone --recurse-submodules https://github.com/<org>/airace.git
cd airace

# 1. weights (read-only, never modified)
hf download Qwen/Qwen3.8-27B-FP8      --local-dir ~/models/Qwen3.8-27B-FP8
hf download z-lab/Qwen3.8-27B-DFlash2 --local-dir ~/models/Qwen3.8-27B-DFlash2
hf download Qwen/Qwen2.5-0.5B-Instruct           # proxy scorer, into ~/.cache/huggingface

# 2. the attention kernel (~40 min; skip if you have third_party/prebuilt/_vllm_fa3_C.d9.so)
bash airace/scripts/build_kernel.sh

# 3. the serving image (~15 s: our Python tree on top of vllm/vllm-openai:v0.28.0)
bash airace/scripts/build_image.sh

# 4. serve  (engine :8001 behind the proxy :8000, ~9-10 min to boot)
bash airace/scripts/serve.sh

# 5. score it with the organiser's command (900 s)
bash airace/scripts/bench.sh myrun
```

`bash airace/scripts/build_image.sh` with `FULL=1` builds everything from source instead (1–2 hours),
including the attention kernel; that is the image we submit.

Ablations are environment switches, no rebuild:

```bash
VLLM_ASD_B=0        bash airace/scripts/serve.sh   # exact rejection sampling
VLLM_NGRAM_N=0      bash airace/scripts/serve.sh   # no n-gram overlay
KEEP=1              bash airace/scripts/serve.sh   # proxy in pass-through (no pruning)
DEC=0               bash airace/scripts/serve.sh   # no decode quantisation
VLLM_FA_D9=0        bash airace/scripts/serve.sh   # stock KV layout (needs a stock kernel too)
VLLM_FIX_GDNCG=0 VLLM_FIX_PTAIL=0 bash airace/scripts/serve.sh
```

The full list is at the top of [`vllm/airace/__init__.py`](vllm/airace/__init__.py).

---

## What we changed in vLLM

Everything new lives in **`vllm/airace/`**; the rest of the engine is vLLM v0.28.0 with small, marked
call sites (`grep -rn "\[airace\]" vllm/`). 24 files are touched; the complete map with the reason for
each one is in [CHANGES.md](airace/docs/CHANGES.md).

| Area | Module | What it is |
|---|---|---|
| Attention | `airace/d9_kvcache.py` + `third_party/vllm-flash-attn` | V stored transposed and pre-permuted in the paged KV cache so FA3 loads it by TMA and never transposes it in registers; the fork also repairs four defects that made the `V_colmajor` path unreachable |
| GEMM | `airace/humming.py` | W4A16 (int4 g64) for the MLP and projections at M ≤ 64, int8 lm_head, int4 drafter, with a tile table swept per M-band |
| Quantiser | `airace/fastquant.py`, `airace/fused_mlp.py` | Triton per-token-group FP8 quantiser (2.8–3.0×, bitwise identical); the MLP variant fuses SiLU·up into it |
| Spec decode | `airace/asd.py`, `airace/ngram.py` | regret-budgeted acceptance in the rejection-sampler kernel; a prompt-lookup overlay that rewrites the draft when the text repeats |
| Scheduling | `airace/ptail.py`, `airace/gdn_cudagraph.py` | prefix-cache checkpoint at the end of the prompt; CUDA graphs for the gated-delta-net operator on prefill steps |
| Proxy | `airace/proxy/spec_prefill_proxy.py` | OpenAI-compatible front end that prunes long messages with a 0.5B attention scorer and freezes the result per message |

---

## Ablation ladder

Every rung is a full 900-second run of the organiser's command; only the server configuration changes.
Score = 100 × ERS. `*` marks a delta below the 2.04-point noise floor of that measurement session.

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
| — | + the full production stack (ptail, GDN graphs, fused quantiser, ASD, n-gram, decode quantisation) | **0.8727** | **87.27** | |

Two readings matter more than the ordering:

* **Speculative decoding is a loss until the prompt shrinks.** −8.39 alone, +23.76 once speculative
  prefill frees the KV cache it was evicting. The cost of a drafter is the cache it displaces.
* **Demand reduction beats capacity.** Speculative prefill (+23.32) is worth three times all of our
  capacity engineering combined (+7.32), because cutting the prompt shortens prefill, the per-step KV
  read and the queue at the same time.

---

## Quality

The score is latency-only, so every lossy technique is gated separately.

| Gate | Baseline | This repo | Note |
|---|---:|---:|---|
| GPQA-Diamond CoT, temperature 1, concurrency 8 | 0.697 ± 0.033 | **0.7121 ± 0.032** | decode quantisation (int4 MLP, int8 lm_head, int4 drafter) |
| RULER 32k / 128k, no pruning | 92.3 / 89.7 | 71.0 / 67.0 | the price of KEEP = 0.20 |
| Internal long-context QA (41 AST-derived questions) | 97.6 % | 70.7 % | same cause |

The KEEP sweep and the reasoning behind choosing 0.20 are in
[ALGORITHMS.md](airace/docs/ALGORITHMS.md#speculative-prefill). Two findings there are worth repeating:
a relaxed acceptance rule that looked free under greedy evaluation was costing **12 GPQA points** under
the sampling parameters the workload actually uses, and GPQA cannot see prompt pruning at all because its
prompts are shorter than the 4096-token threshold.

---

## Repository layout

```
airace/
├── airace/                     everything that is ours outside the engine
│   ├── proxy/                  speculative-prefill proxy (OpenAI-compatible front end)
│   ├── scripts/                build_image · build_kernel · serve · bench · stop
│   ├── tools/                  ERS scorer, loss breakdown, paired comparison, bitwise checks
│   ├── configs/                CUDA-graph sizes, Humming tile tables
│   └── docs/                   CHANGES · KERNELS · ALGORITHMS · SYSTEMS · BENCHMARK
├── vllm/
│   ├── airace/                 our engine-side code (one module per technique)
│   └── ...                     vLLM v0.28.0, 24 files with marked [airace] call sites
├── third_party/
│   ├── vllm-flash-attn/        FA3 fork: the D9 attention kernel (+ AIRACE_d9.diff)
│   ├── humming-kernels-patch/  4 patched Humming headers
│   └── deepgemm-k2/            optional DeepGEMM promotion patch
└── docker/Dockerfile.airace    overlay image used for the measurements
```

---

## Documentation

| Document | Contents |
|---|---|
| [airace/docs/CHANGES.md](airace/docs/CHANGES.md) | every file we touched in vLLM, what changed and why |
| [airace/docs/KERNELS.md](airace/docs/KERNELS.md) | FP8 two-level accumulation, the D9 cache layout, Humming tuning, the Triton quantiser |
| [airace/docs/ALGORITHMS.md](airace/docs/ALGORITHMS.md) | speculative prefill, ASD, the n-gram overlay, the quality gates |
| [airace/docs/SYSTEMS.md](airace/docs/SYSTEMS.md) | GDN CUDA graphs, ptail, KV offload, scheduler policy |
| [airace/docs/BENCHMARK.md](airace/docs/BENCHMARK.md) | how to reproduce a number, the ERS scale, the noise floor |

---

## Acknowledgements

Built on [vLLM](https://github.com/vllm-project/vllm) (Apache-2.0) and its
[FlashAttention fork](https://github.com/vllm-project/flash-attention) (BSD-3-Clause), with
[DeepGEMM](https://github.com/deepseek-ai/DeepGEMM), [FlashInfer](https://github.com/flashinfer-ai/flashinfer),
[CUTLASS](https://github.com/NVIDIA/cutlass), [Triton](https://github.com/triton-lang/triton) and the
`humming-kernels` W4 GEMM. Techniques we implemented from their papers:
[SpecPrefill](https://arxiv.org/abs/2502.02789), Approximate Speculative Decoding (arXiv 2608.03447),
[FlashAttention-3](https://arxiv.org/abs/2407.08608). The benchmark client is
[aiperf](https://github.com/ai-dynamo/aiperf); quality gates use
[lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) and
[RULER](https://github.com/NVIDIA/RULER).

Licensed Apache-2.0, like the upstream project. See [NOTICE](NOTICE) for the list of modified files.
