# Reproducing a number

## The command

One command, unchanged, for every configuration in this repository. Changing any of these parameters makes
the result incomparable:

```bash
aiperf profile \
  --scenario inferencex-agentx-mvp \
  --public-dataset semianalysis_cc_traces_weka_062126 \
  --max-context-length 500000 \
  --url http://127.0.0.1:8000 \
  --model Qwen/Qwen3.8-27B-FP8 \
  --tokenizer ~/models/Qwen3.8-27B-FP8 \
  --tokenizer-trust-remote-code \
  --endpoint-type chat \
  --concurrency 20 \
  --benchmark-duration 900 \
  --random-seed 20260707 \
  --workers-max 4
```

`airace/scripts/bench.sh <TAG>` runs exactly this and scores the result.

**`--max-context-length 500000` does not truncate input.** The scenario sets
`forbid_input_truncation=True`; the flag filters whole conversations by their peak context. Of the 393
traces in the dataset, 174 are eligible at 204,800 and **315 at 500,000**, and 95 of those peak between
262,144 and 500,000. A server started with `--max-model-len 262144` returns 4xx mid-conversation on those
95 and forfeits about 30 % of the pool. The model's `max_position_embeddings` is 262,144, so serving at
500k needs `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1` (set by `serve.sh`).

The other two parameters that are easy to get wrong: `--served-model-name` must publish
`Qwen/Qwen3.8-27B-FP8` (the organizer sends the long name; a server publishing only the short one returns
`model_not_found` and scores zero for the whole run), and `--gpu-memory-utilization` must be 0.87 rather
than 0.90. At 0.90 the engine claims about 142 GB, leaving 0.3 GB, and the proxy's scorer hits CUDA OOM and
falls back silently to a much weaker heuristic (13 of 88 messages in one run). At 0.87 there is 5.6 GB of
headroom, the scorer uses about 2.5 GB, and there are zero fallbacks. We accept a ~3 % GPU handicap for it.

## The score

```
ERS = mean_i [ w · s(TTFT_i) + (1-w) · s(TPOT_i) ]
s(x) = clamp((C - x) / (C - F), 0, 1) ^ gamma
TTFT: F = 100 ms, C = 2000 ms      TPOT: F = 1 ms, C = 50 ms      gamma = 2, w = 0.5
```

A request that errors, times out or returns no output token scores 0.

Two properties decide what is worth optimizing:

* **There is a hard ceiling.** A request above 2,000 ms TTFT scores exactly zero and pulling it back to
  1,999 ms is worth nothing. On our final run, rescuing *every* dead request to exactly the ceiling would
  add **+0.0000**. Effort belongs in the 250–2,000 ms band, where the loss actually lives.
* **There is a real floor.** A request faster than 100 ms is clamped at 1.0. At the final configuration
  102 of 507 requests are already clamped, so further TTFT work only pays on the rest. This is why
  `airace/tools/ers.py` prints a *sensitivity* line (a uniform −50 ms is worth +0.0167, −100 ms +0.0305)
  rather than raw latency deltas.

## The noise floor

**Two identical configurations, same host, same day, same seed, differ.** We discovered this by finding two
archived runs we had treated as different configurations and which were in fact identical — same ASD
parameters, same n-gram parameters, prune keep 50.0331 % vs 50.0349 %, same command, same seed, same host —
scoring **0.7857 and 0.8061**. That is 0.0204 ERS.

The variance scales with the number of requests that die on TTFT (each one costs about 0.004 ERS at
N ≈ 500), so it is configuration-dependent:

| Configuration | repeats | spread |
|---|---|---|
| KEEP 0.5 (17–22 dead requests) | 0.7857 / 0.8061 | 0.0204 |
| final (0–4 dead requests) | 0.8726 / 0.8736 (one host); 0.8668 / 0.8713 / 0.8734 (another) | 0.003–0.005 |

Rules we apply throughout:

1. a delta below the noise floor of that session is reported as *not distinguishable from noise*, never as
   an improvement;
2. such steps are judged on low-noise physical indicators instead — prefill ms/request, TTFT p50, TPOT p50,
   tokens per step, prefix-cache hit rate;
3. where a small delta matters, use `airace/tools/pair_cmp_btc.py`, which matches requests between two runs
   by trace, turn and kind and compares them pairwise rather than comparing aggregates.

A second, independent noise scale: the D9 kernel is provably bitwise identical to its predecessor
(900/900 cases), so the draft acceptance rate *must* be unchanged between two configurations that differ
only by it. Measured tokens per step: 2.71 vs 2.87, i.e. ±0.16 (about 6 %).

## Confirming the server is running what you think

A mis-started server wastes 25 minutes. `serve.sh` prints the log lines that prove each feature installed
itself, and `bench.sh` refuses to start if the proxy is not answering. The signatures:

| Log line | Confirms |
|---|---|
| `[d9] FA3 fp8 attention with pre-permuted column-major V cache` | the D9 cache layout |
| `[d9] flash_attn_interface.maybe_contiguous patched` | a column-major V actually reaches the kernel |
| `[humming] on: scheme=int4 group=64 max_tokens=64` + `converted N layers` | W4A16 decode |
| `[humming] drafter: converted 32 linears | bf16 3.59 GB -> int4 0.95 GB` | the int4 drafter |
| `speculative_config=SpeculativeConfig(method=dflash, num_spec_tokens=7)` | DFlash2 |
| `[asd] B=16 g=0.25 M=2 ... regret=argmax` | the ASD acceptance rule |
| `[ngram] calls=... match=... overwritten=...` | the n-gram overlay (printed periodically) |
| `[gdncg] graphs=1152 replay=... eager=...` | the GDN CUDA graphs |
| `[ptail] ready: block_size=1664 KV groups=15 (mamba 10)` | prefix checkpointing |
| `[gdnmemo2] builder #10 ... shared=True` then `fast hits=...` | the memoized GDN metadata |
| `proxy up (airace-proxy :8000, scorer=attn keep=0.2 ...)` | speculative prefill is active |

## Quality gates

```bash
# GPQA-Diamond, chain of thought, at the sampling parameters the workload uses
lm_eval --model local-chat-completions \
        --model_args model=Qwen/Qwen3.8-27B-FP8,base_url=http://127.0.0.1:8000/v1/chat/completions,num_concurrent=8 \
        --tasks gpqa_diamond_cot_zeroshot --gen_kwargs temperature=1,top_p=0.95,top_k=20
```

Temperature 0 is **not** a valid gate for an acceptance-rule change: the greedy branch of the rejection
kernel does not execute the modified line at all (see [ALGORITHMS.md](ALGORITHMS.md#the-cautionary-tale-relaxed-threshold-acceptance)).

GPQA cannot see prompt pruning either — its prompts are shorter than the 4,096-token threshold at which the
proxy activates. Use RULER at 32k/128k for that.

## Artifacts

`airace/results/<TAG>/` holds everything needed to re-read a run later: `ers.json`,
`profile_export.jsonl` (per-request latencies), `server_metrics_export.json` / `metrics_after_bench.txt`
(the Prometheus dump: prefix-cache hit, recomputed KV, queue, prefill, acceptance), `prune_stats.json`
(how many messages were cut and at what retention) and the tail of the engine log.
