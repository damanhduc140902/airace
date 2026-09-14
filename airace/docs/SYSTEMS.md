# Systems

We deliberately did not write a serving engine. vLLM v0.28 already implements, correctly and at production
quality, most of what a competitive submission needs; re-implementing it would have consumed the whole
budget for no gain. What follows is what we reused, and the patches that make those pieces coexist on one
GPU.

## What we reuse from vLLM, and why

| Component | Why it matters here |
|---|---|
| Automatic prefix caching | The single most important feature. Agentic traces resend nearly identical context every turn; measured hit rate 88.5 %, so only ~5.8 % of a prompt is recomputed. Every other decision is downstream of protecting this number |
| PagedAttention / paged KV cache | Makes 500k-token contexts and 1.65 M cached tokens feasible without fragmentation; also the precondition for the D9 cache layout |
| FP8 KV cache | Halves the KV footprint versus bf16, directly buying prefix-cache retention (and it is the source of the accumulation risk in [KERNELS.md](KERNELS.md) — a real trade-off, not a free win) |
| Rust frontend | Removes Python HTTP, tokenisation and detokenisation from the critical path. At the final configuration TTFT p50 is 202 ms, of which ~31 ms is our proxy — the frontend has to be cheap for that budget to close |
| V1 scheduler, continuous batching, chunked prefill | Interleaves long prefills with ongoing decode; `--max-num-batched-tokens 16384` bounds head-of-line blocking. Zero preemptions at the final configuration |
| Speculative-decoding framework | Drafter integration, batched verification and the Triton rejection kernel our ASD rule extends. We changed the acceptance rule, not the plumbing |
| torch.compile / Inductor + piecewise CUDA graphs | Removes launch overhead on decode steps; we extend it with full-graph capture for the GDN operator |
| DeepGEMM FP8 and FlashInfer GDN kernels | Prefill GEMM at 1,357–1,473 TFLOPS and the gated-delta-net chunk kernels for 48 of 64 layers. Our benchmarking confirmed there was no faster alternative |
| CPU KV offload connector | 143 GiB of host memory as a second-level KV store, worth +3.35 ERS points |
| OpenAI-compatible server, streaming, reasoning parser | Required by the benchmark scenario, and what makes this a real serving system rather than an offline harness |

---

## CUDA graphs for the gated-delta-net operator

Qwen3.8 is a hybrid: 16 full-attention layers and **48 gated-delta-net layers**. vLLM captures CUDA graphs
only for pure decode steps, so those 48 layers ran eagerly on every prefill and mixed step — about 30 kernel
launches per layer, and a warm prefill step was CPU-bound at 50–70 ms with the GPU idle.

We normalise the layout **inside** the custom operator so the whole thing can be captured per (layer, token
bucket):

* spec-decode rows are padded to `D_MAX` requests with dummy zero-length requests (state `NULL_BLOCK_ID`,
  `num_accepted = 1`), exactly as vLLM pads its own decode graphs;
* every non-spec request is one sequence of the chunk kernel, padded to `R_MAX` sequences, tokens padded to
  the bucket, and the padding rows belong to one dummy sequence whose state goes to a scratch slot;
* the varlen `conv1d` gets a static grid `P_PAD/8 + R_MAX` with static `batch_ptr` / `token_chunk_offset_ptr`;
* inputs are gathered *eagerly* into static buffers at their real size and outputs scattered back eagerly,
  so the graph body only ever touches static buffers.

24 buckets up to 2048 tokens; capture happens only during warm-up, and a bucket without a graph falls back
to the eager path while serving. A boot captures 1,152 graphs in a few seconds.

Two traps are worth recording. The scratch state slot must be a **real** block, because the `conv1d`
forward kernel skips any sequence whose cache index is `NULL_BLOCK_ID`; we take the last block of the KV
pool and withdraw it from the allocator in `Scheduler.__init__`, after the worker has allocated the
tensors, and verify afterwards that the pool really shrank (otherwise the graph path disables itself). And
writing that index with `tensor[R] = int` assigns a Python scalar into CUDA memory, which is a
**synchronous H2D copy** — once per layer, 48 times per step. Replacing it with `fill_` and keying the
staging cache on a step counter cut warm-step CPU time from 60–67 ms to 26–29 ms and warm TTFT p50 from
268 ms to 260–262 ms, with the output verified identical to the eager path on 8 parallel greedy requests.

A related change, `gdn_strided.py`, is a stride-aware copy of the FLA recurrent kernel: identical
arithmetic, but the addressing takes per-tensor token strides, so q/k/v can be views into the packed conv
output and a/b views into the packed projection. That removes a `torch.cat` and two `.contiguous()` copies
per GDN layer per decode step — about three small kernels × 48 layers.

Finally, the GDN attention-metadata builder is memoised across the ~10 KV groups of a step
(`gdn_attn.py`): the groups differ only in their state indices, but the builder was running in full for
each one because the memo key used object identity of tensors that are rebuilt per group. With a
content-based key, shared buffers across the 10 builders, and a gather instead of ~20 ops plus 3 H2D
copies for groups 1–9, this is lossless (300/300 bitwise checks) and worth +0.0047 s_tpot in a paired
comparison — TPOT mean 3.84 → 3.70 ms, p99 13.4 → 9.1 ms.

---

## ptail: a prefix-cache checkpoint at the end of the prompt

vLLM caches prefixes at block boundaries — 1,664 tokens for this model. In the trace, the prompt of turn
k+1 is the prompt of turn k plus its answer, so the shared prefix is `L-1` tokens; but the cache hit stops
at the last block boundary and the warm turn recomputes `L mod 1664` tokens, about 830 on average.

ptail checkpoints the recurrent GDN state and the attention KV at `T = start + floor((L-1-start)/64)*64`
inside the last prefill chunk and registers a hash for `tokens[P*1664:T]`, so the next turn hits the cache
at `T` instead:

* **producer** (`KVCacheManager.allocate_slots` of the last chunk): pick `T`, allocate one copy-on-write
  block per GDN group, and attach `{req: (T, cows)}` to this step's `SchedulerOutput`;
* **worker** (the GDN core): the FlashInfer chunk kernel with `state_checkpoints` returns the exact fp32
  state at `T` — bitwise identical to the unsplit run — which is written to the copy-on-write slot together
  with the conv state (the 3 input tokens before `T`);
* **publish**: once the worker confirms, the hash goes onto block `P` of the attention groups (and is kept
  when that block later fills) and onto the copy-on-write blocks;
* **consumer** (`KVCacheManager.get_computed_blocks`): after the ordinary block-aligned hit, look up a
  checkpoint on the same parent hash, verify the token hash, and return `num_computed = T`.

At most 16 checkpoints are kept (LRU) and a hit consumes its checkpoint, since the next turn will produce a
new one. Worth about +0.011 s_ttft. It is strictly more precise than vLLM's fine-grained 128-token prefix
matching, which conflicts with the block-hash chain.

A latent defect is worth recording because a competition score cannot see it: without the pruning proxy,
ptail trips `assert blk.block_hash_num_tokens is not None` and kills the engine after about six minutes of
load. The shipped configuration never reaches that boundary because pruning keeps contexts below it — but
that is data, not design. A guard that falls back to the original path instead of asserting is the right
fix for production.

---

## Scheduler and memory policy

**nodrop.** vLLM drops the last matching prefix-cache block when an eagle-family drafter is present,
because the drafter's KV for that block may be stale. DFlash2 is in that family, so the block was being
dropped on every request. The drafter's KV for *full* prompt blocks is stable after prefill, so we keep it
(`use_eagle=False` for the KV cache manager and the scheduler). Worth +3.65 points in the ablation —
though, notably, **not for the reason its documentation claims**: recomputed KV actually *increased*
(62,286 → 65,693 tokens) and the prefix-hit rate did not recover (43.3 % → 38.7 %). The whole gain came
from decode (TPOT p50 14.58 → 11.26 ms, tokens/step 2.72 → 2.85). The arithmetic explains it: it can rescue
at most one block (1,664 tokens) while that configuration was losing 43,414 tokens per request. Attribute a
gain to the mechanism the metrics support, not to the one in the docstring.

**emit-first.** In `step_with_batch_queue`, when the oldest queued step has just finished a request's
prompt, we wait for the GPU and release that first token before scheduling the next step. It applies to
about 2 % of steps, so TPOT does not move. It reduced TTFT p50 by 76 % (5,086 → 1,222 ms) at the rung where
it was measured — and bought **nothing**, because the rescued requests were still above the 2,000 ms
ceiling: s_ttft +0.029 was cancelled by s_tpot −0.023, net +0.003. Under a saturating metric, a large
latency improvement in the wrong band is worth zero. We keep it because at the final configuration the
band is right.

**CPU KV offload.** `SchedulerOffloadConfig.from_spec` saw `speculative_config.use_eagle() = True` and,
finding no explicit eagle group, marked **all 15 KV groups** as eagle groups. Consequences: the store
dropped the last full chunk of every group, and lookups in the Mamba groups (sliding window of one chunk,
because only one state is needed) required two consecutive chunks with state, which mamba-align layout
never provides — measured 0 hits out of 3.96 M queries. Clearing the flag (same assumption as nodrop)
makes the offload work: +3.35 ERS points.

**Host-side cost.** Two changes remove CPU time from the critical path of a new request: text-only prompts
write their M-RoPE positions as an `arange` straight into the GPU buffer instead of building three Python
lists of 90k integers (~12 ms), and `async_tensor_h2d` uses numpy for long lists (2–3× faster than
`torch.tensor(list)`) and skips `pin_memory` for short ones (`cudaHostAlloc` costs ~3 ms per call, three
calls per prefill step). Both are bitwise identical.

**Warm-up.** vLLM's warm-up prefills 9 tokens per request, so every Triton kernel of a 16k chunk — conv1d,
the quantiser, `prepare_dflash_inputs` with its power-of-two `BLOCK_SIZE` — was still JIT-compiling while
serving real traffic. We add 43 real prefill lengths and the top-k/top-p kernel, and capture the GDN graphs
in the same pass.

---

## Where the score still goes

At the final configuration the residual loss decomposes as follows (measured, not estimated):

| Band | Requests | ERS lost | Interpretation |
|---|---:|---:|---|
| TTFT 100–250 ms | 215 | 0.0167 | just above the floor, almost entirely proxy overhead |
| TTFT 250–500 ms | 126 | 0.0302 | **largest single loss**: warm-turn prefill plus proxy |
| TTFT 500–1000 ms | 42 | 0.0224 | head-of-line blocking behind long prefills |
| TTFT 1–2 s | 11 | 0.0099 | same cause, worse instance |
| TTFT > 2 s (dead) | 4 | 0.0041 | unrecoverable; rescuing them to the ceiling is worth 0.0000 |
| TPOT 2–5 ms | 414 | 0.0414 | the steady-state decode step |
| TPOT 5–10 ms | 65 | 0.0131 | steps with 5–8 concurrent requests |
| TPOT > 10 ms | 7 | 0.0035 | a long prefill interleaved into a decode step |

The decisive observation is that **TTFT p50 does not grow with input length**: requests with ISL < 10k cost
about 228 ms, the same as requests with ISL > 200k. This is not a long-context problem; it is a fixed
per-request overhead of about 200 ms sitting directly on top of a 100 ms scoring floor — proxy scoring
~31–80 ms, HTTP and queueing ~20 ms, and a warm prefill of two steps (~2,450 genuinely new tokens, roughly
84 ms of GPU kernel time). That is why the last round of work went into making the scorer faster rather
than the model faster, and why the remaining headroom is there too.
