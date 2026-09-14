# Algorithms

Three techniques change *how much work the model does*, as opposed to how fast a kernel runs. One of them
is a net loss on its own and only pays once another one is in place, which is the most transferable
finding in this repository.

---

## Speculative decoding is a net loss on this workload

The baseline emits 1.00 token per decode step and 76 % of its requests sit in the 20–50 ms TPOT band, so
speculative decoding is the obvious remedy. DFlash2 advertises about 2× output-token throughput against
about 1.5× for an MTP head, so we took DFlash2 with `num_speculative_tokens = 7`.

Added to the kernel-optimized stack it did exactly what it promises on decode — and cost 8.39 points:

| | before DFlash2 | after | |
|---|---:|---:|---|
| ERS | 0.4135 | 0.3296 | **−8.39 points** |
| s_tpot | 0.3582 | 0.4331 | better, as promised |
| TPOT p50 | 20.39 ms | 14.58 ms | better, as promised |
| tokens per step | 1.00 | 2.72 | better, as promised |
| s_ttft | 0.4687 | **0.2261** | collapsed |
| TTFT p50 | 592 ms | **5,002 ms** | collapsed |
| requests dead on TTFT | 33 | **74** | doubled |

The causal chain runs entirely through memory, and every link is measured:

```
drafter weights occupy GPU memory
  -> KV cache          2,700,325 -> 1,924,636 tokens   (-28.7 %)
  -> prefix cache has no room to retain blocks
  -> prefix-cache hit  82.79 % -> 43.25 %
  -> prompt recomputed 17.4 % -> 56.3 %
  -> prefill           1,683 -> 5,905 ms per request
  -> queueing          159 -> 3,678 ms per request
  -> TTFT collapses, and preemptions appear for the first time (0 -> 11)
```

**On a long-context workload whose performance rests on prefix caching, the cost of a speculative decoder
is not its compute — it is the KV cache it evicts.** Published speedups are measured at fixed KV capacity
and do not transfer. This is why the rest of the algorithmic work went into *reducing memory demand*
rather than into a better drafter.

---

## Speculative prefill

We looked for something that attacks prefill cost, KV footprint and decode cost at once, and found
[SpecPrefill](https://arxiv.org/abs/2502.02789): use a small model to decide which prompt tokens matter,
and forward only those.

For each user or tool message of at least 4,096 tokens, seen for the first time:

1. Build a **query** — the first user message, the preceding assistant turn, and up to three following
   messages (last 256 tokens each) — representing what the model is about to be asked.
2. Run Qwen2.5-0.5B-Instruct, truncated to the first layers, over a sliding window of 8,192 tokens.
3. Take the attention from the query positions to the message positions at layers 6 and 9 and aggregate
   by max-mean across heads and layers into a per-token importance score.
4. Split the message into natural units (lines or sentences), score each unit, keep HEAD 256 + TAIL 512
   tokens plus the highest-scoring units up to `KEEP`. A BM25 refill pass, gated on shape and relevance,
   restores anchor blocks that scored low but are lexically essential.
5. **Freeze the pruned text under `sha256(message)`.** Later turns that resend the same message get the
   identical pruned text, so the prefix cache still hits.

Step 5 is what makes the technique viable in an agentic setting at all, and it is our main departure from
the paper: a token-selection scheme that is not deterministic per message destroys the prefix cache and
loses more than it gains. We also implement it as a standalone proxy in front of an unmodified engine, so
the engine needs no patch and the scorer can be swapped or disabled independently.

From the same base configuration it is worth **+23.32 ERS points**, three times the combined **+7.32** of
all our scheduler and offload work, because the mechanisms differ in kind: CPU KV offload *adds capacity*
(143 GiB of host memory, paid for in PCIe bandwidth) while pruning *reduces demand*, and therefore
improves prefill, the per-step KV read and the queue at once. In the run committed under
`airace/results/repo-run/`, clients sent a mean of 111,766 tokens per request while the engine prefilled
22,296,271 tokens over 529 requests, i.e. about 42,100 each: a 62 % cut in what the GPU has to touch.
The two are additive (7.32 + 23.32 = 30.64 predicted, 32.15 measured), so we ship both.

Most importantly, it is what makes speculative decoding profitable:

| configuration | ERS delta vs no speculative decoding |
|---|---:|
| DFlash2 alone | −8.39 |
| DFlash2 + our infrastructure work | −1.07 (a tie, within noise) |
| DFlash2 + speculative prefill | **+14.93** |
| DFlash2 + speculative prefill + infrastructure | **+23.76** |

### Choosing KEEP, and why GPQA cannot see it

Pruning deletes text, so it has to be gated on quality — and choosing the gate was itself a finding.

**GPQA-Diamond is structurally unable to measure this technique.** We tokenized all 198 prompts that
`lm_eval` actually sends: minimum 60, p50 201, p90 363, maximum 2,763 tokens. Only 2 of 198 exceed the
HEAD+TAIL floor of 768 tokens and none reaches the 4,096-token threshold at which the proxy activates. A
GPQA score can neither confirm nor deny pruning damage. We verified this on the live proxy as well: at the
shipped configuration all three probe prompts are retained at 100 %.

So we evaluate on **RULER** at 32k and 128k (retrieval, multi-hop, QA and aggregation at controlled
lengths, inside the regime where the algorithm operates) plus an internal probe closer to the real
workload: 41 questions generated from the AST of 14 real Python source files (24k–170k characters),
delivered as a tool result in a multi-turn conversation, targeting functions in the middle 15–85 % of the
file — the region the proxy prunes. Ground truth comes from the AST, so scoring is automatic. Because the
proxy freezes its cut per message, the second and third questions read the version pruned for the first,
which reproduces the real failure mode of a later turn asking about material an earlier turn discarded.

| KEEP | ERS | RULER 32k | RULER 128k | internal QA t=0 | internal QA t=1 (×5) |
|---:|---:|---:|---:|---:|---:|
| 1.0 (no pruning) | – | 92.3 | 89.7 | 97.6 % | 97.1 % ± 2.0 |
| 0.5 | 0.8103 | 82.4 | 71.2 | 90.2 % | 82.9 % ± 4.9 |
| 0.3 | 0.8404 | 81.1 | 72.3 | 73.2 % | 66.8 % ± 2.8 |
| **0.2 (shipped)** | **0.8545** | 71.0 | 67.0 | 70.7 % | 72.7 % ± 3.2 |
| 0.15 | 0.8614 | 68.0 | 64.1 | 70.7 % | 62.9 % ± 7.6 |

Each step is worth roughly +0.014 ERS and costs several points of long-context accuracy. We chose 0.20 as
the knee: below it the ERS gain flattens (0.15 adds only +0.007) while the quality variance explodes
(standard deviation 3.2 → 7.6). This is a deliberate, quantified trade-off; ERS cannot see it, so without
this table the choice would have been invisible.

The failure structure is informative. The first question in each conversation — the one whose intent the
scorer can see while pruning — is answered correctly 91–94 % of the time even at KEEP 0.2–0.3. The loss
concentrates in the second and third turns, which ask about material discarded for the first question. The
most fragile category is counting function parameters. Encouragingly the model does not hallucinate: it
answers "I do not see the string literal … in the provided file content", i.e. it knows the content is
missing.

We also swept an adaptive KEEP (by attention mass rather than a fixed fraction). At an equal token budget
it gained 4–5 RULER points but did not move ERS, so it added a lossy mechanism for no scored benefit and
was dropped.

---

## Approximate Speculative Decoding

With speculative decoding profitable, the next lever is the acceptance rate.

### The cautionary tale: relaxed-threshold acceptance

The stack previously accepted any draft token with `p_target(x) >= 0.12`, regardless of the rejection rule
and with no bound on how often. It looked free: GPQA measured 0.707–0.712, unchanged.

That measurement was an artifact. `lm_eval` defaults to temperature 0, and the **greedy branch** of the
rejection kernel (`argmax == draft`) never executes the relaxed line at all. Re-measured under the
sampling configuration the workload actually uses — temperature 1.0, top_p 0.95, top_k 20, i.e. the
model's own `generation_config.json`, which is what aiperf and the organizer trigger — it gives
**0.5909 / 0.5960** against **0.7121 / 0.6768** for exact acceptance. The mechanism is visible in the
output: with relaxed acceptance 57–58 of 198 answers never finish reasoning within 32k tokens, versus
30–32 for exact. The technique was removed.

**A quality gate that does not exercise the code path it gates is worse than no gate.**

### The rule we ship

[ASD](https://arxiv.org/abs/2608.03447) accepts a bounded amount of divergence under an explicit budget.
At a mismatched position `i` it computes a regret `r_i = z_i(y*) - z_i(x_i)` (target logit of the argmax
minus that of the drafted token) and accepts the exception when `r_i / q_i <= g`, where `q_i = K - i + 1`
is the number of drafts remaining, subject to at most `M` exceptions per block and a per-request ledger
`s + C <= B` bounding the total regret spent over the whole request. `B = 0` recovers the exact rule.

**Our adaptation to the sampling branch.** The paper defines ASD for a greedy verifier. We keep the
original rule `p(x) > u·q(x)` intact and an exact accept costs no budget; only when the original rule
*rejects* do we consider an exception, computing `r_i = log p(y*) - log p(x)` on the **processed** logits —
after the request's temperature, top-k and top-p — so that any token outside the sampling support has
`r = +inf` and can never be accepted. The ledger lives in a float32 GPU tensor indexed by request-state
slot, accumulates across steps, and is reset in `Sampler.add_request` so a reused slot cannot inherit
another request's budget.

Verification without model weights (`airace/tools/asd_test.py`): at `B = 0` the kernel is **bitwise
identical** to the stock one in both the sampling and greedy branches (V = 20,000 and 248,320); at `B > 0`
it matches a NumPy reference (reproducing the same `u` via `tl_rand32`) on accepted length, prefix tokens,
ledger value and exception count with zero error.

| configuration | ERS | acceptance | tokens/step | GPQA t=1 (mean of runs) |
|---|---:|---:|---:|---:|
| exact (B = 0) | 0.9022 | 24.8 % | 2.73 | 0.694 |
| ASD (8, 0.25, 2) | 0.9194 | 34.8 % | 3.43 | 0.710 |
| **ASD (16, 0.25, 2) — shipped** | **0.9206** | **37.8 %** | **3.64** | 0.697 |
| ASD (8, 0.5, 2) | 0.9183 | 35.0 % | 3.45 | 0.667 — rejected |
| relaxed tau = 0.12 | 0.9224 | 33.6 % | 3.35 | 0.591 / 0.596 — rejected |

(ERS on the round-2 simulate scale at concurrency 11, for comparability across these runs.)

ASD gains +0.018 ERS entirely through s_tpot (0.9011 → 0.9343) with TTFT unchanged. Acceptance rises
*uniformly across draft positions* — 78/71/62/76/78/78/82 versus 71/64/43/65/69/73/76 exact — because a
token after an accepted exception is still scored by the target on the prefix containing it, so no extra
forward pass is needed. Relaxed acceptance, by contrast, concentrates its gain at position 0. We measured
12,321 exceptions over 421,295 drafts at an average cost of 0.157 nat, with 5,250 blocked by the budget,
confirming that `B` genuinely binds on long requests rather than being decorative. We kept `g = 0.25` as in
the paper after `g = 0.5` showed no ERS gain (a wider gate merely converts cheap exceptions into expensive
ones) and a GPQA drop.

---

## The n-gram draft overlay

Trace analysis exposed a specific weakness. Because the benchmark sets `ignore_eos = true`, requests that
finish early are forced to keep generating and fall into a chat-template loop: **53 % of all decode steps**
are in this post-EOS region, where DFlash2 achieves only 2.73 tokens per step versus 4.44 on real text.
Furthermore 84.7 % of mismatches concentrate on 20 token pairs, and the single pair `</think>` →
`<|im_start|>` accounts for 49.7 %. The drafter is simply out of phase with the chat template — and
repeated text is exactly what a prompt-lookup predicts almost perfectly.

After `DFlashSpeculator.propose()` returns, a Triton kernel searches for the most recent occurrence of the
last N = 6 tokens within a 4,096-token backward window of that request's own history; if found, the 7
tokens that followed overwrite the DFlash2 draft. If there is no match the draft is kept unchanged.

**The overlay is lossless by construction.** The verification rule is untouched, and for a one-hot draft
the rule `p(x) > u` yields `P(output = x) = p(x)` for any proposal distribution `q`. Changing the source of
the draft therefore cannot change the output distribution — only the hit rate. A wrong n-gram draft is
rejected exactly like a wrong DFlash2 draft, at exactly the same cost. We hook `propose()` rather than the
drafter's forward pass because only the forward is inside a CUDA graph, and because `execute_model` updates
the token history *before* calling `propose`, so the most recent accepted token is already visible.

Effect: acceptance 39.6 % → 56.2 %, tokens per step 3.77 → 4.92, TPOT p99 8.69 → 6.26 ms, ERS 0.9168 →
0.9204 over four samples (sd 0.0006, about 5σ). The match rate is 31.1 % of request-steps and on
overwritten steps acceptance is about 94 %. The per-position acceptance curve flattens from
82/67/75/79/81/83/84 to 87/85/83/84/85/87/90.

Longer drafts (K 7 → 15) were analyzed and rejected: DFlash2 has block size 8 (K > 7 needs a second drafter
pass, +1 ms), the fused GDN path caps at 8 MTP tokens, and verifying 16 tokens per request costs +0.6 ms —
cost approximately equals benefit.
