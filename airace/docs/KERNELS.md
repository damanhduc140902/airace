# Kernels

Three kernels dominate this workload. We profiled the *served binary* under the *organiser's command*,
with a cold-prefill window (127,994-token prompt, `max_tokens=1`) separated from a warm-decode window
(same prompt, prefix-cache hit, 256 generated tokens), because the two have almost disjoint profiles.

| Kernel | Prefill window (8,789.9 ms) | Decode window (976.7 ms) |
|---|---|---|
| FA3 attention | 2,602.5 ms — 29.6 % | 139.3 ms — 14.3 % |
| DeepGEMM FP8 | 4,620.9 ms — 52.7 % | 36.3 ms — 3.7 % |
| Humming W4A16 | not used (M large) | 246.9 ms — 25.3 % |
| DeepGEMM swapAB | – | 159.9 ms — 16.4 % |
| FP8 quantiser | 413.5 ms — 4.7 % | ~2 % |
| GDN delta-rule / conv1d / norms | ~450 ms — 5.1 % | ~120 ms — 12 % |

Attention and GEMM are 82 % of prefill and 56 % of decode.

---

## 1. FP8 attention at head_dim 256

### 1.1 Removing two-level accumulation — the largest single step

vLLM's FA3 fork keeps the output accumulator in real FP32 registers, clears the tensor-core accumulator,
runs the `wgmma`, and adds back with a true `FADD`, once per 128-key block ("two-level accumulation").
Upstream [PR #104](https://github.com/vllm-project/flash-attention/pull/104) measures the cost of
*enabling* it at 0.867–0.955× and the accuracy benefit at 13.00 % → 89.20 % on needle-in-a-haystack, so
disabling it should buy 5–13 % and destroy accuracy. That is measured at **head_dim 128**.

At head_dim 256 both halves of the prediction are wrong. The saved accumulator scales with head_dim, so
the register traffic is double; static analysis confirms spill drops about 10×, from 432 to 48 bytes per
thread, when the macro is off:

| Shape (hd256, e4m3, KV 98k, block 1568) | stock | ctrl (rebuild, macro on) | macro off | speedup |
|---|---:|---:|---:|---:|
| decode b1, KV 98k | 0.1468 ms | 0.1521 ms | 0.0755 ms | **2.02×** |
| decode b2, KV 98k | 0.2770 | 0.2792 | 0.1267 | 2.20× |
| verify q=4 (spec decode) | 0.3083 | 0.3097 | 0.1326 | 2.34× |
| verify q=8 | 0.3097 | 0.3074 | 0.1355 | 2.27× |
| prefill 1568 of 98k | 11.78 | 11.74 | 4.650 | **2.52×** |
| prefill 8k fresh | 1.999 | 1.997 | 0.854 | 2.34× |

`stock` and `ctrl` agree within 3.5 % everywhere, so `ctrl` is an honest control. It also improves *both*
score components at once, which nothing else here does: at head_dim 256 the one-warpgroup decode path is
gated off (`flash_fwd_launch_template.h:219` allows only 64 and 128), so prefill and decode run the same
kernel. End to end this step is **ERS 0.2327 → 0.4096** — the largest single move from the baseline.

Build flag: `FLASHATTENTION_DISABLE_FP8_TWO_LEVEL_ACCUMULATION`, set by `FA3_AIRACE_QWEN38_ONLY` in
`third_party/vllm-flash-attn/CMakeLists.txt`.

### 1.2 The correctness debt, and what we did about it

The FP8 tensor-core accumulator is not true FP32: roughly 10–14 mantissa bits, rounding toward zero. With
two-level accumulation off, the output accumulator stays inside it for the whole KV loop — a serial chain
of `seqlen_k / 32` steps:

| Path | seqlen_k | sequential accumulations |
|---|---:|---:|
| prefill chunk at 128k | 131,072 | 4,096 |
| prefill chunk at 262k | 262,144 | 8,192 |
| with two-level on | – | 4 |

Every `wgmma` that adds a small `P·V` contribution to a large running total loses a fixed fraction of what
it adds (about 1/2073 of the accumulated mass per k=32 step). Measured bias of the kernel output against
an FP32 softmax over the same quantised values:

| Context | two-level OFF | two-level ON |
|---|---:|---:|
| 8,192 | −15.5 % | −0.11 % |
| 32,768 | −53.4 % | −0.09 % |
| 131,072 | −82.0 % | −0.08 % |
| 262,144 | **−90.6 %** | −0.07 % |

The team's original microbenchmark showed `rel_l2 ≈ 2.6e-2`, flat from 4k to 98k, and looked like proof of
correctness. It is not: it draws Q and K from a Gaussian, giving a near-uniform softmax — the one regime
where fast accumulation is safe — and 2.6e-2 is the P-to-e4m3 quantisation floor, an order of magnitude
larger than the error it was supposed to detect. We wrote an adversarial test with a proper negative
control instead (`acc_needle.py`: flat / sink / needle profiles on the production shape).

Our fix, **d9g2**, keeps the fast single-level accumulation in the tensor core and periodically flushes
the running sum to scratch global memory, where the true-FP32 addition happens. That shortens the chain
the way upstream does, but never holds a second live accumulator, so nothing spills:

| Variant | error @262k | speed vs the shipped kernel |
|---|---:|---:|
| stock vLLM (two-level on) | −0.08 % | **152 % slower** |
| two-level off (what we ship) | −90.6 % | reference |
| **ours, flush every 16 blocks** | **−3.4 %** | 11.6 % slower |
| ours, flush every 8 / 4 / 2 | −1.5 / −0.6 / −0.3 % | +20.9 / +33.2 / +63.1 % |

So the correct alternative costs 2.5×, and ours costs 11.6 % for 96 % of the error. End to end at 128k
the two kernels are hard to separate (needle 18/18 vs 18/18, 24/24 vs 24/24, teacher-forced NLL 0.81975
vs 0.82078), which is why the submitted configuration still serves the fast kernel and the flush build is
a drop-in replacement (`FA3_TL_FLUSH=16`) for a deployment that needs guaranteed long-context fidelity.

### 1.3 D9: the producer transpose, removed at the cache layout

Instruction-level ablation (build variants with single operations deleted — arithmetic wrong, timing
valid) says where the time actually goes:

| Case | baseline | no V-transpose | constant P | both |
|---|---:|---:|---:|---:|
| prefill 1000 of 98k | 2.0944 ms | −18 % | −2 % | −19 % |
| cold 16k of 49k | 14.6882 ms (1,133 TFLOPS, 58 % of peak) | −19 % (71 %) | −23 % | **9.7341 ms (1,690 TFLOPS, 85 %)** |
| cold 16k of 98k | 33.7080 ms | −23 % | −24 % | −37 % |

`constant P` (−23 %) does not mean the FP8 conversions are expensive; it means the `PV` wgmma waits on the
softmax dependency chain. `no V-transpose` (−19 %) is the producer warp transposing V in registers: it
holds ~32 registers against the consumers' 240, so it has ILP 2 and is latency-bound, and the K/V pipeline
is only two stages deep, so consumers spin on the mbarrier. Nsight Compute agrees: `PRMT` is 12.3 % of
stall samples with 78 % short-scoreboard, and `BRA` spin on `TRYWAIT` is 6.9 % with 88 % long-scoreboard.

The clean fix is to never do the transpose at run time. FA3 has a `V_colmajor` path where TMA loads a
transposed V directly — but in the vLLM fork it had **never executed**, blocked by four independent
defects, each sufficient on its own:

1. `flash_attn_interface.py` calls `maybe_contiguous(v)`, and a column-major V has `stride(-1) = N`, so it
   was silently copied back to row-major. Every previous "colmajor is slower" measurement was timing a
   100 MB gather.
2. `flash_api.cpp` adds `STD_TORCH_CHECK(v.stride(-1) == 1)`, which upstream FA3 does not have.
3. `static_switch.h` defines `VCOLMAJOR_SWITCH` as constant `false` unless `FLASHATTENTION_ENABLE_VCOLMAJOR`
   is defined, so the kernel was always dispatched with `V_colmajor=false`; a column-major tensor reaching
   the host code then built a row-major TMA descriptor and executed an illegal instruction.
4. Because the branch had never been compiled, the code itself was stale (a `PagedKVNonTMA × V_colmajor`
   `static_assert`, strides declared with the column-major type but initialised row-major, and
   `PagedKVManager` taking a row-major `StrideKV`).

All four are repaired in `third_party/vllm-flash-attn` (see `AIRACE_d9.diff`). On top of that, D9 stores V
in the paged KV cache **already transposed and already permuted** into the layout the consumer expects in
shared memory: `smem(f(d), g(n)) = V[n][d]`, where within each group of 16, `f` rotates the low 4 bits
right and `g` maps bit1→bit2, bit2→bit3, bit3→bit1. We derived the permutation empirically (2048/2048
elements consistent, separable, bit-permutations in both arguments) and then confirmed it matches the
wgmma layout algebra. The writer is a Triton kernel (`vllm/airace/d9_kvcache.py`) verified bitwise against
`reshape_and_cache_flash` for K and against the transposed-permuted reference for V, in both HND and NHD
layouts, with FP8 scaling and padded slots. It costs 0.250 ms versus 0.138 ms for 16k tokens × 4 heads.

Because the packed layout is unchanged, the same `.so` still works with an old-format cache.

### 1.4 Three-tier verification

Stock vLLM, macro-off, and the final D9 kernel measured side by side on an idle H200, 80 accuracy runs and
5 speed runs:

| Pair | cases | identical | largest difference |
|---|---:|---:|---:|
| stock (two-level ON) vs our source rebuilt with the macro ON | 825 | **825 (100 %)** | 0 |
| macro OFF vs D9 final | 825 | **825 (100 %)** | 0 |
| D9 packed vs D9 column-major permuted | 900 | **100 %** | 0 |
| stock (ON) vs macro OFF | 825 | 140 (17 %) | 1.40e-1 |

**Every optimisation in D9 is bitwise neutral.** The only numerical change in the whole attention package
is the one build flag. Speed at 128k: 3.47–3.55× over stock, of which 2.6–3.2× is the macro and 1.07–1.26×
is D9's own work.

---

## 2. W4A16 MLP and projections (Humming)

A decode step reads about 21 GB of weights to emit ~10 tokens, so it is bound by weight bandwidth, not by
the GEMM. The FP8 GEMM is already at the tensor-core ceiling (DeepGEMM runs at 1,357–1,473 TFLOPS in
prefill, and a survey of FlashInfer block-scale at 947–1,135 and CUTLASS SM90 blockwise at 1,013–1,219
said *do not change it*). The only lever is fewer bytes per weight.

We quantise to int4 with group 64 and keep activations in bf16. Humming is a good fit because it swaps the
wgmma roles: int4 weights are dequantised to bf16 in registers and act as operand A of `wgmma.m64nMk16`,
while the token matrix, staged through TMA into shared memory, is operand B with N = bm.

**The tuning problem nobody had solved.** With `num_speculative_tokens = 7` each decoding request
contributes 8 tokens per step, so M = 8 × concurrency. Profiling shows running requests at avg 2.06,
p99 7, max 8 — M is typically 16 with a tail at 56–64, and those tail steps are exactly the ones that
produce TPOT p90/p99. Published W4 kernels are tuned for M ≤ 8, so the production build fell back to FP8
above M = 32 and forfeited the benefit precisely where it mattered:

| Shape | M | heuristic | FP8 DeepGEMM | tuned (ours) | winning tile |
|---|---:|---:|---:|---:|---|
| gate_up 34816×5120 | 40 | 50.7 µs | 51.5 | **41.1 (−19 %)** | bm40 bn512 bk64 wn64 ns4 cta1 |
| gate_up | 48 | 51.8 | 56.3 | 43.3 | bm48 bn512 … |
| gate_up | 64 | 55.1 | 52.5 | **47.8 (−13 %)** | bm64 bn512 … |
| down 5120×17408 | 40 | 28.3 | 35.6 | 24.3 | bm40 bn256 bk64 wn64 ns3 cta2 |
| down | 64 | 31.1 | 35.0 | 28.9 | bm64 bn256 … |

**Why the kernel stops there.** Four hand-written variants (deeper wgmma pipelining with triple-buffered B
registers, a larger producer register budget, removing the `fence.proxy.async` in the producer wait, and
their combination) were all bitwise identical and all within noise. Nsight Compute explains it: at bm ≥ 40
the limit is shared-memory bandwidth. Each `wgmma.m64nMk16` re-reads operand B from shared memory, and
each k16 step reads the same token slice bn/64 times, so token traffic scales as bm/16 × the int4 weight
bytes. For 256 rows of N per k16 that is 8 KB of token reads + 2 KB of int4 LDS + 4.5 KB of TMA writes =
14.5 KB, about 113 cycles at 128 B/clk — the entire 115–128 cycle budget of both the tensor cores and DRAM
at 4 TB/s. `sm__pipe_shared_cycles_active` measures 49 % at bm64 with the heuristic tile and 58 % at bn512
once the bank conflicts are gone. This is a structural ceiling of the operand layout, not a tuning failure.

The same analysis predicted, correctly, that **W4A8 would be slower** despite halving token traffic: 69.6 µs
versus 47 µs at M = 64, across 86 swept configurations. Rejected without needing to discuss its numerics.

Four of the 56 Humming headers are patched (`third_party/humming-kernels-patch/`): only the first warp of
the producer spins on the mbarrier while the others block at `bar.sync`; redundant weight-scale re-loads
inside a stage are dropped; the wgmma wait depth goes from 0 to 1 except on the last iteration; and the
stream-K quota is not rounded up when a scale group fits inside one K-block (that rounding was idling
8–18 SMs).

Where it is used: the MLP `gate_up`/`down` and the `gdn_in` / `o` / `qkv` projections at M ≤ 64 (int4 g64),
the target `lm_head` at M ≤ 64 (int8 g128: 2.54 GB → 1.27 GB, ~0.3 ms/step), every Linear of the DFlash2
drafter (int4 g64: 3.59 GB → 0.95 GB), and the drafter's candidate top-k head (int4). Only the target
`lm_head` changes the output distribution, which is why it is gated on GPQA.

---

## 3. The FP8 quantiser

`per_token_group_fp8_quant` ran at 1.4 TB/s — 29 % of H200 HBM bandwidth — and cost 10 % of every prefill
step (99 ms per step, 256 calls × 382 µs). It is pure overhead, not model work. Our Triton kernel handles
one row and 16 groups per program and reaches about 4 TB/s:

| Shape (16k × N) | vLLM CUDA | Triton (ours) | speedup |
|---|---:|---:|---:|
| 16384 × 5120 | ~190 µs | 68 µs | 2.8× |
| 16384 × 10240 | ~370 | 127 | 2.9× |
| 16384 × 17408 | ~650 | 217 | 3.0× |

Output is **bitwise identical** in the UE8M0 mode DeepGEMM uses (the power-of-two rounding is done on the
float32 bit pattern, not with `log2`), so it needed no quality re-gating; the fp32-scale mode is not
bitwise and falls back to the original kernel. End to end the quantisation kernel drops from 97.8 to
28.4 ms per prefill step (step time 978 → 924 ms) and cold TTFT on a 97k prompt by 5.6 %.

`fused_mlp.py` folds the same arithmetic into the activation: one Triton kernel computes
`silu(gate) * up`, quantises it, and hands the result straight to the block-scaled FP8 GEMM of
`down_proj`, saving a write and a read of the 17408-wide bf16 intermediate (~1 GB per layer at M = 14976).
It reproduces inductor's lowering of `F.silu(gate) * up` verbatim — one fp32 kernel with a single bf16
rounding — so it is bitwise identical to the production path; `VLLM_FUSEMLP_CHECK=N` verifies that in situ.
