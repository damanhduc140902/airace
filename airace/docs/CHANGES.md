# What we changed in vLLM v0.28.0

Our code lives in **`vllm/airace/`** (new package), **`airace/`** (proxy, scripts, tools, docs) and
**`third_party/vllm-flash-attn/`** (the attention kernel). The engine itself is upstream v0.28.0 with small
call sites in 22 files under `vllm/`, plus three build files (`setup.py`, `docker/Dockerfile` and
`cmake/external_projects/vllm_flash_attn.cmake`). All 25 are marked, and the two commands agree:

```bash
git diff v0.28.0 --name-only -- vllm/ setup.py docker/Dockerfile cmake/   # what we touched
grep -rln "\[airace\]" vllm setup.py docker cmake      --exclude-dir=airace --exclude-dir=__pycache__                        # every call site
```

Each feature has an environment switch (listed at the top of `vllm/airace/__init__.py`), so an ablation
never needs a rebuild: with all of them off the engine behaves exactly like stock v0.28.0.

---

## New files

| File | Lines | What it is |
|---|---:|---|
| `vllm/airace/__init__.py` | 80 | the switches, read once at import |
| `vllm/airace/d9_kvcache.py` | 145 | Triton writer + views for the pre-permuted column-major V cache |
| `vllm/airace/humming.py` | 420 | W4A16/W8A16 conversion and dispatch (MLP, projections, lm_head, drafter) |
| `vllm/airace/fastquant.py` | 95 | Triton per-token-group FP8 quantiser |
| `vllm/airace/fused_mlp.py` | 190 | fused SiLU·up + FP8 quantiser for `down_proj` |
| `vllm/airace/deepgemm_k2.py` | 60 | optional: pair the K-block scales for the K2 DeepGEMM build |
| `vllm/airace/asd.py` | 180 | Approximate Speculative Decoding: budget, ledger, counters |
| `vllm/airace/ngram.py` | 210 | n-gram draft overlay (Triton) and the post-EOS flag |
| `vllm/airace/gdn_cudagraph.py` | 440 | CUDA graphs for the GDN core operator on prefill/mixed steps |
| `vllm/airace/gdn_strided.py` | 185 | stride-aware GDN recurrent kernel (no `cat`/`contiguous` copies) |
| `vllm/airace/ptail.py` | 390 | prefix-cache checkpoint at the end of the prompt (scheduler side) |
| `vllm/airace/ptail_rt.py` | 95 | state shared between scheduler, runner and GDN core |
| `airace/proxy/spec_prefill_proxy.py` | 1,113 | the speculative-prefill proxy (OpenAI-compatible front end) |
| `airace/proxy/dashboard.py` | 330 | the serving console at `GET /`, read-only and off the request path |

---

## Modified files

### Kernels and quantization

| File | Change |
|---|---|
| `model_executor/layers/quantization/utils/fp8_utils.py` | `per_token_group_quant_fp8` tries the Triton kernel first (bitwise identical in UE8M0 mode, 2.8–3.0×), falls back otherwise |
| `model_executor/layers/quantization/fp8.py` | `Fp8LinearMethod`: build a Humming W4A16 copy of the weight at load time for the listed shapes (the FP8 weight stays for prefill); `apply` dispatches to it at M ≤ 64. The original body became `_process_weights_after_loading_impl` / `apply_fp8`, so an ablation is one env var |
| `model_executor/models/qwen2_moe.py` | `Qwen2MoeMLP.forward` calls the fused SiLU·up + quantiser + DeepGEMM path for prefill-sized batches |
| `model_executor/layers/logits_processor.py` | `_apply_head` uses the int8 Humming lm_head when the batch is small |
| `v1/attention/backends/flash_attn.py` | the head_dim-256 fp8 layers read and write the D9 cache layout; also installs the `maybe_contiguous` guard that lets a column-major V reach the kernel |
| `model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py` | replaced by our version: strided recurrent kernel, ptail checkpointing, and `_forward_core` routed through the CUDA-graph path |
| `v1/attention/backends/gdn_attn.py` | replaced by our version: the GDN metadata builder memoises across the ~10 KV groups of a step and shares its buffers |

### Speculative decoding

| File | Change |
|---|---|
| `v1/worker/gpu/spec_decode/rejection_sampler_utils.py` | `_rejection_kernel` extended with the ASD rule (sampling branch only; greedy and block verification are untouched). `VLLM_ASD_B=0` is bitwise the stock kernel |
| `v1/worker/gpu/sample/sampler.py` | `add_request` resets the regret ledger of the slot |
| `v1/worker/gpu/spec_decode/dflash/speculator.py` | quantize the drafter and its candidate head at load time; run the n-gram overlay after `propose` |

### Scheduling and memory

| File | Change |
|---|---|
| `v1/core/sched/scheduler.py` | `use_eagle=False` for the KV cache manager (keep the last prefix block); reserve the GDN scratch block; mark the step in which a prompt finishes; hand the step to ptail |
| `v1/core/sched/output.py` | three fields: `airace_emit_first`, `ptail_step`, `ptail_tails` |
| `v1/engine/core.py` | emit-first: when the queued step finished a prompt, wait for it and release the token before scheduling the next step |
| `v1/core/kv_cache_manager.py` | ptail producer (`allocate_slots`) and consumer (`get_computed_blocks`) |
| `v1/core/block_pool.py` | keep the ptail hash when a block fills; clear the index on a prefix-cache reset |
| `v1/worker/utils.py` | block-copy helper tolerates the scratch slot that lives outside the scheduler's pool |
| `distributed/.../offloading/scheduler.py` | do not treat every KV group as an eagle group (that was costing every CPU offload hit) |

### Worker

| File | Change |
|---|---|
| `v1/worker/gpu/model_runner.py` | ptail hooks around `execute_model`; give the speculator the token history for the n-gram overlay |
| `v1/worker/gpu/model_states/mamba_hybrid.py` | map this step's checkpoint offsets onto batch rows before the forward |
| `v1/worker/gpu/warmup.py` | warm up real prefill lengths and the top-k/top-p kernel, and capture the GDN graphs |
| `v1/worker/gpu/mm/rope.py` | text-only prompts write their M-RoPE positions straight to the GPU |
| `utils/torch_utils.py` | `async_tensor_h2d`: numpy for long lists, no pinned staging for short ones |

### Build

| File | Change |
|---|---|
| `cmake/external_projects/vllm_flash_attn.cmake` | build vllm-flash-attn from `third_party/vllm-flash-attn` when it is present |
| `third_party/vllm-flash-attn/CMakeLists.txt` | `FA3_AIRACE_QWEN38_ONLY`: head_dim 256 only, FP8 two-level accumulation off, fp16 off |
| `setup.py` | ship `vllm/airace/configs/*.json` |
| `docker/Dockerfile` | copy `third_party/` into the compile stage, so a source build uses our vendored FA3 fork instead of fetching upstream |

---

## Reapplying the edits

`airace/tools/apply_edits.py` contains every edit as an exact-anchor replacement. It is how this fork was
produced and how it is rebased onto a new vLLM tag:

```bash
git checkout -b airace/v0.29 v0.29.0
python3 airace/tools/apply_edits.py .     # aborts loudly on the first anchor that moved
```

Anchors that no longer match have to be re-read against the new upstream code, which is the point: a
silent monkey-patch would have failed at run time instead.
