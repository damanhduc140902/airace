#!/usr/bin/env python3
"""Apply the AI Race in-tree edits to a vLLM v0.28.0 checkout (run from the repo root).

Every edit is an exact-anchor replacement that must match exactly once; a failed anchor aborts
with context so nothing is half-applied. Idempotent: a second run detects the marker and skips.
"""
import os
import re
import shutil
import sys

ROOT = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else ".")
B119 = "/mnt/myvolumea/duc-best-11-9"
MARK = "[airace]"


def rd(p):
    return open(os.path.join(ROOT, p), encoding="utf-8").read()


def wr(p, s):
    open(os.path.join(ROOT, p), "w", encoding="utf-8").write(s)


def sub(src, old, new, path, what, count=1):
    n = src.count(old)
    if n != count:
        i = src.find(old[:40])
        ctx = src[max(0, i - 200): i + 400] if i >= 0 else "(prefix not found)"
        raise SystemExit("ANCHOR FAIL %s [%s]: found %d (want %d)\n--- old ---\n%s\n--- ctx ---\n%s" % (path, what, n, count, old, ctx))
    return src.replace(old, new)


def edit(path, pairs, header=None):
    s = rd(path)
    if MARK in s:
        print("skip (already applied):", path)
        return
    for old, new, what in pairs:
        s = sub(s, old, new, path, what)
    if header:
        s = sub(s, header[0], header[1], path, "header import")
    wr(path, s)
    print("edited:", path)


# ============================================================================ 1. fp8_utils (fastquant)
P = "vllm/model_executor/layers/quantization/utils/fp8_utils.py"
edit(P, [
    ("    if use_ue8m0 is None:\n        use_ue8m0 = is_deep_gemm_e8m0_used()\n"
     "    dtype = current_platform.fp8_dtype() if dtype is None else dtype\n",
     "    if use_ue8m0 is None:\n        use_ue8m0 = is_deep_gemm_e8m0_used()\n"
     "    if _AIRACE_FASTQUANT:  # [airace] Triton quantiser, bitwise identical in the UE8M0 mode\n"
     "        _fast = per_token_group_quant_fp8_fast(x, group_size, eps, dtype, column_major_scales,\n"
     "                                               tma_aligned_scales, out_q, use_ue8m0)\n"
     "        if _fast is not None:\n"
     "            return _fast\n"
     "    dtype = current_platform.fp8_dtype() if dtype is None else dtype\n", "fastquant dispatch"),
], header=("from vllm.triton_utils import tl, triton\n",
           "from vllm.triton_utils import tl, triton\n"
           "from vllm.airace import FASTQUANT as _AIRACE_FASTQUANT\n"
           "from vllm.airace.fastquant import per_token_group_quant_fp8_fast\n"))

# ============================================================================ 2. qwen2_moe (fused MLP)
P = "vllm/model_executor/models/qwen2_moe.py"
edit(P, [
    ("        self.act_fn = SiluAndMul()\n        self.expert_gate = expert_gate\n",
     "        self.act_fn = SiluAndMul()\n        self.expert_gate = expert_gate\n"
     "        if _AIRACE_FUSEMLP:  # [airace] fused silu*up + fp8 quant -> DeepGEMM for the down_proj\n"
     "            fused_mlp.register(self)\n", "mlp init"),
    ("    def forward(self, x):\n        gate_up, _ = self.gate_up_proj(x)\n        out = self.act_fn(gate_up)\n        out, _ = self.down_proj(out)\n",
     "    def forward(self, x):\n        gate_up, _ = self.gate_up_proj(x)\n"
     "        if _AIRACE_FUSEMLP and self.expert_gate is None:\n"
     "            out = fused_mlp.down(gate_up, self)\n"
     "        else:\n"
     "            out = self.act_fn(gate_up)\n"
     "            out, _ = self.down_proj(out)\n", "mlp forward"),
], header=("from vllm.model_executor.layers.activation import SiluAndMul\n",
           "from vllm.airace import FUSEMLP as _AIRACE_FUSEMLP\n"
           "from vllm.airace import fused_mlp\n"
           "from vllm.model_executor.layers.activation import SiluAndMul\n"))

# ============================================================================ 3. fp8.py (Humming for FP8 linears)
P = "vllm/model_executor/layers/quantization/fp8.py"
edit(P, [
    ("        self.use_marlin = isinstance(self.fp8_linear, MarlinFP8ScaledMMLinearKernel)\n\n"
     "    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:\n        if self.use_marlin:\n",
     "        self.use_marlin = isinstance(self.fp8_linear, MarlinFP8ScaledMMLinearKernel)\n\n"
     "    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:\n"
     "        # [airace] W4A16 Humming copy for small-M decode (the FP8 weight is kept for prefill), then the\n"
     "        # optional K2 scale pairing (DeepGEMM promotion every 2 K-blocks).\n"
     "        if not (_AIRACE_HUMMING and humming.wants_layer(self, layer) and humming.convert_fp8_linear(self, layer)):\n"
     "            self._process_weights_after_loading_impl(layer)\n"
     "        if _AIRACE_K2:\n"
     "            deepgemm_k2.pair_layer(layer)\n\n"
     "    def _process_weights_after_loading_impl(self, layer: torch.nn.Module) -> None:\n"
     "        if self.use_marlin:\n", "pwal"),
    ("        bias: torch.Tensor | None = None,\n    ) -> torch.Tensor:\n        # if batch invariant mode is enabled, prefer direct FP8 path\n",
     "        bias: torch.Tensor | None = None,\n    ) -> torch.Tensor:\n"
     "        if getattr(layer, \"_hum_id\", None) is not None:  # [airace] converted layer -> Humming at M <= max_tokens\n"
     "            return humming.apply_fp8_linear(layer, x, bias)\n"
     "        return self.apply_fp8(layer, x, bias)\n\n"
     "    def apply_fp8(\n        self,\n        layer: torch.nn.Module,\n        x: torch.Tensor,\n        bias: torch.Tensor | None = None,\n    ) -> torch.Tensor:\n"
     "        # if batch invariant mode is enabled, prefer direct FP8 path\n", "apply"),
], header=("from vllm.logger import init_logger\n",
           "from vllm.airace import HUMMING as _AIRACE_HUMMING\n"
           "from vllm.airace import K2 as _AIRACE_K2\n"
           "from vllm.airace import deepgemm_k2, humming\n"
           "from vllm.logger import init_logger\n"))

# ============================================================================ 4. logits_processor (target lm_head int8)
P = "vllm/model_executor/layers/logits_processor.py"
edit(P, [
    ('        """Project hidden states through the lm_head, honoring head_dtype."""\n        if self.head_dtype is None or self.head_dtype == hidden_states.dtype:\n',
     '        """Project hidden states through the lm_head, honoring head_dtype."""\n'
     "        if _AIRACE_LMH_TARGET:  # [airace] int8 Humming lm_head at small M (decode)\n"
     "            _out = humming.apply_target_head(self, lm_head, hidden_states, embedding_bias)\n"
     "            if _out is not None:\n"
     "                return _out\n"
     "        if self.head_dtype is None or self.head_dtype == hidden_states.dtype:\n", "apply_head"),
], header=("from vllm.logger import init_logger\n",
           "from vllm.airace import LMH_TARGET as _AIRACE_LMH_TARGET\n"
           "from vllm.airace import humming\n"
           "from vllm.logger import init_logger\n"))

# ============================================================================ 5. dflash speculator (drafter W4, candidate head, n-gram)
P = "vllm/v1/worker/gpu/spec_decode/dflash/speculator.py"
s = rd(P)
if MARK not in s:
    s = sub(s, "        return load_dflash_model(target_model, self.vllm_config)\n",
            "        model = load_dflash_model(target_model, self.vllm_config)\n"
            "        if _AIRACE_LMHEAD_W4:  # [airace] int4 lm_head copy for the drafter's candidate top-k\n"
            "            humming.wrap_drafter_candidate_head(model)\n"
            "        if _AIRACE_DRAFT_W4:  # [airace] int4 linears inside the drafter (draft only; verifier unchanged)\n"
            "            humming.convert_drafter(model)\n"
            "        return model\n", P, "load_draft_model")
    anchor = "        return self.draft_tokens[:num_reqs]\n"
    i = s.rfind(anchor)
    assert i > 0, "propose return not found"
    s = s[:i] + ("        if _AIRACE_NGRAM and not dummy_run:  # [airace] n-gram draft overlay (lossless)\n"
                 "            ngram.override(self, input_batch, getattr(self, \"req_states\", None))\n") + s[i:]
    s = sub(s, "from vllm.v1.worker.gpu.spec_decode.dflash.utils import load_dflash_model\n",
            "from vllm.airace import DRAFT_W4 as _AIRACE_DRAFT_W4\n"
            "from vllm.airace import LMHEAD_W4 as _AIRACE_LMHEAD_W4\n"
            "from vllm.airace import humming, ngram\n"
            "from vllm.v1.worker.gpu.spec_decode.dflash.utils import load_dflash_model\n"
            "\n_AIRACE_NGRAM = ngram.enabled()\n", P, "imports")
    wr(P, s)
    print("edited:", P)

# ============================================================================ 6. rejection sampler (ASD kernel)
P = "vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py"
s = rd(P)
if MARK not in s:
    asd_src = open(os.path.join(B119, "patch/dflashfix_d9_asd2_dec/_asd2_accept.py"), encoding="utf-8").read()
    k0 = asd_src.index("_KERNEL_SRC = r'''") + len("_KERNEL_SRC = r'''")
    k1 = asd_src.index("'''", k0)
    kernel = asd_src[k0:k1].strip("\n") + "\n"
    kernel = kernel.replace("    # ---------------- asd2 ----------------\n", "    # ---------------- [airace] ASD (vllm/airace/asd.py) ----------------\n")
    a = s.index("@triton.jit\ndef _rejection_kernel(")
    b = s.index("@triton.jit\ndef _resample_kernel(")
    s = s[:a] + kernel + "\n\n" + s[b:]
    s = sub(s, "    BLOCK_SIZE: tl.constexpr,\n    HAS_DRAFT_LOGITS: tl.constexpr,\n):\n    logit_idx = tl.program_id(0).to(tl.int64)\n    draft_step_idx = tl.load(expanded_local_pos_ptr + logit_idx)\n",
            "    BLOCK_SIZE: tl.constexpr,\n    HAS_DRAFT_LOGITS: tl.constexpr,\n    TRACE_ARGMAX: tl.constexpr,\n):\n    logit_idx = tl.program_id(0).to(tl.int64)\n    draft_step_idx = tl.load(expanded_local_pos_ptr + logit_idx)\n", P, "stats sig")
    s = sub(s, "        target_max, target_sumexp = _compute_max_and_sumexp(target_logits)\n",
            "        target_max, target_sumexp = _compute_max_and_sumexp(target_logits)\n"
            "        if TRACE_ARGMAX:  # [airace] real argmax for the trace (stock only stores it for greedy requests)\n"
            "            _amv, _ami = tl.max(target_logits, axis=0, return_indices=True)\n"
            "            tl.store(\n"
            "                target_local_argmax_ptr\n"
            "                + logit_idx * target_local_argmax_stride\n"
            "                + block_idx,\n"
            "                block_idx * BLOCK_SIZE + _ami,\n"
            "            )\n", P, "stats argmax")
    s = sub(s, "        BLOCK_SIZE=VOCAB_BLOCK_SIZE,\n        HAS_DRAFT_LOGITS=has_draft_logits,\n    )\n",
            "        BLOCK_SIZE=VOCAB_BLOCK_SIZE,\n        HAS_DRAFT_LOGITS=has_draft_logits,\n        TRACE_ARGMAX=ASD.trace_on,\n    )\n", P, "stats launch")
    s = sub(s, "    assert target_logits.ndim == 2 and target_logits.stride(-1) == 1\n",
            "    ASD.prepare(temperature, num_speculative_steps)  # [airace] ledger / counters for the ASD rule\n"
            "    assert target_logits.ndim == 2 and target_logits.stride(-1) == 1\n", P, "prologue")
    s = sub(s,
            "        vocab_num_blocks,\n        PADDED_VOCAB_NUM_BLOCKS=padded_vocab_num_blocks,\n        HAS_DRAFT_LOGITS=has_draft_logits,\n"
            "        SYNTHETIC_MODE=synthetic_conditional_rates is not None,\n        USE_BLOCK_VERIFICATION=use_block_verification,\n        num_warps=1,\n    )\n",
            "        vocab_num_blocks,\n"
            "        # [airace] ASD ledger / knobs (constexpr flags below turn the extra code off when unused)\n"
            "        ASD.state,\n        ASD.stat,\n        ASD.fstat,\n        ASD.posteos,\n        ASD.pe_b,\n        ASD.pe_g,\n        ASD.pe_m,\n"
            "        ASD.trace,\n        ASD.trace_cnt,\n        ASD.trace_max,\n        ASD.trace_rec,\n        float(ASD.calls),\n        ASD.refill,\n        ASD.free_eps,\n"
            "        ASD.B,\n        ASD.G,\n        ASD.RMAX,\n        ASD.M,\n        ASD.fly_w1,\n        ASD.fly_logptop,\n        ASD.fly_rmax,\n        ASD.fly_charge,\n"
            "        ASD.mars_lo,\n        ASD.mars_hi,\n        ASD.mars_glo,\n        ASD.mars_ghi,\n"
            "        PADDED_VOCAB_NUM_BLOCKS=padded_vocab_num_blocks,\n        HAS_DRAFT_LOGITS=has_draft_logits,\n"
            "        SYNTHETIC_MODE=synthetic_conditional_rates is not None,\n        USE_BLOCK_VERIFICATION=use_block_verification,\n"
            "        ASD_ON=ASD.on,\n        ASD_GREEDY=ASD.greedy,\n        ASD_NLL=ASD.nll,\n        FLY_ON=ASD.fly,\n        FLY_TAIL=ASD.fly_tail,\n"
            "        MARS_ON=ASD.mars,\n        POSTEOS_ON=ASD.posteos_on,\n        FREE_ON=ASD.free_on,\n        REFILL_ON=ASD.refill_on,\n        TRACE_ON=ASD.trace_on,\n"
            "        num_warps=1,\n    )\n", P, "kernel launch")
    s = sub(s, "from vllm.v1.worker.gpu.sample.gumbel import gumbel_block_argmax, tl_rand32\n",
            "from vllm.airace.asd import ASD  # [airace]\n"
            "from vllm.v1.worker.gpu.sample.gumbel import gumbel_block_argmax, tl_rand32\n", P, "import")
    wr(P, s)
    print("edited:", P)

# ============================================================================ 7. sampler add_request (ASD ledger reset)
P = "vllm/v1/worker/gpu/sample/sampler.py"
edit(P, [
    ("        self.thinking_budget_state.add_request(req_idx, sampling_params)\n\n        states = self.sampling_states\n",
     "        self.thinking_budget_state.add_request(req_idx, sampling_params)\n"
     "        ASD.on_add_request(req_idx)  # [airace] reset the ASD regret ledger of the (re)used slot\n\n"
     "        states = self.sampling_states\n", "add_request"),
], header=("import torch\n", "import torch\n\nfrom vllm.airace.asd import ASD\n"))

# ============================================================================ 8. SchedulerOutput fields
P = "vllm/v1/core/sched/output.py"
edit(P, [
    ("    ec_manager_metadata: EncoderCacheManagerMetadata | None = None\n",
     "    ec_manager_metadata: EncoderCacheManagerMetadata | None = None\n\n"
     "    # [airace] emit-first: a request finished its prompt in this step (Scheduler.schedule)\n"
     "    airace_emit_first: bool = False\n"
     "    # [airace] ptail: checkpoint step id and {req_id: (T, cow block ids)} for this step\n"
     "    ptail_step: int | None = None\n"
     "    ptail_tails: dict | None = None\n", "fields"),
])

# ============================================================================ 9. scheduler.py
P = "vllm/v1/core/sched/scheduler.py"
edit(P, [
    ("        num_gpu_blocks = self.cache_config.num_gpu_blocks\n        assert num_gpu_blocks is not None and num_gpu_blocks > 0\n",
     "        if _AIRACE_GDNCG:  # [airace] withdraw the last KV block as scratch slot for the GDN CUDA graphs\n"
     "            gdn_cudagraph.reserve_scratch_block(vllm_config, kv_cache_config)\n"
     "        num_gpu_blocks = self.cache_config.num_gpu_blocks\n        assert num_gpu_blocks is not None and num_gpu_blocks > 0\n", "scratch"),
    ("        # Create the KV cache manager.\n        if hash_block_size is None:\n",
     "        if _AIRACE_NODROP and self.use_eagle:\n"
     "            # [airace] nodrop: do not drop the last prefix-cache block for the DFlash drafter. The drafter's KV of\n"
     "            # full prompt blocks is stable after prefill, so the block can be reused like any other one.\n"
     "            self.use_eagle = False\n"
     "        self._airace_track: dict[str, list[int]] = {}\n\n"
     "        # Create the KV cache manager.\n        if hash_block_size is None:\n", "nodrop"),
    ("            metrics_collector=self.kv_metrics_collector,\n            watermark=self.scheduler_config.watermark,\n        )\n",
     "            metrics_collector=self.kv_metrics_collector,\n            watermark=self.scheduler_config.watermark,\n        )\n"
     "        if _AIRACE_GDNCG:  # [airace] confirm the scratch block stayed out of the pool\n"
     "            gdn_cudagraph.confirm_scratch(self.kv_cache_manager.block_pool)\n", "confirm scratch"),
    ("    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:\n",
     "    def _airace_prompt_done(self, so: SchedulerOutput) -> bool:\n"
     "        \"\"\"[airace] True when a request completes its prompt in this step (emit-first, see EngineCore).\"\"\"\n"
     "        tr = self._airace_track\n"
     "        flag = False\n"
     "        for nr in so.scheduled_new_reqs or ():\n"
     "            pt = getattr(nr, \"prompt_token_ids\", None)\n"
     "            if pt is None:\n"
     "                continue\n"
     "            tr[nr.req_id] = [len(pt), int(getattr(nr, \"num_computed_tokens\", 0) or 0)]\n"
     "        for rid, k in (so.num_scheduled_tokens or {}).items():\n"
     "            r = tr.get(rid)\n"
     "            if r is None or not k:\n"
     "                continue\n"
     "            r[1] += k\n"
     "            if r[1] >= r[0]:\n"
     "                flag = True\n"
     "                tr.pop(rid, None)\n"
     "        for rid in so.finished_req_ids or ():\n"
     "            tr.pop(rid, None)\n"
     "        return flag\n\n"
     "    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:\n", "prompt_done"),
    ("            ec_manager_metadata=self.encoder_cache_manager.get_manager_metadata(),\n        )\n",
     "            ec_manager_metadata=self.encoder_cache_manager.get_manager_metadata(),\n        )\n"
     "        if _AIRACE_EMIT:\n            scheduler_output.airace_emit_first = self._airace_prompt_done(scheduler_output)\n"
     "        if _AIRACE_PTAIL:\n            ptail.after_schedule(self, scheduler_output)\n", "after schedule"),
], header=("from vllm.logger import init_logger\n",
           "from vllm.airace import EMIT as _AIRACE_EMIT\n"
           "from vllm.airace import GDNCG as _AIRACE_GDNCG\n"
           "from vllm.airace import NODROP as _AIRACE_NODROP\n"
           "from vllm.airace import PTAIL as _AIRACE_PTAIL\n"
           "from vllm.airace import gdn_cudagraph, ptail\n"
           "from vllm.logger import init_logger\n"))

# ============================================================================ 10. engine core (emit-first)
P = "vllm/v1/engine/core.py"
edit(P, [
    ("            self.batch_queue = deque(maxlen=self.batch_queue_size)\n",
     "            self.batch_queue = deque(maxlen=self.batch_queue_size)\n"
     "        self._airace_emit_first = 0  # [airace]\n", "init"),
    ("        model_executed = False\n        deferred_scheduler_output = None\n        if self.scheduler.has_requests():\n",
     "        model_executed = False\n        deferred_scheduler_output = None\n"
     "        # [airace] emit-first: when the oldest queued step completed a request's prompt, wait for it and\n"
     "        # release its first token before scheduling the next step (otherwise the token waits one more step).\n"
     "        emit_first = _AIRACE_EMIT and bool(batch_queue) and getattr(batch_queue[-1][1], \"airace_emit_first\", False)\n"
     "        if emit_first:\n"
     "            self._airace_emit_first += 1\n"
     "            if self._airace_emit_first % 1000 == 0:\n"
     "                logger.info(\"[airace] emit_first=%d\", self._airace_emit_first)\n"
     "        if not emit_first and self.scheduler.has_requests():\n", "skip schedule"),
    ("            batch_queue.appendleft((future, deferred_scheduler_output, exec_future))\n\n        return engine_core_outputs, model_executed\n",
     "            batch_queue.appendleft((future, deferred_scheduler_output, exec_future))\n\n        return engine_core_outputs, (model_executed or emit_first)\n", "return"),
], header=("from vllm.logger import init_logger\n",
           "from vllm.airace import EMIT as _AIRACE_EMIT\n"
           "from vllm.logger import init_logger\n"))

# ============================================================================ 11. kv_cache_manager (ptail producer / consumer)
P = "vllm/v1/core/kv_cache_manager.py"
edit(P, [
    ("    def allocate_slots(\n        self,\n        request: Request,\n        num_new_tokens: int,\n        num_new_computed_tokens: int = 0,\n",
     "    def allocate_slots(self, request: Request, num_new_tokens: int, *args, **kwargs) -> KVCacheBlocks | None:\n"
     "        res = self._allocate_slots_impl(request, num_new_tokens, *args, **kwargs)\n"
     "        if res is not None and _AIRACE_PTAIL:  # [airace] ptail producer: last prompt chunk -> checkpoint\n"
     "            nnc = args[0] if len(args) > 0 else kwargs.get(\"num_new_computed_tokens\", 0)\n"
     "            next_ = args[3] if len(args) > 3 else kwargs.get(\"num_external_computed_tokens\", 0)\n"
     "            ptail.register_after_allocate(self, request, num_new_tokens, nnc, next_)\n"
     "        return res\n\n"
     "    def _allocate_slots_impl(\n        self,\n        request: Request,\n        num_new_tokens: int,\n        num_new_computed_tokens: int = 0,\n", "allocate_slots"),
    ("        blocks = self.create_kv_cache_blocks(computed_blocks)\n        return blocks, num_new_computed_tokens, shared_prefix_boundary\n",
     "        blocks = self.create_kv_cache_blocks(computed_blocks)\n"
     "        if _AIRACE_PTAIL:  # [airace] ptail consumer: extend the block-aligned hit to the checkpoint T\n"
     "            hit = ptail.probe_computed_blocks(self, request, blocks, num_new_computed_tokens)\n"
     "            if hit is not None:\n"
     "                return hit[0], hit[1], shared_prefix_boundary\n"
     "        return blocks, num_new_computed_tokens, shared_prefix_boundary\n", "get_computed_blocks"),
], header=("from vllm.logger import init_logger\n",
           "from vllm.airace import PTAIL as _AIRACE_PTAIL\n"
           "from vllm.airace import ptail\n"
           "from vllm.logger import init_logger\n"))

# ============================================================================ 12. block_pool (ptail hash promotion / reset)
P = "vllm/v1/core/block_pool.py"
edit(P, [
    ("    def cache_full_blocks(\n        self,\n        request: Request,\n        blocks: list[KVCacheBlock],\n        num_cached_blocks: int,\n        num_full_blocks: int,\n",
     "    def cache_full_blocks(self, request, blocks, num_cached_blocks, num_full_blocks, block_size, kv_cache_group_id,\n"
     "                          block_mask=None) -> None:\n"
     "        # [airace] ptail: keep the checkpoint hash of an attention block when the block fills up\n"
     "        keep = ptail.cache_full_blocks_pre(self, blocks, num_cached_blocks, num_full_blocks) if _AIRACE_PTAIL else ()\n"
     "        self._cache_full_blocks_impl(request, blocks, num_cached_blocks, num_full_blocks, block_size, kv_cache_group_id, block_mask)\n"
     "        if keep:\n"
     "            ptail.cache_full_blocks_post(self, keep)\n\n"
     "    def _cache_full_blocks_impl(\n        self,\n        request: Request,\n        blocks: list[KVCacheBlock],\n        num_cached_blocks: int,\n        num_full_blocks: int,\n", "cache_full_blocks"),
    ("    def reset_prefix_cache(self) -> bool:\n",
     "    def reset_prefix_cache(self) -> bool:\n"
     "        r = self._reset_prefix_cache_impl()\n"
     "        if r and _AIRACE_PTAIL:  # [airace]\n"
     "            ptail.on_reset_prefix_cache()\n"
     "        return r\n\n"
     "    def _reset_prefix_cache_impl(self) -> bool:\n", "reset"),
], header=("from vllm.logger import init_logger\n",
           "from vllm.airace import PTAIL as _AIRACE_PTAIL\n"
           "from vllm.airace import ptail\n"
           "from vllm.logger import init_logger\n"))

# ============================================================================ 13. torch_utils.async_tensor_h2d
P = "vllm/utils/torch_utils.py"
edit(P, [
    ('    """Copy list/numpy array/tensor async from host to device."""\n    if isinstance(data, np.ndarray):\n        data = torch.from_numpy(data)\n',
     '    """Copy list/numpy array/tensor async from host to device."""\n'
     "    if _AIRACE_FASTADD and isinstance(data, list) and len(data) > 4096 and dtype in _AIRACE_NP_DTYPE:\n"
     "        # [airace] large token-id lists: np.array(list) is 2-3x faster than torch.tensor(list)\n"
     "        t = torch.from_numpy(np.array(data, dtype=_AIRACE_NP_DTYPE[dtype]))\n"
     "        if PIN_MEMORY:\n            t = t.pin_memory()\n"
     "        return t.to(device=device, non_blocking=True)\n"
     "    if _AIRACE_H2D:\n"
     "        # [airace] small staging copies: skip pin_memory (cudaHostAlloc ~3 ms per call, 3 calls per prefill step)\n"
     "        if isinstance(data, list):\n"
     "            if len(data) <= _AIRACE_H2D_MAX:\n"
     "                t = torch.tensor(data, dtype=dtype, device=\"cpu\")\n"
     "                return t.to(device=device, dtype=dtype, non_blocking=True)\n"
     "        elif isinstance(data, np.ndarray) and data.size <= 4096:\n"
     "            return torch.from_numpy(data).to(device=device, dtype=dtype, non_blocking=True)\n"
     "        elif isinstance(data, torch.Tensor) and data.is_cpu and data.numel() <= 4096:\n"
     "            return data.to(device=device, dtype=dtype, non_blocking=True)\n"
     "    if isinstance(data, np.ndarray):\n        data = torch.from_numpy(data)\n", "async_tensor_h2d"),
], header=("PIN_MEMORY = is_pin_memory_available()\n",
           "PIN_MEMORY = is_pin_memory_available()\n\n"
           "from vllm.airace import FASTADD as _AIRACE_FASTADD  # noqa: E402\n"
           "from vllm.airace import H2D as _AIRACE_H2D  # noqa: E402\n"
           "from vllm.airace import env_int as _airace_env_int  # noqa: E402\n\n"
           "_AIRACE_H2D_MAX = _airace_env_int(\"VLLM_FIX_H2D_MAX\", 65536)\n"
           "_AIRACE_NP_DTYPE = {torch.int32: np.int32, torch.int64: np.int64, torch.float32: np.float32,\n"
           "                    torch.bool: np.bool_, torch.int16: np.int16, torch.uint8: np.uint8}\n"))

# ============================================================================ 14. warmup
P = "vllm/v1/worker/gpu/warmup.py"
s = rd(P)
if MARK not in s:
    s = sub(s, "def warmup_kernels(\n    model_runner: GPUModelRunner,\n", "def _warmup_kernels_impl(\n    model_runner: GPUModelRunner,\n", P, "rename")
    s += '''

# --------------------------------------------------------------------------- [airace] extra warm-up
_AIRACE_WARMUP_LENS = [int(x) for x in os.environ.get(
    "VLLM_FIX_WARMUP_LENS",
    "63,127,191,255,319,383,447,511,575,639,703,767,831,895,959,1023,1151,1279,1407,1535,1663,1791,1919,2047,"
    "16,17,31,32,33,65,129,257,513,1000,1025,1500,2049,3000,4096,4097,8192,12000,16383",
).split(",") if x.strip()]


def _airace_warm_topk_topp(model_runner) -> None:
    """The Triton top-k/top-p kernel is otherwise JIT-compiled by the first request with top_k/top_p."""
    import time
    import torch
    try:
        from vllm.v1.sample.ops.topk_topp_triton import apply_top_k_top_p_triton
        vocab = int(model_runner.model_config.get_vocab_size())
        dev = model_runner.device
        t0 = time.perf_counter()
        n = 0
        for B in (1, 16, 3):
            logits = torch.randn(B, vocab, device=dev, dtype=torch.float32)
            k = torch.full((B,), 40, device=dev, dtype=torch.int32)
            p = torch.full((B,), 0.9, device=dev, dtype=torch.float32)
            for kk, pp in ((k, p), (None, p), (k, None)):
                apply_top_k_top_p_triton(logits.clone(), kk, pp)
                n += 1
        torch.cuda.synchronize()
        logger.info("[airace] warmup: top-k/top-p Triton %d combos (%.1f s)", n, time.perf_counter() - t0)
    except Exception as e:  # noqa: BLE001
        logger.warning("[airace] warmup: top-k/top-p failed %r", e)


def warmup_kernels(
    model_runner: GPUModelRunner,
    worker_execute_model: Callable[[SchedulerOutput], Any],
    worker_sample_tokens: Callable[[GrammarOutput | None], Any],
) -> None:
    """Stock warm-up, then [airace] real prefill lengths (the stock warm-up prefills 9 tokens per request, so the
    Triton kernels of a 16k chunk - conv1d, quantiser, prepare_dflash_inputs - would JIT while serving) and the
    capture of the GDN CUDA graphs for every token bucket."""
    _warmup_kernels_impl(model_runner, worker_execute_model, worker_sample_tokens)
    if not _AIRACE_WARMUP or model_runner.is_encoder_only:
        return
    import time
    t0 = time.perf_counter()
    n_ok = 0
    if _AIRACE_GDNCG:
        gdn_cudagraph.set_capture(True)
    for L in _AIRACE_WARMUP_LENS:
        try:
            ok = run_mixed_prefill_decode_warmup(
                model_runner, worker_execute_model, worker_sample_tokens, L + 1, req_id_prefix="_airace_warm_%d" % L)
            n_ok += 1 if ok else 0
        except Exception as e:  # noqa: BLE001
            logger.warning("[airace] warmup: L=%d failed %r", L, e)
    if _AIRACE_GDNCG:
        gdn_cudagraph.set_capture(False)
        gdn_cudagraph.report()
    _airace_warm_topk_topp(model_runner)
    try:
        import torch
        torch.accelerator.synchronize()
    except Exception:  # noqa: BLE001
        pass
    logger.info("[airace] warmup: %d/%d extra prefill+decode steps (%.1f s)", n_ok, len(_AIRACE_WARMUP_LENS), time.perf_counter() - t0)
'''
    s = sub(s, "from vllm.logger import init_logger\n",
            "from vllm.airace import GDNCG as _AIRACE_GDNCG\n"
            "from vllm.airace import WARMUP as _AIRACE_WARMUP\n"
            "from vllm.airace import gdn_cudagraph\n"
            "from vllm.logger import init_logger\n", P, "import")
    if "\nimport os\n" not in s:
        s = "import os\n" + s if not s.startswith("#") else s.replace("\n\n", "\n\nimport os\n", 1)
    wr(P, s)
    print("edited:", P)

# ============================================================================ 15. rope (text-only positions)
P = "vllm/v1/worker/gpu/mm/rope.py"
edit(P, [
    ("    ) -> None:\n        if self.has_delta:\n            mrope_model = cast(SupportsMRoPE, model)\n",
     "    ) -> None:\n"
     "        if _AIRACE_FASTADD and not mm_features and self.has_delta:\n"
     "            # [airace] text-only prompt: positions = arange(L) on every dim, delta 0 -> written on the GPU\n"
     "            # directly instead of Python lists (.tolist() x3 + torch.tensor(list), ~12 ms for a 90k prompt).\n"
     "            L = len(prefill_token_ids)\n"
     "            base = self.num_dims * req_idx\n"
     "            dst = self.prefill_positions.gpu[base: base + self.num_dims, :L]\n"
     "            pos = torch.arange(L, dtype=dst.dtype, device=dst.device)\n"
     "            dst.copy_(pos.unsqueeze(0).expand(self.num_dims, L))\n"
     "            self.prefill_delta.np[req_idx] = 0\n"
     "            return\n"
     "        if self.has_delta:\n            mrope_model = cast(SupportsMRoPE, model)\n", "init_prefill_positions"),
], header=("import torch\n", "import torch\n\nfrom vllm.airace import FASTADD as _AIRACE_FASTADD\n"))

# ============================================================================ 16. offloading connector fix
P = "vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py"
edit(P, [
    ("    @classmethod\n    def from_spec(\n        cls,\n        spec: OffloadingSpec,\n        vllm_config: VllmConfig,\n        kv_cache_config: KVCacheConfig,\n    ) -> \"SchedulerOffloadConfig\":\n",
     "    @classmethod\n    def from_spec(cls, spec, vllm_config, kv_cache_config) -> \"SchedulerOffloadConfig\":\n"
     "        cfg = cls._from_spec_impl(spec, vllm_config, kv_cache_config)\n"
     "        if _AIRACE_OFFLOAD_FIX:\n"
     "            # [airace] DFlash is an eagle-family drafter, so every KV group was flagged is_eagle_group: the store\n"
     "            # dropped the last full chunk of every group and the Mamba groups (window = 1 chunk, state only at the\n"
     "            # chunk end) never had the required 2 consecutive chunks -> 0 offload hits. The drafter's KV of full\n"
     "            # prompt blocks is stable after prefill (same assumption as nodrop), so clear the flag.\n"
     "            n_eagle = sum(1 for g in cfg.kv_group_configs if g.is_eagle_group)\n"
     "            if n_eagle:\n"
     "                groups = tuple(g._replace(is_eagle_group=False) for g in cfg.kv_group_configs)\n"
     "                cfg = cfg._replace(kv_group_configs=groups)\n"
     "                logger.info(\"[airace] offload: cleared is_eagle_group on %d/%d KV groups\", n_eagle, len(groups))\n"
     "        return cfg\n\n"
     "    @classmethod\n    def _from_spec_impl(\n        cls,\n        spec: OffloadingSpec,\n        vllm_config: VllmConfig,\n        kv_cache_config: KVCacheConfig,\n    ) -> \"SchedulerOffloadConfig\":\n", "from_spec"),
], header=("from vllm.logger import init_logger\n",
           "from vllm.airace import OFFLOAD_FIX as _AIRACE_OFFLOAD_FIX\n"
           "from vllm.logger import init_logger\n"))

# ============================================================================ 17. flash_attn backend (D9 cache layout)
P = "vllm/v1/attention/backends/flash_attn.py"
edit(P, [
    ("        # (B, H, N, 2*D) -> ((B, N, H, D), (B, N, H, D))\n        key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)\n        # Fix degenerate strides on size-1 dims (e.g. num_kv_heads=1 with TP).\n",
     "        # (B, H, N, 2*D) -> ((B, N, H, D), (B, N, H, D))\n"
     "        if _AIRACE_FA_D9 and d9_kvcache.d9_use(self):\n"
     "            # [airace] D9: V stored transposed + pre-permuted -> FA3 V_colmajor path (no producer transpose)\n"
     "            key_cache, value_cache = d9_kvcache.d9_views(kv_cache, self.head_size)\n"
     "        else:\n"
     "            key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)\n"
     "        # Fix degenerate strides on size-1 dims (e.g. num_kv_heads=1 with TP).\n", "forward views"),
    ("        reshape_and_cache_flash(\n            key,\n            value,\n            key_cache,\n            value_cache,\n            slot_mapping,\n            self.kv_cache_dtype,\n            layer._k_scale,\n            layer._v_scale,\n        )\n\n    def _forward_with_dcp(\n",
     "        if _AIRACE_FA_D9 and d9_kvcache.d9_use(self):\n"
     "            # [airace] D9 layout writer (Triton), see vllm/airace/d9_kvcache.py\n"
     "            d9_kvcache.d9_write(key, value, kv_cache, slot_mapping, self.kv_cache_dtype, layer._k_scale, layer._v_scale)\n"
     "            return\n"
     "        reshape_and_cache_flash(\n            key,\n            value,\n            key_cache,\n            value_cache,\n            slot_mapping,\n            self.kv_cache_dtype,\n            layer._k_scale,\n            layer._v_scale,\n        )\n\n    def _forward_with_dcp(\n", "kv write"),
    ("logger = init_logger(__name__)\n",
     "logger = init_logger(__name__)\n\n"
     "if _AIRACE_FA_D9:  # [airace] keep our column-major V out of maybe_contiguous (see vllm/airace/d9_kvcache.py)\n"
     "    d9_kvcache.patch_flash_attn_interface()\n", "interface guard"),
], header=("from vllm.logger import init_logger\n",
           "from vllm.airace import FA_D9 as _AIRACE_FA_D9\n"
           "from vllm.airace import d9_kvcache\n"
           "from vllm.logger import init_logger\n"))

# ============================================================================ 18. model runner (ptail hooks, n-gram req_states)
P = "vllm/v1/worker/gpu/model_runner.py"
s = rd(P)
if MARK not in s:
    i = s.index("        self.req_states = RequestState(")
    j = s.index("\n        )\n", i) + len("\n        )\n")
    s = s[:j] + ("        if self.speculator is not None:  # [airace] the n-gram overlay reads the token history\n"
                 "            self.speculator.req_states = self.req_states\n") + s[j:]
    s = sub(s, "    def execute_model(\n        self,\n        scheduler_output: SchedulerOutput,\n        intermediate_tensors: IntermediateTensors | None = None,\n",
            "    def execute_model(self, scheduler_output, intermediate_tensors=None, dummy_run=False,\n"
            "                      skip_attn_for_dummy_run=False, is_profile=False, context_len=0):\n"
            "        if _AIRACE_PTAIL:  # [airace] ptail: expose this step's checkpoint plan to the GDN layers\n"
            "            ptail.runner_before_execute(scheduler_output)\n"
            "        try:\n"
            "            return self._execute_model_impl(scheduler_output, intermediate_tensors, dummy_run,\n"
            "                                            skip_attn_for_dummy_run, is_profile, context_len)\n"
            "        finally:\n"
            "            if _AIRACE_PTAIL:\n"
            "                ptail.runner_after_execute(scheduler_output)\n\n"
            "    def _execute_model_impl(\n        self,\n        scheduler_output: SchedulerOutput,\n        intermediate_tensors: IntermediateTensors | None = None,\n", P, "execute_model")
    s = sub(s, "from vllm.logger import init_logger\n",
            "from vllm.airace import PTAIL as _AIRACE_PTAIL\n"
            "from vllm.airace import ptail\n"
            "from vllm.logger import init_logger\n", P, "import")
    wr(P, s)
    print("edited:", P)

# ============================================================================ 19. mamba hybrid prepare_attn
P = "vllm/v1/worker/gpu/model_states/mamba_hybrid.py"
edit(P, [
    ("        kv_cache_config: KVCacheConfig,\n        for_capture: bool = False,\n    ) -> dict[str, Any]:\n        if cudagraph_mode == CUDAGraphMode.FULL:\n",
     "        kv_cache_config: KVCacheConfig,\n        for_capture: bool = False,\n    ) -> dict[str, Any]:\n"
     "        if _AIRACE_PTAIL:  # [airace] ptail: rows of this batch that checkpoint their GDN state at T\n"
     "            ptail.prepare_attn_tails(self, input_batch, kv_cache_config, for_capture)\n"
     "        if cudagraph_mode == CUDAGraphMode.FULL:\n", "prepare_attn"),
], header=("from vllm.config import VllmConfig\n",
           "from vllm.airace import PTAIL as _AIRACE_PTAIL\n"
           "from vllm.airace import ptail\n"
           "from vllm.config import VllmConfig\n"))

# ============================================================================ 20. worker utils copy_kv_cache_blocks_inplace (scratch slot)
P = "vllm/v1/worker/utils.py"
s = rd(P)
if MARK not in s:
    old = "        blocks = blocks.view(num_blocks, -1)\n"
    if s.count(old) != 1:
        raise SystemExit("copy_kv_cache_blocks_inplace anchor not found; inspect vllm/v1/worker/utils.py")
    s = s.replace(old,
                  "        nb = num_blocks\n"
                  "        if blocks.numel() % nb != 0:\n"
                  "            # [airace] the GDN CUDA-graph scratch slot lives outside the scheduler's pool -> the storage\n"
                  "            # holds one block more than num_blocks; index by the tensor's own slot count instead.\n"
                  "            nb = int(tensor.shape[0])\n"
                  "            assert blocks.numel() % nb == 0, (blocks.numel(), num_blocks, nb)\n"
                  "        blocks = blocks.view(nb, -1)\n")
    wr(P, s)
    print("edited:", P)

# ============================================================================ 21. GDN files (gdnmemo_dec2) + hooks
for f, dst in (("gdn_attn.py", "vllm/v1/attention/backends/gdn_attn.py"),
               ("qwen_gdn_linear_attn.py", "vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py")):
    if MARK not in rd(dst):
        shutil.copy(os.path.join(B119, "patch/gdnmemo_dec2", f), os.path.join(ROOT, dst))
P = "vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py"
s = rd(P)
if MARK not in s:
    s = sub(s, 'import os as _os\n_GDN_STRIDED = _os.environ.get("VLLM_GDN_STRIDED", "0") == "1"\n',
            '# [airace] the memoised-metadata / strided-kernel / ptail / CUDA-graph hooks below are team additions\n'
            'import os as _os\nfrom vllm.airace import GDNCG as _AIRACE_GDNCG\nfrom vllm.airace import PTAIL as _AIRACE_PTAIL\n'
            'from vllm.airace import gdn_cudagraph\n'
            '_GDN_STRIDED = _os.environ.get("VLLM_GDN_STRIDED", "1") == "1"\n', P, "strided env")
    s = sub(s, "    import _gdn_strided  # /patch (PYTHONPATH)\n", "    from vllm.airace import gdn_strided as _gdn_strided\n", P, "strided import")
    s = sub(s, "def _ptail_rt():\n    try:\n        import _ptail_rt as RT\n        return RT\n    except Exception:  # noqa: BLE001\n        return None\n",
            "def _ptail_rt():\n    if not _AIRACE_PTAIL:\n        return None\n    from vllm.airace import ptail_rt as RT\n    return RT\n", P, "ptail_rt")
    s = sub(s, "    def _forward_core(\n        self,\n        mixed_qkv: torch.Tensor,\n        b: torch.Tensor,\n        a: torch.Tensor,\n        core_attn_out: torch.Tensor,\n    ):\n",
            "    def _forward_core(self, mixed_qkv, b, a, core_attn_out):\n"
            "        if _AIRACE_GDNCG:  # [airace] CUDA graph for the GDN core on prefill / mixed steps (falls back to eager)\n"
            "            return gdn_cudagraph.forward_core(self, mixed_qkv, b, a, core_attn_out, self._forward_core_eager)\n"
            "        return self._forward_core_eager(mixed_qkv, b, a, core_attn_out)\n\n"
            "    def _forward_core_eager(\n        self,\n        mixed_qkv: torch.Tensor,\n        b: torch.Tensor,\n        a: torch.Tensor,\n        core_attn_out: torch.Tensor,\n    ):\n", P, "forward_core")
    s = sub(s, "    _extra = {}\n    if use_cp is not None:\n        _extra[\"use_cp\"] = use_cp\n",
            "    _extra = {}\n    if use_cp is not None:\n        _extra[\"use_cp\"] = use_cp\n"
            "    elif _AIRACE_GDNCG and cu_seqlens is not None:\n"
            "        # [airace] eager chunk kernel: CP only for one sequence longer than VLLM_FIX_GDNCG_EAGER_CP_MIN\n"
            "        _cp = gdn_cudagraph.eager_use_cp(int(cu_seqlens.numel()) - 1, int(q.shape[-3]))\n"
            "        if _cp is not None:\n"
            "            _extra[\"use_cp\"] = _cp\n", P, "eager use_cp")
    wr(P, s)
    print("edited:", P)
P = "vllm/v1/attention/backends/gdn_attn.py"
s = rd(P)
if MARK not in s:
    s = s.replace("import dataclasses\nimport os\nimport torch\n", "import dataclasses\nimport os\nimport torch\n\n# [airace] memoised GDN metadata (gdnmemo / gdnmemo2) - team additions, see vllm/airace\n", 1)
    assert MARK in s, "gdn_attn header"
    wr(P, s)
    print("edited:", P)

# ============================================================================ 22. FA python wrapper (keep colmajor V)
P = "third_party/vllm-flash-attn/vllm_flash_attn/flash_attn_interface.py"
edit(P, [
    ("def maybe_contiguous(x):\n    return x.contiguous() if x is not None and x.stride(-1) != 1 else x\n",
     "def maybe_contiguous(x):\n"
     "    # [airace] D9: a column-major V (contiguous along the sequence dim, x.stride(-3) == 1) must reach the\n"
     "    # kernel untouched; the stock wrapper copied it back to row-major so V_colmajor never executed.\n"
     "    if x is None or x.stride(-1) == 1:\n        return x\n"
     "    if x.dim() == 4 and x.stride(-3) == 1:\n        return x\n"
     "    return x.contiguous()\n", "maybe_contiguous"),
])

# ============================================================================ 23. setup.py package data
P = "setup.py"
edit(P, [
    ('        "model_executor/layers/fused_moe/configs/*.json",\n',
     '        "model_executor/layers/fused_moe/configs/*.json",\n        "airace/configs/*.json",  # [airace] Humming tile tables\n', "package_data"),
])


print("ALL EDITS APPLIED")
