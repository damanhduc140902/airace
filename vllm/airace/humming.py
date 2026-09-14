# SPDX-License-Identifier: Apache-2.0
"""W4A16 / W8A16 Humming GEMM for the decode phase (small M).

Decode reads ~21 GB of weights per step to produce a handful of tokens, so it is bound by
weight bandwidth. Humming (``humming-kernels``, shipped with vLLM 0.28) dequantises int4/int8
weights to bf16 in registers and feeds them to wgmma as operand A while the (few) tokens are
operand B. We use it for:

  * MLP gate_up / down and the attention / GDN projections of the TARGET model
    (``convert_fp8_linear`` / ``apply_fp8_linear``): the FP8 block-scaled checkpoint weight
    is dequantized once at load time and re-quantized to int4 group 64; the FP8 weight is
    kept for prefill. M <= VLLM_HUMMING_MAX_TOKENS (64) goes to Humming, larger M to FP8.
  * the TARGET lm_head at small M (``apply_target_head``): int8 group 128 (2.5 GB bf16 ->
    1.27 GB), changes the logits numerically -> gated with GPQA (see docs).
  * every Linear of the DFlash2 DRAFTER (``convert_drafter``): int4 group 64 (3.6 GB ->
    0.95 GB). Only the draft changes; the verifier keeps the output distribution.
  * the lm_head copy used for the drafter's candidate top-k (``wrap_drafter_candidate_head``).

Tile tables: ``configs/humming_tuned_h200.json`` holds the per-M-band tile configs from the
H200 sweep ({"NxK": [[lo, hi, cfg], ...]}); bands not covered fall back to Humming's
heuristics. The int4 MLP tables for M <= 24 are the production values in ``_TUNED``.
"""

import json
import os
import time

import torch

from vllm.airace import config_path, env_flag, env_int, env_str, log

_COMPUTE = json.dumps({"use_f16_accum": False, "use_m_major_input_scale": False, "gemm_type": "dense"})

# ---- tuned tables -----------------------------------------------------------------------
_TUNED = {
    (34816, 5120): {"bn": 256, "bk": 64, "wn": 64, "wk": 64, "ns": 3, "cta": 4},
    (5120, 17408): {"bn": 256, "bk": 64, "wn": 64, "wk": 64, "ns": 3, "cta": 3},
}
_default_json = config_path("humming_tuned_h200.json")
TUNED_JSON = env_str("VLLM_HUMMING_TUNED_JSON", _default_json if os.path.exists(_default_json) else "")
_LAB: dict = {}
if TUNED_JSON:
    try:
        _LAB = json.load(open(TUNED_JSON))
    except Exception as e:  # noqa: BLE001
        log("humming", "cannot read VLLM_HUMMING_TUNED_JSON=%s: %r -> heuristics" % (TUNED_JSON, e))
        _LAB = {}


def _tuned_rows(N, K):
    c = _TUNED.get((N, K))
    if c is None or N % c["bn"]:
        return None
    rows = []
    for lo, hi, bm in ((0, 8, 8), (8, 16, 16), (16, 24, 24)):
        rows.append([lo, hi, {
            "block_shape": [bm, c["bn"], c["bk"]], "warp_shape": [bm, c["wn"], c["wk"]],
            "num_stages": c["ns"], "num_ctas_per_sm": c["cta"], "use_stream_k": True,
            "use_f16_accum": False, "use_mbarrier": True, "use_tma": True, "use_warp_spec": True,
        }])
    return rows


def lab_rows(N, K):
    rows = _LAB.get("%dx%d" % (N, K), [])
    out = []
    for lo, hi, cfg in rows:
        cfg = {k: v for k, v in dict(cfg).items() if k != "num_sms"}
        out.append([int(lo), int(hi), cfg])
    out.sort(key=lambda r: r[0])
    return out


def merge_bands(lab, heur):
    """Overlay lab bands onto the heuristics table (which covers [0, inf)); gaps come from heur."""
    def clip(a, b):
        out = []
        for lo, hi, c in heur:
            l, h = max(lo, a), min(hi, b)
            if h > l:
                out.append([l, h, c])
        return out
    rows, cur = [], 0
    for lo, hi, c in sorted(lab, key=lambda r: r[0]):
        if hi <= cur:
            continue
        if lo > cur:
            rows += clip(cur, lo)
        rows.append([max(lo, cur), hi, c])
        cur = hi
    rows += clip(cur, 1 << 30)
    return rows


def _merge_prod_lab_heur(prod_rows, lab, heur):
    rows = list(prod_rows) if prod_rows else []
    lo_next = rows[-1][1] if rows else 0
    for lo, hi, cfg in lab:
        if hi <= lo_next:
            continue
        rows.append([max(lo, lo_next), hi, cfg])
        lo_next = hi
    for lo, hi, cfg in heur:
        if hi <= lo_next:
            continue
        rows.append([max(lo, lo_next), hi, cfg])
        lo_next = hi
    return rows


def _fmt_rows(rows, lim=128):
    return " | ".join("(%d,%d] bm%d bn%d bk%d wn%d ns%d cta%d" % (
        lo, hi, c["block_shape"][0], c["block_shape"][1], c["block_shape"][2], c["warp_shape"][1],
        c.get("num_stages", 0), c.get("num_ctas_per_sm", 1)) for lo, hi, c in rows if lo < lim)


def build_layer(w_bf16: torch.Tensor, dtype: str, group: int):
    """Quantize a bf16 [N, K] weight into a Humming layer; returns (layer, heuristics rows, nbytes)."""
    from humming.layer import HummingLayer
    from humming.tune import get_heuristics_config
    N, K = w_bf16.shape
    L = HummingLayer(
        shape_n=N, shape_k=K, num_experts=0,
        weight_config={"dtype": dtype, "group_size": group, "scale_dtype": "bfloat16",
                       "has_zero_point": False, "is_fp_zero_point": False},
        input_config={"dtype": "bfloat16", "group_size": 0},
        torch_dtype=torch.bfloat16,
    ).to(w_bf16.device)
    L.load_from_unquantized(w_bf16)
    L.transform()
    heur = get_heuristics_config(layer_config=L.humming_config, gemm_type="dense")
    nbytes = sum(p.numel() * p.element_size() for p in L.parameters())
    return L, heur, nbytes


def _dequant_block_fp8(w, s, bn=128, bk=128):
    """Block-scaled fp8 [N, K] with bf16 scales [N/bn, K/bk] -> fp32."""
    sf = s.to(torch.float32)
    e = torch.repeat_interleave(sf, bn, dim=0)
    e = torch.repeat_interleave(e, bk, dim=1)
    return w.to(torch.float32) * e[: w.shape[0], : w.shape[1]]


# ======================================================================================
# 1. target model FP8 linears (Fp8LinearMethod) -> Humming int4 at small M
# ======================================================================================
GROUP = env_int("VLLM_HUMMING_GROUP", 64)
SCHEME = env_str("VLLM_HUMMING_SCHEME", "int4")
MAX_TOKENS = env_int("VLLM_HUMMING_MAX_TOKENS", 64)
SHAPES = set()
for _tok in env_str("VLLM_HUMMING_SHAPES", "34816x5120,5120x17408,16384x5120,5120x6144,14336x5120").split(","):
    _tok = _tok.strip()
    if _tok:
        _n, _k = _tok.lower().split("x")
        SHAPES.add((int(_n), int(_k)))
DEBUG = env_flag("VLLM_HUMMING_DEBUG", False)
DEBUG_EVERY = env_int("VLLM_HUMMING_DEBUG_EVERY", 20000)

_REG: dict[int, tuple] = {}
_state = {"n": 0, "bytes_before": 0, "bytes_after": 0, "hum_calls": 0, "fp8_calls": 0, "hist": {}, "announced": False}


def wants_layer(method, layer) -> bool:
    w = getattr(layer, "weight", None)
    return (w is not None and w.dim() == 2 and tuple(w.shape) in SHAPES
            and getattr(method, "block_quant", False) and not getattr(method, "use_marlin", False))


def convert_fp8_linear(method, layer) -> bool:
    """Replace the FP8 weight of ``layer`` with a Humming layer for small-M decode. Returns False on failure."""
    if not _state["announced"]:
        _state["announced"] = True
        log("humming", "on: scheme=%s group=%d max_tokens=%d shapes=%s table=%s"
            % (SCHEME, GROUP, MAX_TOKENS, sorted(SHAPES), TUNED_JSON or "-"))
    try:
        w = layer.weight.data
        s = getattr(layer, "weight_scale_inv", None)
        if s is None:
            s = getattr(layer, "weight_scale", None)
        assert s is not None, "weight_scale_inv/weight_scale not found"
        N, K = w.shape
        w_deq = _dequant_block_fp8(w, s.data).to(torch.bfloat16)
        L, heur, after = build_layer(w_deq, SCHEME, GROUP)
        del w_deq
        prod, lab = _tuned_rows(N, K), lab_rows(N, K)
        rows = heur if (prod is None and not lab) else _merge_prod_lab_heur(prod, lab, heur)
        if _state["n"] == 0:
            log("humming", "shape %dx%d table: %s" % (N, K, _fmt_rows(rows)))
        before = w.numel() * w.element_size()
        del w
        torch.cuda.empty_cache()
        hid = len(_REG)
        _REG[hid] = (L, json.dumps(rows), method, layer)
        layer._hum_id = hid
        layer._hum_n = N
        _state["n"] += 1
        _state["bytes_before"] += before
        _state["bytes_after"] += after
        if _state["n"] <= 2 or _state["n"] % 32 == 0:
            log("humming", "converted %3d layers | %dx%d | %.1f MB -> %.1f MB" % (_state["n"], N, K, before / 1e6, after / 1e6))
        return True
    except Exception as e:  # noqa: BLE001
        log("humming", "cannot convert %s: %s: %s -> FP8 kept" % (tuple(layer.weight.shape), type(e).__name__, str(e)[:120]))
        return False


@torch.library.custom_op("airace::humming_linear", mutates_args=())
def _mlp_linear(x: torch.Tensor, hid: int, n_out: int) -> torch.Tensor:
    L, tuning, method, layer = _REG[hid]
    ntok = x.shape[0]
    if DEBUG:
        _state["hist"][ntok] = _state["hist"].get(ntok, 0) + 1
        tot = _state["hum_calls"] + _state["fp8_calls"]
        if tot and tot % DEBUG_EVERY == 0:
            h = sorted(_state["hist"].items(), key=lambda kv: -kv[1])[:10]
            log("humming", "DISPATCH: humming=%d fp8=%d | common ntok: %s" % (_state["hum_calls"], _state["fp8_calls"], h))
    if ntok > MAX_TOKENS:  # prefill -> FP8 (weights kept)
        _state["fp8_calls"] += 1
        return method.apply_fp8(layer, x, None)
    _state["hum_calls"] += 1
    out = x.new_empty((ntok, n_out))
    L.forward(x, outputs=out, tuning_config=tuning, compute_config=_COMPUTE)
    return out


@_mlp_linear.register_fake
def _(x, hid, n_out):
    return x.new_empty((x.shape[0], n_out))


def apply_fp8_linear(layer, x: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    """Fp8LinearMethod.apply for a converted layer."""
    flat = x.reshape(-1, x.shape[-1])
    out = torch.ops.airace.humming_linear(flat, layer._hum_id, layer._hum_n)
    out = out.view(*x.shape[:-1], out.shape[-1])
    if bias is not None:
        out = out + bias
    return out


def summary_fp8() -> str:
    return "DISPATCH humming=%d fp8=%d | %d layers | FP8 %.2f GB kept + Humming %.2f GB" % (
        _state["hum_calls"], _state["fp8_calls"], _state["n"], _state["bytes_before"] / 1e9, _state["bytes_after"] / 1e9)


# ======================================================================================
# 2. target lm_head (LogitsProcessor._apply_head) -> Humming int8 at small M
# ======================================================================================
LMT_DTYPE = env_str("VLLM_LMT_DTYPE", "int8")
LMT_GROUP = env_int("VLLM_LMT_GROUP", 128 if LMT_DTYPE == "int8" else 64)
LMT_MAX = env_int("VLLM_LMT_MAX", 64)
LMT_MIN_N = env_int("VLLM_LMT_MIN_N", 100000)
_LMT_STAT = {"hum": 0, "orig": 0}
_LMT_BY_PTR: dict[int, int] = {}
_LMT_REG: dict[int, tuple] = {}


def _lmt_get(lm_head) -> int:
    w = lm_head.weight
    key = w.data_ptr()
    if key in _LMT_BY_PTR:
        return _LMT_BY_PTR[key]
    N, K = w.shape
    t0 = time.perf_counter()
    L, heur, nbytes = build_layer(w.data.to(torch.bfloat16), LMT_DTYPE, LMT_GROUP)
    rows = merge_bands(lab_rows(N, K), heur)
    hid = len(_LMT_REG)
    _LMT_REG[hid] = (L, json.dumps(rows), N)
    _LMT_BY_PTR[key] = hid
    torch.cuda.synchronize()
    log("humming", "target lm_head %dx%d -> %s g%d (%.0f MB, %.1f s), max_tok=%d, table: %s" % (
        N, K, LMT_DTYPE, LMT_GROUP, nbytes / 1e6, time.perf_counter() - t0, LMT_MAX,
        " ".join("(%d,%d]bm%d bn%d" % (lo, hi, c["block_shape"][0], c["block_shape"][1]) for lo, hi, c in rows if lo < 64)))
    return hid


@torch.library.custom_op("airace::humming_head", mutates_args=())
def _head(x: torch.Tensor, hid: int, n_out: int) -> torch.Tensor:
    L, tuning, N = _LMT_REG[hid]
    flat = x.reshape(-1, x.shape[-1])
    out = flat.new_empty((flat.shape[0], n_out))
    L.forward(flat, outputs=out, tuning_config=tuning, compute_config=_COMPUTE)
    return out.view(*x.shape[:-1], n_out)


@_head.register_fake
def _(x, hid, n_out):
    return x.new_empty((*x.shape[:-1], n_out))


def apply_target_head(logits_processor, lm_head, hidden_states, embedding_bias):
    """Returns logits via Humming when eligible, else None (caller runs the bf16 path)."""
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod
    w = getattr(lm_head, "weight", None)
    if (embedding_bias is None and w is not None and w.dim() == 2 and w.dtype == torch.bfloat16
            and w.shape[0] >= LMT_MIN_N and w.shape[0] % 64 == 0 and w.shape[1] % 128 == 0
            and isinstance(getattr(lm_head, "quant_method", None), UnquantizedEmbeddingMethod)
            and (logits_processor.head_dtype is None or logits_processor.head_dtype == hidden_states.dtype)):
        ntok = hidden_states.reshape(-1, hidden_states.shape[-1]).shape[0]
        if ntok <= LMT_MAX:
            try:
                hid = _lmt_get(lm_head)
                _LMT_STAT["hum"] += 1
                return torch.ops.airace.humming_head(hidden_states, hid, w.shape[0])
            except Exception as e:  # noqa: BLE001
                log("humming", "target lm_head failed %r -> bf16" % (e,))
    _LMT_STAT["orig"] += 1
    return None


# ======================================================================================
# 3. DFlash2 drafter linears -> Humming int4
# ======================================================================================
DW4_MAX = env_int("VLLM_DRAFT_W4_MAX", 128)
DW4_GROUP = env_int("VLLM_DRAFT_W4_GROUP", 64)
DW4_DTYPE = env_str("VLLM_DRAFT_W4_DTYPE", "int4")
DW4_SKIP = [s for s in env_str("VLLM_DRAFT_W4_SKIP", "").split(",") if s]
DW4_LOG = env_flag("VLLM_DRAFT_W4_LOG", True)
_DW4_STAT = {"w4": 0, "bf16": 0, "layers": 0, "bytes_bf16": 0, "bytes_w4": 0}
_DW4_REG: dict[int, tuple] = {}


@torch.library.custom_op("airace::humming_draft_linear", mutates_args=())
def _draft_linear(x: torch.Tensor, hid: int, n_out: int) -> torch.Tensor:
    L, layer = _DW4_REG[hid]
    flat = x.reshape(-1, x.shape[-1])
    ntok = flat.shape[0]
    if ntok > DW4_MAX or L is None:
        _DW4_STAT["bf16"] += 1
        return torch.nn.functional.linear(flat, layer.weight).view(*x.shape[:-1], n_out)
    _DW4_STAT["w4"] += 1
    out = flat.new_empty((ntok, n_out))
    L.forward(flat, outputs=out, tuning_config=layer._dw4_tuning, compute_config=_COMPUTE)
    return out.view(*x.shape[:-1], n_out)


@_draft_linear.register_fake
def _(x, hid, n_out):
    return x.new_empty((*x.shape[:-1], n_out))


class _W4Method:
    """quant_method replacement for a drafter Linear: apply() goes through the custom op, everything else is delegated."""

    def __init__(self, orig, hid, n_out):
        self._orig = orig
        self._hid = hid
        self._n = n_out

    def apply(self, layer, x, bias=None):
        out = torch.ops.airace.humming_draft_linear(x, self._hid, self._n)
        if bias is not None:
            out = out + bias
        return out

    def __getattr__(self, name):
        return getattr(self._orig, name)


def convert_drafter(dm) -> None:
    from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
    model = getattr(dm, "model", dm)
    t0 = time.perf_counter()
    for name, mod in model.named_modules():
        if not isinstance(mod, LinearBase) or not isinstance(getattr(mod, "quant_method", None), UnquantizedLinearMethod):
            continue
        w = getattr(mod, "weight", None)
        if w is None or w.dim() != 2 or w.dtype != torch.bfloat16:
            continue
        if any(s and s in name for s in DW4_SKIP):
            log("humming", "drafter: skip %s (VLLM_DRAFT_W4_SKIP)" % name)
            continue
        N, K = w.shape
        if N % 64 or K % DW4_GROUP or K % 128:
            log("humming", "drafter: skip %s %dx%d (not divisible)" % (name, N, K))
            continue
        try:
            L, heur, nbytes = build_layer(w.data, DW4_DTYPE, DW4_GROUP)
            rows = merge_bands(lab_rows(N, K), heur)
        except Exception as e:  # noqa: BLE001
            log("humming", "drafter: cannot convert %s %dx%d: %r -> bf16" % (name, N, K, e))
            continue
        hid = len(_DW4_REG)
        _DW4_REG[hid] = (L, mod)
        mod._dw4_tuning = json.dumps(rows)
        mod.quant_method = _W4Method(mod.quant_method, hid, N)
        _DW4_STAT["layers"] += 1
        _DW4_STAT["bytes_bf16"] += w.numel() * w.element_size()
        _DW4_STAT["bytes_w4"] += nbytes
        if DW4_LOG and (_DW4_STAT["layers"] <= 6 or _DW4_STAT["layers"] % 8 == 0):
            log("humming", "drafter %s: %dx%d bf16 %.0f MB -> %s g%d %.0f MB | %s" % (
                name, N, K, w.numel() * 2 / 1e6, DW4_DTYPE, DW4_GROUP, nbytes / 1e6,
                " ".join("(%d,%d]bm%d bn%d cta%d" % (lo, hi, c["block_shape"][0], c["block_shape"][1], c.get("num_ctas_per_sm", 1)) for lo, hi, c in rows if lo < 64)))
    log("humming", "drafter: converted %d linears | bf16 %.2f GB -> %s %.2f GB (%.1f s); max_tok=%d" % (
        _DW4_STAT["layers"], _DW4_STAT["bytes_bf16"] / 1e9, DW4_DTYPE, _DW4_STAT["bytes_w4"] / 1e9, time.perf_counter() - t0, DW4_MAX))
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


# ======================================================================================
# 4. drafter candidate lm_head (compute_candidates top-k) -> Humming int4 copy
# ======================================================================================
LMH_MAX_TOKENS = env_int("VLLM_LMH_MAX_TOKENS", 176)
LMH_GROUP = env_int("VLLM_LMH_GROUP", 64)
LMH_DTYPE = env_str("VLLM_LMH_DTYPE", "int4")
_LMH_STAT = {"w4": 0, "bf16": 0}


def wrap_drafter_candidate_head(dflash_model) -> None:
    lp = getattr(dflash_model, "candidate_logits_processor", None)
    lm_head = getattr(dflash_model, "lm_head", None)
    if lp is None or lm_head is None:
        log("humming", "drafter has no candidate_logits_processor / lm_head -> candidate head kept bf16")
        return
    w = lm_head.weight.data
    N, K = w.shape
    t0 = time.perf_counter()
    L, heur, nbytes = build_layer(w.to(torch.bfloat16), LMH_DTYPE, LMH_GROUP)
    rows = merge_bands(lab_rows(N, K), heur)
    tuning = json.dumps(rows)
    torch.cuda.synchronize()
    log("humming", "drafter candidate lm_head %dx%d -> %s g%d (%.0f MB, %.1f s) max_tok=%d" % (
        N, K, LMH_DTYPE, LMH_GROUP, nbytes / 1e6, time.perf_counter() - t0, LMH_MAX_TOKENS))
    orig_apply = lp._apply_head

    def apply_head(lm_head_, hidden_states, embedding_bias=None):
        if (lm_head_ is lm_head and embedding_bias is None and hidden_states.shape[-1] == K
                and hidden_states.shape[0] <= LMH_MAX_TOKENS):
            _LMH_STAT["w4"] += 1
            x = hidden_states.reshape(-1, K)
            out = x.new_empty((x.shape[0], N))
            L.forward(x, outputs=out, tuning_config=tuning, compute_config=_COMPUTE)
            return out
        _LMH_STAT["bf16"] += 1
        return orig_apply(lm_head_, hidden_states, embedding_bias)

    # instance-level override of the drafter's own LogitsProcessor (the target's processor is untouched)
    lp._apply_head = apply_head


def summary_all() -> str:
    return ("fp8-linear: hum=%d fp8=%d | target-head: hum=%d bf16=%d | drafter: w4=%d bf16=%d | candidate-head: w4=%d bf16=%d"
            % (_state["hum_calls"], _state["fp8_calls"], _LMT_STAT["hum"], _LMT_STAT["orig"],
               _DW4_STAT["w4"], _DW4_STAT["bf16"], _LMH_STAT["w4"], _LMH_STAT["bf16"]))
