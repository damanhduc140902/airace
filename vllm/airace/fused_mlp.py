# SPDX-License-Identifier: Apache-2.0
"""Fused SiluAndMul + per-token-group FP8 quantisation for the MLP ``down_proj`` input.

One Triton kernel replaces act_fn (bf16 write + read of the 17408-wide intermediate) and
the separate quantiser, then the block-scaled FP8 GEMM of down_proj is called directly with
the quantised input. Saves 2 x M x 17408 x 2 bytes of HBM traffic per layer at prefill.

Bitwise identical to the production path: vLLM compiles the model with inductor, whose
lowering of ``F.silu(gate) * up`` is a single fp32 kernel with one bf16 rounding
    g = f32(gate); h = bf16((g / (exp(-g) + 1)) * f32(up))
which is reproduced verbatim here (ACT=inductor). ACT=cuda reproduces the CUDA op
``silu_and_mul`` (two roundings) for reference. The quantiser is the same as
``fastquant._q_kernel`` (128-group, eps 1e-10, UE8M0 scales, TMA-aligned column-major).

Dispatch happens inside a custom op (a black box for dynamo): ntok < VLLM_FUSEMLP_MIN_TOK
(65) keeps the original path (act_fn + down_proj, i.e. Humming W4A16 at decode), otherwise
fused kernel + DeepGEMM. VLLM_FUSEMLP_CHECK=N compares the first N fused calls with the
original path in situ.
"""

import torch
from triton.language.extra import libdevice

from vllm.airace import env_flag, env_int, env_str, log
from vllm.triton_utils import tl, triton

_stats = {"fused": 0, "orig": 0, "check_ok": 0, "check_bad": 0}
_REG: list = []
MIN_TOK = env_int("VLLM_FUSEMLP_MIN_TOK", 65)
CHECK = env_int("VLLM_FUSEMLP_CHECK", 0)
ACT = env_str("VLLM_FUSEMLP_ACT", "inductor")  # inductor | cuda
PAIR = env_flag("VLLM_FIX_K2", False)  # K2 on: 1x256 groups -> pairwise-equal scales (must match airace/fastquant.py)


@triton.jit
def _silu_mul_quant_kernel(x_ptr, q_ptr, s_ptr, D, stride_xm, stride_qm, stride_sm, stride_sn,
                           eps, fp8_min, fp8_max, GS: tl.constexpr, BLOCK_G: tl.constexpr,
                           ACT_INDUCTOR: tl.constexpr, PAIR: tl.constexpr):
    m = tl.program_id(0)
    g0 = tl.program_id(1) * BLOCK_G
    offs_g = g0 + tl.arange(0, BLOCK_G)
    offs_n = offs_g[:, None] * GS + tl.arange(0, GS)[None, :]
    mask = offs_n < D
    base = x_ptr + m * stride_xm
    g = tl.load(base + offs_n, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(base + D + offs_n, mask=mask, other=0.0).to(tl.float32)
    if ACT_INDUCTOR:
        e = libdevice.exp(-g)
        den = e + 1.0
        sg = g / den
        h = (sg * u).to(tl.bfloat16).to(tl.float32)
    else:
        sg = libdevice.div_rn(g, 1.0 + libdevice.exp(-g))
        sg = sg.to(tl.bfloat16).to(tl.float32)
        h = (sg * u).to(tl.bfloat16).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(h), axis=1), eps)
    if PAIR:  # K2: see airace/deepgemm_k2.py
        amax2 = tl.max(tl.reshape(amax, (BLOCK_G // 2, 2)), axis=1)
        amax = tl.reshape(tl.broadcast_to(amax2[:, None], (BLOCK_G // 2, 2)), (BLOCK_G,))
    scale = tl.maximum(amax / fp8_max, 1e-10)
    bits = scale.to(tl.int32, bitcast=True)
    ex = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    ex = tl.where(mant != 0, ex + 1, ex)
    scale = (ex << 23).to(tl.float32, bitcast=True)
    y = h / scale[:, None]
    y = tl.minimum(tl.maximum(y, fp8_min), fp8_max)
    tl.store(q_ptr + m * stride_qm + offs_n, y.to(tl.float8e4nv), mask=mask)
    tl.store(s_ptr + m * stride_sm + offs_g * stride_sn, scale, mask=offs_g < tl.cdiv(D, GS))


def _tma_aligned(m: int) -> int:
    return (m + 3) // 4 * 4


def silu_mul_quant(x: torch.Tensor, act: str | None = None):
    """x: (M, 2*D) bf16 contiguous [gate || up] -> (q fp8 (M, D), s fp32 (M, D/128) TMA-aligned column-major)."""
    assert x.dim() == 2 and x.is_contiguous() and x.dtype == torch.bfloat16
    M, D2 = x.shape
    D = D2 // 2
    assert D % 128 == 0
    G = D // 128
    q = torch.empty((M, D), device=x.device, dtype=torch.float8_e4m3fn)
    s = torch.empty_strided((M, G), (1, _tma_aligned(M)), device=x.device, dtype=torch.float32)
    BLOCK_G = 8
    _silu_mul_quant_kernel[(M, triton.cdiv(G, BLOCK_G))](
        x, q, s, D, x.stride(0), q.stride(0), s.stride(0), s.stride(1), 1e-10, -448.0, 448.0,
        GS=128, BLOCK_G=BLOCK_G, ACT_INDUCTOR=((ACT if act is None else act) == "inductor"), PAIR=PAIR, num_warps=4)
    return q, s


def _resolve(mlp):
    """Find the DeepGEMM block-scaled fp8 kernel object of down_proj (directly or as a dynamic kernel's fallback)."""
    try:
        from vllm.model_executor.kernels.linear.scaled_mm.deep_gemm import DeepGemmFp8BlockScaledMMKernel
        qm = mlp.down_proj.quant_method
        k = getattr(qm, "fp8_linear", None)
        for cand in (k, getattr(k, "fallback", None), getattr(k, "deepgemm_kernel", None)):
            if isinstance(cand, DeepGemmFp8BlockScaledMMKernel):
                w = mlp.down_proj.weight
                if w.dtype == torch.float8_e4m3fn and w.shape[1] % 128 == 0 and w.shape[0] % 64 == 0:
                    log("fusemlp", "down_proj kernel %s -> DeepGEMM %s, weight %s"
                        % (type(k).__name__, type(cand).__name__, tuple(w.shape)))
                    return cand
        log("fusemlp", "down_proj kernel %s has no DeepGEMM path -> original path kept" % type(k).__name__)
    except Exception as e:  # noqa: BLE001
        log("fusemlp", "resolve failed: %r" % (e,))
    return None


def _check(mlp, gate_up, out, ntok, k, p, ws):
    ref, _ = mlp.down_proj(mlp.act_fn(gate_up))
    same = torch.equal(out, ref)
    nd = 0 if same else (out != ref).sum().item()
    msg = "check %d: ntok=%d act=%s bitwise=%s diff_elems=%d/%d" % (_stats["fused"], ntok, ACT, same, nd, out.numel())
    _stats["check_ok" if same else "check_bad"] += 1
    if not same:
        try:
            from vllm.model_executor.layers.quantization.utils import fp8_utils as FU
            h = mlp.act_fn(gate_up)
            q_ref, s_ref = FU.per_token_group_quant_fp8(h, 128, column_major_scales=True, use_ue8m0=k.use_deep_gemm_e8m0)
            q, s = silu_mul_quant(gate_up)
            dq = (q.view(torch.uint8) != q_ref.view(torch.uint8)).sum().item()
            ds = (s != s_ref).sum().item()
            out2 = k.apply_block_scaled_mm(A=q_ref, B=p.weight, As=s_ref, Bs=ws)
            msg += " | q diff %d, s diff %d, gemm-with-ref-quant bitwise=%s" % (dq, ds, torch.equal(out2, ref))
        except Exception as e:  # noqa: BLE001
            msg += " | diag failed: %r" % (e,)
    log("fusemlp", msg)


@torch.library.custom_op("airace::fused_mlp_down", mutates_args=())
def _down(gate_up: torch.Tensor, mlp_id: int) -> torch.Tensor:
    mlp = _REG[mlp_id]
    ntok = gate_up.shape[0]
    if ntok >= MIN_TOK:
        if mlp._fq_kernel is None and not mlp._fq_checked:
            mlp._fq_checked = True
            mlp._fq_kernel = _resolve(mlp)
        k = mlp._fq_kernel
        if k is not None:
            q, s = silu_mul_quant(gate_up)
            p = k._get_layer_params(mlp.down_proj)
            ws = p.weight_scale if p.weight_scale_inv is None else p.weight_scale_inv
            _stats["fused"] += 1
            out = k.apply_block_scaled_mm(A=q, B=p.weight, As=s, Bs=ws)
            if _stats["fused"] <= CHECK:
                _check(mlp, gate_up, out, ntok, k, p, ws)
            return out
    _stats["orig"] += 1
    h = mlp.act_fn(gate_up)
    out, _ = mlp.down_proj(h)
    return out


@_down.register_fake
def _(gate_up, mlp_id):
    return gate_up.new_empty((gate_up.shape[0], _REG[mlp_id].down_proj.weight.shape[0]))


def register(mlp) -> None:
    """Called from Qwen2MoeMLP.__init__: give the module an id for the custom op."""
    mlp._fq_id = len(_REG)
    mlp._fq_kernel = None
    mlp._fq_checked = False
    _REG.append(mlp)


def down(gate_up: torch.Tensor, mlp) -> torch.Tensor:
    return torch.ops.airace.fused_mlp_down(gate_up, mlp._fq_id)


def summary() -> str:
    return "calls: fused=%d orig=%d check ok=%d bad=%d" % (
        _stats["fused"], _stats["orig"], _stats["check_ok"], _stats["check_bad"])
