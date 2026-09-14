# SPDX-License-Identifier: Apache-2.0
"""Triton per-token-group FP8 quantiser (replaces the CUDA ``per_token_group_fp8_quant``).

The CUDA kernel in vLLM 0.28 runs at ~1.4 TB/s (29 % of H200 HBM bandwidth) and costs
about 10 % of every cold prefill step. This kernel handles one row and BLOCK_G groups per
program and reaches ~4 TB/s: 16k x 5120 183 us -> 68 us, 16k x 17408 647 us -> 217 us.

Numerics are bitwise identical to the CUDA kernel in the UE8M0 mode used by DeepGEMM:
    amax  = max(|x| over the 128-group, eps)
    scale = 2 ** ceil(log2(max(amax / 448, 1e-10)))      (computed exactly with bit tricks)
    y     = clamp(x / scale, -448, 448) -> e4m3 (round to nearest)
The non-UE8M0 (fp32 scale) mode is not bitwise with the CUDA kernel, so the caller falls
back to the original implementation for it. Scales are written in whatever layout the
caller asked for (row-major / column-major / TMA-aligned column-major).
"""

import torch

from vllm.airace import env_flag
from vllm.triton_utils import tl, triton

FP8 = torch.float8_e4m3fn
# K2 (see airace/deepgemm_k2.py): amax over PAIRS of 128-groups so two adjacent K-blocks share a scale.
PAIR = env_flag("VLLM_FIX_K2", False)
_stats = {"fast": 0, "fallback": 0}


@triton.jit
def _q_kernel(x_ptr, y_ptr, s_ptr, N, stride_xm, stride_ym, stride_sm, stride_sn, eps,
              fp8_min, fp8_max, GS: tl.constexpr, BLOCK_G: tl.constexpr, PAIR: tl.constexpr):
    m = tl.program_id(0)
    g0 = tl.program_id(1) * BLOCK_G
    offs_g = g0 + tl.arange(0, BLOCK_G)
    offs_n = offs_g[:, None] * GS + tl.arange(0, GS)[None, :]
    mask = offs_n < N
    x = tl.load(x_ptr + m * stride_xm + offs_n, mask=mask, other=0.0).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(x), axis=1), eps)
    if PAIR:  # K2: one scale per 1x256 group, written into both 128-slots
        amax2 = tl.max(tl.reshape(amax, (BLOCK_G // 2, 2)), axis=1)
        amax = tl.reshape(tl.broadcast_to(amax2[:, None], (BLOCK_G // 2, 2)), (BLOCK_G,))
    scale = tl.maximum(amax / fp8_max, 1e-10)
    # scale = 2 ** ceil(log2(scale)), exactly, via the float32 bit pattern
    bits = scale.to(tl.int32, bitcast=True)
    e = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    e = tl.where(mant != 0, e + 1, e)
    scale = (e << 23).to(tl.float32, bitcast=True)
    y = x / scale[:, None]
    y = tl.minimum(tl.maximum(y, fp8_min), fp8_max)
    tl.store(y_ptr + m * stride_ym + offs_n, y.to(tl.float8e4nv), mask=mask)
    tl.store(s_ptr + m * stride_sm + offs_g * stride_sn, scale, mask=offs_g < tl.cdiv(N, GS))


def per_token_group_quant_fp8_fast(
    x: torch.Tensor,
    group_size: int,
    eps: float,
    dtype: torch.dtype | None,
    column_major_scales: bool,
    tma_aligned_scales: bool,
    out_q: torch.Tensor | None,
    use_ue8m0: bool,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Fast path of ``per_token_group_quant_fp8``; returns None when not applicable."""
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        get_fp8_min_max,
        get_tma_aligned_size,
    )

    ok = (
        use_ue8m0
        and group_size == 128
        and x.dim() == 2
        and x.is_contiguous()
        and x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and (dtype is None or dtype == FP8)
        and x.shape[-1] % (2 * group_size if PAIR else group_size) == 0
        and abs(eps - 1e-10) < 1e-20
    )
    if not ok:
        _stats["fallback"] += 1
        return None
    fp8_min, fp8_max = get_fp8_min_max()
    M, N = x.shape
    G = N // group_size
    x_q = out_q if out_q is not None else torch.empty((M, N), device=x.device, dtype=FP8)
    if column_major_scales:
        if tma_aligned_scales:
            tma_m = get_tma_aligned_size(M, 4)
            x_s = torch.empty_strided((M, G), (1, tma_m), device=x.device, dtype=torch.float32)
        else:
            x_s = torch.empty((G, M), device=x.device, dtype=torch.float32).permute(-1, -2)
    else:
        x_s = torch.empty((M, G), device=x.device, dtype=torch.float32)
    BLOCK_G = 16 if G >= 16 else 8
    _q_kernel[(M, triton.cdiv(G, BLOCK_G))](
        x, x_q, x_s, N, x.stride(0), x_q.stride(0), x_s.stride(0), x_s.stride(1),
        eps, float(fp8_min), float(fp8_max), GS=group_size, BLOCK_G=BLOCK_G, PAIR=PAIR, num_warps=4)
    _stats["fast"] += 1
    return x_q, x_s
