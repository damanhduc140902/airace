#!/usr/bin/env python3
"""bitwise_check.py - on one and the SAME logical K/V set, compares FA3 output between the packed layout (transpose inside the kernel) and colmajor_perm (D9)
using the same .so (d9 supports both layouts). Expectation: BITWISE identical (same P fp8, same k order inside the wgmma, only the path V takes to smem differs).
Run inside the vllm 0.28 image with the d9 .so mounted:  python3 /w/bitwise_check.py
"""
import sys
import torch

sys.path.insert(0, "/usr/local/lib/python3.12/dist-packages")
import vllm.vllm_flash_attn.flash_attn_interface as fai  # noqa: E402
from vllm.vllm_flash_attn.flash_attn_interface import flash_attn_varlen_func  # noqa: E402


def _mc(x):
    if x is None or x.stride(-1) == 1:
        return x
    if x.dim() == 4 and x.stride(-3) == 1:
        return x
    return x.contiguous()


fai.maybe_contiguous = _mc

D, HQ, HK = 256, 24, 4
FP8 = torch.float8_e4m3fn
DEV = "cuda"


def perm_idx(N):
    d = torch.arange(D, device=DEV)
    f = (d & ~15) | ((d & 1) << 3) | ((d & 15) >> 1)
    n = torch.arange(N, device=DEV)
    g = (n & ~15) | (n & 1) | (((n >> 1) & 3) << 2) | (((n >> 3) & 1) << 1)
    return f, g


def run(ql, sl, N, seed):
    g0 = torch.Generator(device=DEV).manual_seed(seed)
    nb = (sl + N - 1) // N + 1
    q = (torch.randn(ql, HQ, D, generator=g0, device=DEV, dtype=torch.bfloat16) * 0.5).to(FP8)
    K = (torch.randn(nb, N, HK, D, generator=g0, device=DEV, dtype=torch.bfloat16) * 0.5).to(FP8)  # logical (block, token, h, d)
    V = (torch.randn(nb, N, HK, D, generator=g0, device=DEV, dtype=torch.bfloat16) * 0.5).to(FP8)
    # packed: (nb, N, HK, 2D) K | V
    kv = torch.empty(nb, N, HK, 2 * D, device=DEV, dtype=FP8)
    kv[..., :D] = K
    kv[..., D:] = V
    k_p, v_p = kv[..., :D], kv[..., D:]
    # colmajor_perm: slab HND (nb, HK, N*2D): K [N, D] then Vt_pre [D, N] with Vt_pre[f(d)][g(n)] = V[n][d]
    f, gg = perm_idx(N)
    slab = torch.empty(nb, HK, N * 2 * D, device=DEV, dtype=FP8)
    slab[:, :, : N * D] = K.permute(0, 2, 1, 3).reshape(nb, HK, N * D)
    Vt = V.permute(0, 2, 3, 1)  # (nb, HK, D, N) logical [d][n]
    Vt_pre = torch.empty(nb, HK, D, N, device=DEV, dtype=FP8)
    Vt_pre[:, :, f[:, None], gg[None, :]] = Vt  # Vt_pre[f(d)][g(n)] = V[n][d]
    slab[:, :, N * D:] = Vt_pre.reshape(nb, HK, D * N)
    k_c = slab[:, :, : N * D].view(nb, HK, N, D).permute(0, 2, 1, 3)
    v_c = slab[:, :, N * D:].view(nb, HK, D, N).permute(0, 3, 1, 2)
    assert v_c.stride(-1) == N and v_c.stride(-3) == 1
    bt = torch.arange(1, nb, device=DEV, dtype=torch.int32).view(1, -1)
    cu_q = torch.tensor([0, ql], device=DEV, dtype=torch.int32)
    seqused = torch.tensor([sl], device=DEV, dtype=torch.int32)
    desc = torch.ones(1, HK, device=DEV, dtype=torch.float32)
    outs = []
    for k, v in ((k_p, v_p), (k_c, v_c)):
        out = torch.empty(ql, HQ, D, device=DEV, dtype=torch.bfloat16)
        flash_attn_varlen_func(q=q, k=k, v=v, out=out, cu_seqlens_q=cu_q, max_seqlen_q=ql, seqused_k=seqused, max_seqlen_k=sl,
                               softmax_scale=D ** -0.5, causal=True, block_table=bt, fa_version=3,
                               q_descale=desc, k_descale=desc, v_descale=desc)
        torch.cuda.synchronize()
        outs.append(out.clone())
    a, b = outs
    same = torch.equal(a, b)
    diff = (a.float() - b.float()).abs()
    rel = (torch.linalg.vector_norm(a.float() - b.float()) / torch.linalg.vector_norm(a.float())).item()
    print("q=%5d seq=%6d N=%d: bitwise=%s  max_abs=%.3e  rel_l2=%.3e  so phan tu khac=%d/%d" % (
        ql, sl, N, same, diff.max().item(), rel, int((diff > 0).sum().item()), a.numel()))
    return same


ok = True
for ql, sl, seed in ((1, 97708, 1), (8, 97708, 2), (1568, 97708, 3), (4096, 4096, 4), (16384, 49152, 5), (777, 5000, 6)):
    ok &= run(ql, sl, 1664, seed)
print("KET LUAN: %s" % ("BITWISE GIONG NHAU" if ok else "KHAC (xem rel_l2: ~1e-3 co the do OOB/mask; ~1 la sai)"))
