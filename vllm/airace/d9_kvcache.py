# SPDX-License-Identifier: Apache-2.0
"""D9: FP8 paged KV cache with V stored transposed and pre-permuted for the FA3 consumer.

The FA3 fp8 kernel's producer warp transposes V in registers before writing it to shared
memory; instruction-level ablation showed this transpose on the critical path (-19 % kernel
time when removed). D9 writes V into the KV cache exactly in the layout the consumer expects
in smem, so TMA loads it directly (V_colmajor path of FA3, repaired in
``third_party/vllm-flash-attn``) and no transpose happens at run time.

Per block (N tokens, H kv heads, D head size; the N*H*2D bytes of a block are contiguous):
    [0, N*H*D)       : K  [N][H][D]                       (token-major, D contiguous)
    [N*H*D, N*H*2D)  : Vt [H][D][N] with Vt[h][f(d)][g(p)] = V[p][h][d]
       f(d) within a group of 16: bit0->bit3, bit1->bit0, bit2->bit1, bit3->bit2
       g(p) within a group of 16: bit0 kept, bit1->bit2, bit2->bit3, bit3->bit1
Views handed to FA3: K (B,N,H,D) strides (N*H*2D, H*D, D, 1); V (B,N,H,D) strides
(N*H*2D, 1, D*N, N) -> v.stride(-1) = N != 1 -> V_colmajor. Only this module reads/writes
the layout (forward + do_kv_cache_update in the FlashAttention backend).

Applies to head_dim 256 attention layers without sliding window and fp8 KV; the DFlash2
drafter (head_dim 128, local attention) keeps the stock layout. Block size must be a
multiple of 128 (block 1664 = 13 x 128 -> ``--block-size 128``).
"""

import torch

from vllm.airace import log
from vllm.triton_utils import tl, triton

FP8 = torch.float8_e4m3fn
_announced = [False]


@triton.jit
def _perm_f(d):
    return (d & ~15) | ((d & 1) << 3) | ((d & 15) >> 1)


@triton.jit
def _perm_g(n):
    return (n & ~15) | (n & 1) | (((n >> 1) & 3) << 2) | (((n >> 3) & 1) << 1)


@triton.jit
def _d9_write_kernel(k_ptr, v_ptr, cache_ptr, slot_ptr, k_scale_ptr, v_scale_ptr, num_tokens, blk_stride,
                     k_stride_tok, k_stride_head, v_stride_tok, v_stride_head,
                     N: tl.constexpr, H: tl.constexpr, D: tl.constexpr, BLOCK_T: tl.constexpr):
    pid_t = tl.program_id(0)
    h = tl.program_id(1)
    t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    tmask = t < num_tokens
    slot = tl.load(slot_ptr + t, mask=tmask, other=-1)
    valid = slot >= 0
    b = slot // N
    p = slot - b * N
    d = tl.arange(0, D)
    k_scale = tl.load(k_scale_ptr)
    v_scale = tl.load(v_scale_ptr)
    m2 = valid[:, None] & (d[None, :] < D)
    k = tl.load(k_ptr + t[:, None] * k_stride_tok + h * k_stride_head + d[None, :], mask=m2, other=0.0)
    v = tl.load(v_ptr + t[:, None] * v_stride_tok + h * v_stride_head + d[None, :], mask=m2, other=0.0)
    k8 = (k.to(tl.float32) / k_scale).to(tl.float8e4nv)
    v8 = (v.to(tl.float32) / v_scale).to(tl.float8e4nv)
    blk = b.to(tl.int64) * blk_stride
    koff = blk[:, None] + (p[:, None] * H + h) * D + d[None, :]
    tl.store(cache_ptr + koff, k8, mask=m2)
    voff = blk[:, None] + N * H * D + h * (D * N) + _perm_f(d)[None, :] * N + _perm_g(p)[:, None]
    tl.store(cache_ptr + voff, v8, mask=m2)


def _check_block(kv_cache):
    B, H, N, D2 = kv_cache.shape
    blk = kv_cache[0]
    ok = kv_cache.stride(0) >= N * H * D2 and (blk.is_contiguous() or blk.permute(1, 0, 2).is_contiguous())
    assert ok, ("D9: block is not contiguous", kv_cache.shape, kv_cache.stride())


def d9_write(key, value, kv_cache, slot_mapping, kv_cache_dtype, k_scale, v_scale) -> None:
    """Replaces reshape_and_cache_flash. key/value (T_pad, H, D) bf16; kv_cache (B, H, N, 2D) fp8; slot_mapping (T,)."""
    assert kv_cache_dtype.startswith("fp8"), kv_cache_dtype
    B, H, N, D2 = kv_cache.shape
    D = D2 // 2
    _check_block(kv_cache)
    flat = torch.as_strided(kv_cache, (B, N * H * D2), (kv_cache.stride(0), 1)).view(FP8)
    T = slot_mapping.numel()
    if T == 0:
        return
    BLOCK_T = 16
    _d9_write_kernel[(triton.cdiv(T, BLOCK_T), H)](
        key, value, flat, slot_mapping, k_scale, v_scale, T, kv_cache.stride(0),
        key.stride(0), key.stride(1), value.stride(0), value.stride(1), N=N, H=H, D=D, BLOCK_T=BLOCK_T, num_warps=4)


def d9_views(kv_cache, head_size):
    """(B, H, N, 2D) -> (K view (B,N,H,D) D-contiguous, V view (B,N,H,D) column-major pre-permuted)."""
    B, H, N, D2 = kv_cache.shape
    D = D2 // 2
    assert D == head_size
    _check_block(kv_cache)
    assert N % 128 == 0, "D9 needs block_size %% 128 == 0 (attention block %d); use --block-size 128" % N
    flat = torch.as_strided(kv_cache, (B, N * H * D2), (kv_cache.stride(0), 1))
    k = flat[:, : N * H * D].view(B, N, H, D)
    v = flat[:, N * H * D:].view(B, H, D, N).permute(0, 3, 1, 2)
    if not _announced[0]:
        _announced[0] = True
        log("d9", "FA3 fp8 attention with pre-permuted column-major V cache (block %d, %d kv heads, head %d)" % (N, H, D))
    return k, v


def d9_use(impl) -> bool:
    """Only head_dim 256 attention without sliding window and with an fp8 KV cache (the target model's layers)."""
    return (getattr(impl, "head_size", 0) == 256
            and tuple(getattr(impl, "sliding_window", (-1, -1))) == (-1, -1)
            and str(getattr(impl, "kv_cache_dtype", "")).startswith("fp8"))


def patch_flash_attn_interface() -> None:
    """Let a column-major V reach the FA3 kernel.

    ``flash_attn_interface.maybe_contiguous`` copies any tensor whose last dimension is not contiguous,
    which would turn our pre-permuted V back into a row-major tensor (a 100 MB gather per call) and the
    kernel would never take the V_colmajor path. A V that is contiguous along the sequence dimension is
    exactly what the kernel wants, so it is passed through.

    The vendored fork in ``third_party/vllm-flash-attn`` already contains this change, so a from-source
    build needs nothing; this call makes the overlay image (which keeps the wheel's Python wrapper)
    behave identically. Idempotent.
    """
    import vllm.vllm_flash_attn.flash_attn_interface as fai

    if getattr(fai.maybe_contiguous, "_airace", False):
        return

    def maybe_contiguous(x):
        if x is None or x.stride(-1) == 1:
            return x
        if x.dim() == 4 and x.stride(-3) == 1:   # (B, N, H, D) with the token dim contiguous = our V
            return x
        return x.contiguous()

    maybe_contiguous._airace = True
    fai.maybe_contiguous = maybe_contiguous
    log("d9", "flash_attn_interface.maybe_contiguous patched: column-major V reaches the kernel")
