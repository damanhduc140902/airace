# SPDX-License-Identifier: Apache-2.0
"""K2: DeepGEMM FP8 promotion every 2 K-blocks (accumulate 256 K in the tensor core before promoting).

The kernel change lives in DeepGEMM itself (``sm90_fp8_gemm_1d2d.cuh`` with ``kK2``, built with
``DG_X_K2=1``; the patch is in ``third_party/deepgemm-k2/``). It is only valid when the scales of two
adjacent K-blocks are equal, which is what this module guarantees on the data side:

  1. activations: the quantiser takes the amax over PAIRS of 128-groups (i.e. 1x256) and writes the same
     scale into both slots of the (M, K/128) layout. Implemented as the ``PAIR`` flag of
     ``airace/fastquant.py`` and of the fused MLP kernel, so there is one quantiser, not two.
  2. weights: after ``process_weights_after_loading`` every fp8 block-scaled linear gets its
     (N/128, K/128) scales paired: s' = max(s[2j], s[2j+1]) and the fp8 values of the block with the
     smaller scale are multiplied by the (power-of-two) ratio. Exact except for sub-normal underflow,
     which zeroes about 1e-5 of the weights.

Measured: GEMM per step 595.2 -> 589.7 ms (+0.9 %), end to end inside the run-to-run noise; the
quantization error against the bf16 GEMM is unchanged (0.03765 both ways). Off by default because it
needs a DeepGEMM built from the patched source; ``VLLM_FIX_K2=1`` turns it on.
"""

import torch

from vllm.airace import env_flag, env_int, log

K2 = env_flag("VLLM_FIX_K2", False)
MIN_K = env_int("VLLM_K2_MIN_K", 256)
_stats = {"paired_layers": 0, "paired_zeroed": 0}


def pair_layer(layer) -> int | None:
    """Pair the K-block scales of one fp8 block-scaled linear in place. Returns #weights zeroed, or None if skipped."""
    w = getattr(layer, "weight", None)
    ws = getattr(layer, "weight_scale_inv", None)
    if ws is None:
        ws = getattr(layer, "weight_scale", None)
    if w is None or ws is None or w.dtype != torch.float8_e4m3fn or w.dim() != 2 or ws.dim() != 2:
        return None
    N, K = w.shape
    if K % MIN_K != 0 or ws.shape != (N // 128, K // 128) or N % 128 != 0:
        return None
    if getattr(layer, "_k2_paired", False):
        return 0
    with torch.no_grad():
        G = K // 128
        s2 = ws.data.float().view(N // 128, G // 2, 2)
        smax = s2.amax(dim=-1, keepdim=True)
        ratio = s2 / smax                                   # <= 1 and a power of two (UE8M0 scales)
        wf = w.data.float()
        zero_before = (wf == 0).sum().item()
        rf = ratio.view(N // 128, G).repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)
        w2 = (wf * rf).to(torch.float8_e4m3fn)
        zeroed = (w2.float() == 0).sum().item() - zero_before
        w.data.copy_(w2)
        ws.data.copy_(smax.expand(-1, -1, 2).reshape(N // 128, G).to(ws.dtype))
        del wf, rf, w2
    layer._k2_paired = True
    _stats["paired_layers"] += 1
    _stats["paired_zeroed"] += zeroed
    if _stats["paired_layers"] in (1, 64, 256):
        log("k2", "paired %d layers so far (%d weights zeroed by pairing)" % (_stats["paired_layers"], _stats["paired_zeroed"]))
    return zeroed
