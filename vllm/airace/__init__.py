# SPDX-License-Identifier: Apache-2.0
"""Team MOE additions for the Viettel AI Race 2026 (Qwen3.8-27B-FP8 on one H200).

Everything in this package is new code written for the competition. It is wired
into vLLM v0.28.0 at the call sites listed in ``airace/docs/CHANGES.md``; every
feature has an environment switch so the stock behaviour can be restored for an
ablation without rebuilding.

Switches (default = the configuration that was benchmarked):

  Prefill / TTFT
    VLLM_FIX_FASTQUANT=1   Triton per-token-group FP8 quantiser (bitwise, ue8m0)
    VLLM_FIX_FUSEMLP=1     fused SiluAndMul + FP8 quant for the MLP down_proj input
    VLLM_FIX_FASTADD=1     text-only M-RoPE positions written on GPU; numpy H2D
    VLLM_FIX_H2D=1         small host->device copies without pinned staging
    VLLM_FIX_WARMUP=1      extra prefill warm-up lengths + top-k/top-p JIT
    VLLM_FIX_GDNCG=1       CUDA graphs for the GDN core op on prefill/mixed steps
    VLLM_FIX_PTAIL=1       prefix-cache checkpoint at the last prompt block
    VLLM_FIX_NODROP=1      keep the last prefix-cache block for the DFlash drafter
    VLLM_FIX_EMIT=1        release finished-prompt tokens before scheduling the next step
    VLLM_FIX_OFFLOAD=1     CPU KV offload connector fix for the hybrid GDN model
    VLLM_FA_D9=1           FA3 fp8 attention with pre-permuted column-major V cache
    VLLM_FIX_K2=0          DeepGEMM promotion every 2 K-blocks (needs the patched DeepGEMM build)

  Decode / TPOT
    VLLM_FP8_TO_HUMMING=1  W4A16 Humming GEMM for MLP / projections at small M
    VLLM_FIX_LMH_TARGET=1  int8 Humming lm_head for the target at small M
    VLLM_FIX_DRAFT_W4=1    int4 Humming linears inside the DFlash2 drafter
    VLLM_FIX_LMHEAD_W4=1   int4 lm_head copy for the drafter candidate top-k
    VLLM_GDN_STRIDED=1     stride-aware GDN recurrent kernel (no copies)
    VLLM_GDNMEMO2=1        memoised GDN attention metadata across KV groups
    VLLM_ASD_B=16          Approximate Speculative Decoding budget (0 = exact)
    VLLM_NGRAM_N=6         n-gram draft overlay on top of DFlash2 (0 = off)
"""

import os


def env_flag(name: str, default: bool) -> bool:
    return os.environ.get(name, "1" if default else "0") == "1"


def env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, str(default)))


def env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, str(default)))


def env_str(name: str, default: str) -> str:
    return os.environ.get(name, default)


def log(tag: str, msg: str) -> None:
    print(f"[{tag}] {msg}", flush=True)


def config_path(name: str) -> str:
    """Absolute path of a file shipped in ``vllm/airace/configs``."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs", name)


# ---- feature switches (read once at import) ---------------------------------
FASTQUANT = env_flag("VLLM_FIX_FASTQUANT", True)
FUSEMLP = env_flag("VLLM_FIX_FUSEMLP", True)
FASTADD = env_flag("VLLM_FIX_FASTADD", True)
H2D = env_flag("VLLM_FIX_H2D", True)
WARMUP = env_flag("VLLM_FIX_WARMUP", True)
GDNCG = env_flag("VLLM_FIX_GDNCG", True)
PTAIL = env_flag("VLLM_FIX_PTAIL", True)
NODROP = env_flag("VLLM_FIX_NODROP", True)
EMIT = env_flag("VLLM_FIX_EMIT", True)
OFFLOAD_FIX = env_flag("VLLM_FIX_OFFLOAD", True)
FA_D9 = env_flag("VLLM_FA_D9", True)
K2 = env_flag("VLLM_FIX_K2", False)
HUMMING = env_flag("VLLM_FP8_TO_HUMMING", True)
LMH_TARGET = env_flag("VLLM_FIX_LMH_TARGET", True)
DRAFT_W4 = env_flag("VLLM_FIX_DRAFT_W4", True)
LMHEAD_W4 = env_flag("VLLM_FIX_LMHEAD_W4", True)
GDN_STRIDED = env_flag("VLLM_GDN_STRIDED", True)
