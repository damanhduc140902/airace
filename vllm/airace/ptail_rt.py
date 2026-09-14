# SPDX-License-Identifier: Apache-2.0
"""ptail: state shared between the scheduler side (``ptail.py``), the model runner hooks and the GDN
core op (``qwen_gdn_linear_attn.py`` / ``gdn_cudagraph.py``) - all in the same process (uniproc executor).

STEP : current step, set by the runner hook before the forward:
    "tails": {batch_row: (t_local, cows)}   t_local = tokens from the chunk start to the checkpoint T
                                             (multiple of 64); cows = [block_id per KV group] (None for
                                             attention groups)
    "fulfilled": {req_id: bool}             written by the GDN core (checkpoint written this step or not)
    "seq": int                              step sequence number
LAYER_GROUP : {layer_prefix: kv_cache_group_id}, filled once by the runner hook.
DONE : {step_seq: {req_id: fulfilled}} read by the scheduler when publishing.
"""

from vllm.airace import env_flag, env_int, env_str

STEP = {"tails": {}, "row_req": {}, "fulfilled": {}, "seq": 0, "layers_done": 0}
LAYER_GROUP: dict = {}
STAT = {"ck_feature": 0, "ck_split": 0, "ck_graph": 0, "ck_skip_cp": 0, "ck_skip_big": 0, "ck_skip_other": 0,
        "check_ok": 0, "check_bad": 0, "check_bad_state": 0, "steps_tail": 0}

CKPT_MAX = env_int("VLLM_PTAIL_CKPT_MAX", 64)          # max fp32 checkpoints per launch (shared buffer)
CP_MODE = env_str("VLLM_PTAIL_CP_MODE", "noncp")       # eager single long sequence: "noncp" (force non-CP + checkpoint) | "skip"
CHECK = env_flag("VLLM_PTAIL_CHECK", False)             # in-situ bitwise comparison (syncs the GPU)
CHUNK = 64
CP_MIN = env_int("VLLM_FIX_GDNCG_EAGER_CP_MIN", 6000)   # CP threshold of the eager FlashInfer path
DONE: dict = {}
CUR_SO = None
_CKPT_BUF = None


def log(m: str) -> None:
    print("[ptail-rt] " + m, flush=True)


def ckpt_buf(total, shape, device):
    """fp32 buffer [CKPT_MAX, *shape] shared by all layers (allocated once); returns a view [:total]."""
    global _CKPT_BUF
    import torch
    if _CKPT_BUF is None or tuple(_CKPT_BUF.shape[1:]) != tuple(shape):
        _CKPT_BUF = torch.empty((CKPT_MAX, *shape), dtype=torch.float32, device=device)
        log("checkpoint buffer %s (%.0f MiB)" % (tuple(_CKPT_BUF.shape), _CKPT_BUF.numel() * 4 / 2**20))
    return _CKPT_BUF[:total]


_JIT_DONE = False


def jit_warm(hk, hv, k, v, device):
    """Compile the FlashInfer chunk_gated_delta_rule non-CP + state_checkpoints variant ahead of serving."""
    global _JIT_DONE
    if _JIT_DONE:
        return
    _JIT_DONE = True
    try:
        import time
        import torch
        from flashinfer.gdn_prefill import chunk_gated_delta_rule as fi
        t0 = time.perf_counter()
        for n_seq, L in ((1, 320), (2, 640)):
            q = torch.randn(L, hk, k, device=device, dtype=torch.bfloat16)
            kk = torch.randn(L, hk, k, device=device, dtype=torch.bfloat16)
            vv = torch.randn(L, hv, v, device=device, dtype=torch.bfloat16)
            g = torch.rand(L, hv, device=device, dtype=torch.float32)
            beta = torch.rand(L, hv, device=device, dtype=torch.float32)
            bounds = [0] + [L // n_seq * i for i in range(1, n_seq)] + [L]
            cu = torch.tensor(bounds, device=device, dtype=torch.int32)
            counts = [(int(cu[i + 1]) - int(cu[i])) // 64 for i in range(n_seq)]
            starts = [0]
            for c in counts:
                starts.append(starts[-1] + c)
            ck = torch.empty((max(starts[-1], 1), hv, k, v), device=device, dtype=torch.float32)
            h0 = torch.zeros(n_seq, hv, k, v, device=device, dtype=torch.float32)
            fi(q=q, k=kk, v=vv, g=g, beta=beta, initial_state=h0, output_final_state=True, cu_seqlens=cu, use_cp=False,
               checkpoint_every_n_tokens=64, state_checkpoints=ck,
               checkpoint_cu_starts=torch.tensor(starts, device=device, dtype=torch.int64))
        torch.cuda.synchronize()
        log("JIT warm of the FlashInfer checkpoint variant: %.1f s" % (time.perf_counter() - t0))
    except Exception as e:  # noqa: BLE001
        log("JIT warm failed: %r" % (e,))


def new_step(seq, tails, row_req):
    STEP["seq"] = seq
    STEP["tails"] = tails
    STEP["row_req"] = row_req
    STEP["fulfilled"] = {}
    STEP["layers_done"] = 0
    if tails:
        STAT["steps_tail"] += 1


def stats():
    return " ".join("%s=%d" % kv for kv in STAT.items())
