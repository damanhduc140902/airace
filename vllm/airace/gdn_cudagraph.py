# SPDX-License-Identifier: Apache-2.0
"""CUDA graphs for the GDN core op (``qwen_gdn_attention_core``) on prefill / mixed steps ("gdncg").

vLLM only captures graphs for pure decode steps; the 48 gated-delta-net layers ran eagerly on every
prefill and mixed step (~30 launches per layer, CPU-bound at 50-70 ms per warm step). We normalise
the layout INSIDE the op so the whole operator can be captured per (layer, token bucket):

  * spec decode rows : padded to D_MAX requests (dummy zero-length requests, state NULL_BLOCK_ID,
                       num_accepted 1 - like vLLM's own decode-graph padding)
  * non-spec rows    : every request (prefill chunk, or decode folded into the prefill batch) is one
                       sequence of the chunk kernel, padded to R_MAX sequences; tokens padded to the
                       bucket P_PAD; padding rows belong to one dummy sequence whose state goes to a
                       scratch slot (the last block of the KV pool, withdrawn from the allocator)
  * conv1d varlen    : static grid P_PAD/8 + R_MAX, static batch_ptr / token_chunk_offset_ptr
  * inputs are gathered EAGERLY into static buffers (real sizes) and outputs scattered eagerly, so
    the graph body only touches static buffers. One graph per (layer prefix, P_PAD).
Capture happens only during warm-up (``set_capture(True)`` from ``warmup_kernels``); a bucket without a
graph falls back to the eager path while serving. Output verified identical to eager.

ptail integration: a request whose prompt checkpoint T falls inside this chunk is split into two chunk
sequences inside the graph ([start,T) + [T,end)); after replay the fp32 state at T is written to the
checkpoint slot and the tail is recomputed eagerly from it (bitwise with the unsplit run).

Env: VLLM_FIX_GDNCG=1, VLLM_FIX_GDNCG_BUCKETS (64..1024 step 64, 1152..2048 step 128), VLLM_FIX_GDNCG_DMAX
(12), VLLM_FIX_GDNCG_RMAX (4), VLLM_FIX_GDNCG_MINFREE_MB (768), VLLM_FIX_GDNCG_REPORT_S (120),
VLLM_FIX_GDNCG_CP (0), VLLM_FIX_GDNCG_EAGER_CP_MIN (6000).
"""

import time
import types

import torch

from vllm.airace import env_flag, env_float, env_int, env_str, log as _alog
from vllm.airace import ptail_rt as RT

_DEF_BUCKETS = ",".join(str(x) for x in list(range(64, 1025, 64)) + list(range(1152, 2049, 128)))
BUCKETS = sorted(int(x) for x in env_str("VLLM_FIX_GDNCG_BUCKETS", _DEF_BUCKETS).split(",") if x.strip())
D_MAX = env_int("VLLM_FIX_GDNCG_DMAX", 12)
R_MAX = env_int("VLLM_FIX_GDNCG_RMAX", 4)
RC = R_MAX + 2           # max sequences for the chunk kernel (R_MAX + one split tail + dummy)
_SPLIT = None            # ptail split plan of the current step
MINFREE = env_int("VLLM_FIX_GDNCG_MINFREE_MB", 768) * 2**20
REPORT_EVERY = env_float("VLLM_FIX_GDNCG_REPORT_S", 120.0)
USE_CP = env_flag("VLLM_FIX_GDNCG_CP", False)          # chunk kernel inside the graph: non-CP is faster for P<=4096
CP_MIN_TOKENS = env_int("VLLM_FIX_GDNCG_EAGER_CP_MIN", 6000)  # eager path: CP only for one sequence longer than this
P_MAX = BUCKETS[-1]

CAPTURE = False          # set by warmup_kernels around the extra warm-up steps
_S = None                # static buffers (shared by all layers; layers run sequentially)
_graphs: dict = {}       # (prefix, P_PAD) -> CUDAGraph
_pool = None
_side = None
_stat = {"replay": 0, "eager": 0, "capture": 0, "skip_mem": 0, "reasons": {}, "bucket": {}, "S": {}, "R": {}}
_last_report = [0.0]
_staged_shared = None
_DEBUG = env_flag("VLLM_FIX_GDNCG_DEBUG", False)
_dbg = [0]
_last_gk = None
_KQ = None
SCRATCH = None           # scratch state slot for the dummy sequence (last block of the pool)
_scratch_ok = False      # the scheduler confirmed the withdrawal of the scratch block

from vllm.v1.attention.backends.utils import NULL_BLOCK_ID, PAD_SLOT_ID  # noqa: E402


def _log(msg):
    _alog("gdncg", msg)


def set_capture(flag: bool) -> None:
    global CAPTURE
    CAPTURE = flag


def eager_use_cp(n_seq: int, num_tokens: int):
    """Eager FlashInfer chunk kernel: CP only for a single sequence longer than CP_MIN_TOKENS (None = no rule)."""
    if CP_MIN_TOKENS <= 0:
        return None
    return bool(n_seq == 1 and num_tokens > CP_MIN_TOKENS)


def _bucket(p):
    for b in BUCKETS:
        if p <= b:
            return b
    return None


class _Static:
    def __init__(self, dev, qkv, hv, v, kq, hk=16, kd=128):
        bf, i32 = torch.bfloat16, torch.int32
        DS = D_MAX * kq
        self.ck_tidx = torch.zeros(RC * 64, dtype=torch.int64, device=dev)
        self.q_tail = self.k_tail = self.v_tail = self.g_tail = self.b_tail = None
        self.xs = torch.zeros(DS, qkv, device=dev, dtype=bf)
        self.as_ = torch.zeros(DS, hv, device=dev, dtype=bf)
        self.bs = torch.zeros(DS, hv, device=dev, dtype=bf)
        self.xn = torch.zeros(P_MAX, qkv, device=dev, dtype=bf)
        self.an = torch.zeros(P_MAX, hv, device=dev, dtype=bf)
        self.bn = torch.zeros(P_MAX, hv, device=dev, dtype=bf)
        self.os = torch.zeros(1, DS, hv, v, device=dev, dtype=bf)
        self.on = torch.zeros(P_MAX, hv, v, device=dev, dtype=bf)
        self.spec_qsl = torch.zeros(D_MAX + 1, dtype=i32, device=dev)
        self.spec_state = torch.full((D_MAX, kq), NULL_BLOCK_ID, dtype=i32, device=dev)
        self.nacc = torch.ones(D_MAX, dtype=i32, device=dev)
        self.ns_qsl = torch.zeros(R_MAX + 1, dtype=i32, device=dev)
        self.ns_state = torch.full((R_MAX,), NULL_BLOCK_ID, dtype=i32, device=dev)
        self.his = torch.zeros(R_MAX, dtype=torch.bool, device=dev)
        self.ck_qsl = torch.zeros(RC + 1, dtype=i32, device=dev)
        self.ck_state = torch.full((RC,), NULL_BLOCK_ID, dtype=i32, device=dev)
        self.ck_his = torch.zeros(RC, dtype=torch.bool, device=dev)
        TOT = P_MAX // 8 + R_MAX
        self.batch_ptr = torch.full((TOT,), PAD_SLOT_ID, dtype=i32, device=dev)
        self.tco = torch.full((TOT,), PAD_SLOT_ID, dtype=i32, device=dev)
        self.arange = torch.arange(P_MAX + DS, dtype=torch.int64, device=dev)
        self.arange32 = torch.arange(P_MAX + DS, dtype=i32, device=dev)
        self.fin = None
        self.md = {b: types.SimpleNamespace(
            nums_dict={8: {"tot": b // 8 + R_MAX, "mlist": None, "mlist_len": 0, "offsetlist": None,
                           "batch_ptr": self.batch_ptr, "token_chunk_offset_ptr": self.tco}},
            batch_ptr=self.batch_ptr, token_chunk_offset_ptr=self.tco) for b in BUCKETS}
        self.bytes = sum(t.numel() * t.element_size() for t in (self.xs, self.as_, self.bs, self.xn, self.an, self.bn, self.os, self.on))


def _ptail_num_tails(md):
    tails = RT.STEP["tails"]
    if not tails:
        return 0
    rows = getattr(md, "nonspec_rows", None)
    if not rows or getattr(md, "non_spec_query_start_loc_cpu", None) is None:
        return -1
    return sum(1 for r in rows if r in tails)


def _plan(md, kq):
    if md.num_prefills <= 0:
        return None, "no_prefill"
    spec = md.spec_sequence_masks is not None
    if spec:
        S = md.num_spec_decodes
        R = md.num_prefills
        P = md.num_prefill_tokens
        if md.num_decodes != 0:
            return None, "decodes_unfolded"
        if md.spec_token_indx is None or md.non_spec_token_indx is None:
            return None, "no_token_idx"
        if md.spec_token_indx.numel() > D_MAX * kq or md.non_spec_token_indx.numel() != P:
            return None, "token_idx_size"
    else:
        S = 0
        R = md.num_prefills + md.num_decodes
        P = md.num_prefill_tokens + md.num_decode_tokens
        if P != md.num_actual_tokens:
            return None, "P!=actual"
    if S > D_MAX:
        return None, "S>D_MAX"
    if P > P_MAX:
        return None, "P>P_MAX"
    bkt = _bucket(P)
    if R + (1 if P < bkt else 0) > R_MAX:
        return None, "R>R_MAX"
    n_tail = _ptail_num_tails(md)
    if n_tail < 0:
        return None, "ptail_meta"
    if n_tail and R + n_tail + (1 if P < bkt else 0) > RC:
        return None, "ptail_tail_RC"
    qsl = md.non_spec_query_start_loc
    if qsl is None or qsl.numel() != R + 1 or md.non_spec_state_indices_tensor is None \
            or md.non_spec_state_indices_tensor.numel() != R or md.has_initial_state is None \
            or md.has_initial_state.numel() != R or md.nums_dict is None:
        return None, "meta_shape"
    return (S, R, P, bkt), None


def _ptail_split_plan(md, R, P, b):
    tails_rt = RT.STEP["tails"]
    rows = getattr(md, "nonspec_rows", None) or []
    qsl_cpu = getattr(md, "non_spec_query_start_loc_cpu", None)
    idx, is_main, qsl_list, tails = [], [], [0], []
    for i in range(R):
        start = int(qsl_cpu[i]) if qsl_cpu is not None else None
        end = int(qsl_cpu[i + 1]) if qsl_cpu is not None else None
        t = tails_rt.get(rows[i]) if (tails_rt and i < len(rows)) else None
        if t is not None and start is not None and 0 < t[0] < end - start:
            T_row = start + t[0]
            im = len(idx)
            idx.append(i); is_main.append(True); qsl_list.append(T_row)
            k = len(idx)
            idx.append(i); is_main.append(False); qsl_list.append(end)
            tails.append((i, im, T_row, end, rows[i], k))
        else:
            idx.append(i); is_main.append(True)
            qsl_list.append(end if end is not None else 0)
    if qsl_cpu is None:
        return dict(idx=list(range(R)), is_main=[True] * R, qsl=None, tails=[])
    return dict(idx=idx, is_main=is_main, qsl=qsl_list, tails=tails)


def _stage_shared(md, S, R, P, b):
    s = _S
    if S > 0:
        s.spec_qsl[: S + 1].copy_(md.spec_query_start_loc[: S + 1])
        s.spec_qsl[S + 1:].copy_(md.spec_query_start_loc[S].expand(D_MAX - S))
        s.nacc.fill_(1)
        s.nacc[:S].copy_(md.num_accepted_tokens[:S])
    else:
        s.spec_qsl.zero_()
        s.nacc.fill_(1)
    qsl = md.non_spec_query_start_loc
    s.ns_qsl[: R + 1].copy_(qsl)
    s.his.fill_(False)
    s.his[:R].copy_(md.has_initial_state)
    ml = md.nums_dict[8]["mlist_len"]
    s.batch_ptr.fill_(PAD_SLOT_ID)
    s.batch_ptr[:ml].copy_(md.batch_ptr[:ml])
    s.tco.fill_(PAD_SLOT_ID)
    s.tco[:ml].copy_(md.token_chunk_offset_ptr[:ml])
    if P < b:
        s.ns_qsl[R + 1:].fill_(b)
        n_d = -(-(b - P) // 8)
        s.batch_ptr[ml:ml + n_d].fill_(R)
        s.tco[ml:ml + n_d].copy_(s.arange32[:n_d])
    else:
        s.ns_qsl[R + 1:].copy_(qsl[R].expand(R_MAX - R))
    global _SPLIT
    _SPLIT = _ptail_split_plan(md, R, P, b)
    idx = torch.tensor(_SPLIT["idx"], dtype=torch.int64).to(qsl.device, non_blocking=True)
    Rk = len(_SPLIT["idx"])
    if _SPLIT["qsl"] is None:
        s.ck_qsl[: Rk + 1].copy_(qsl[: R + 1])
    else:
        s.ck_qsl[: Rk + 1].copy_(torch.tensor(_SPLIT["qsl"], dtype=torch.int32).to(qsl.device, non_blocking=True))
    his_k = md.has_initial_state.index_select(0, idx)
    if _SPLIT["tails"]:
        his_k = his_k & torch.tensor(_SPLIT["is_main"], dtype=torch.bool).to(qsl.device, non_blocking=True)
    s.ck_his.fill_(False)
    s.ck_his[:Rk].copy_(his_k)
    if P < b:
        s.ck_qsl[Rk + 1:].fill_(b)
    else:
        s.ck_qsl[Rk + 1:].copy_(qsl[R].expand(RC - Rk))
    _SPLIT["idx_gpu"] = idx
    tidx = [0] * (RC * 64)
    for (_i, _im, _tr, _lr, _row, _k) in _SPLIT["tails"]:
        for j in range(min(_lr - _tr, 64)):
            tidx[_k * 64 + j] = _tr + j
    s.ck_tidx.copy_(torch.tensor(tidx, dtype=torch.int64).to(qsl.device, non_blocking=True))


def _stage_group(md, S, R, has_dummy):
    s = _S
    s.spec_state.fill_(NULL_BLOCK_ID)
    if S > 0:
        s.spec_state[:S].copy_(md.spec_state_indices_tensor[:S])
    s.ns_state.fill_(NULL_BLOCK_ID)
    s.ns_state[:R].copy_(md.non_spec_state_indices_tensor)
    if has_dummy:
        # conv1d skips sequences with cache idx NULL_BLOCK_ID -> the dummy needs a real slot.
        # fill_ instead of `t[R] = int` (a Python scalar store is a synchronous H2D copy per layer).
        s.ns_state[R:R + 1].fill_(SCRATCH)
    Rk = len(_SPLIT["idx"])
    s.ck_state.fill_(NULL_BLOCK_ID)
    s.ck_state[:Rk].copy_(md.non_spec_state_indices_tensor.index_select(0, _SPLIT["idx_gpu"]))
    if _SPLIT["tails"]:
        for (_i, _im, _tr, _lr, _row, _k) in _SPLIT["tails"]:
            s.ck_state[_k:_k + 1].fill_(SCRATCH)
    if has_dummy:
        s.ck_state[Rk:Rk + 1].fill_(SCRATCH)


def _canon_body(layer, b, fi_chunk, conv_fn, conv_update, post_conv, gating):
    """Graph body: reads/writes static buffers only; shapes depend on (D_MAX, R_MAX, b)."""
    s = _S
    conv_state = layer.kv_cache[0]
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
    if not is_conv_state_dim_first():
        conv_state = conv_state.transpose(-1, -2)
    ssm_state = layer.kv_cache[1]
    w = layer.conv1d.weight.view(layer.conv1d.weight.size(0), layer.conv1d.weight.size(2))
    xn, a_n, b_n = s.xn[:b], s.an[:b], s.bn[:b]
    xs = conv_update(s.xs, conv_state, w, layer.conv1d.bias, layer.activation,
                     conv_state_indices=s.spec_state[:, 0], num_accepted_tokens=s.nacc,
                     query_start_loc=s.spec_qsl, max_query_len=_KQ, validate_data=False)
    q, k, v = layer.rearrange_mixed_qkv(xs)
    o_s, _ = gating(A_log=layer.A_log, a=s.as_, b=s.bs, dt_bias=layer.dt_bias, q=q, k=k, v=v,
                    initial_state=ssm_state, inplace_final_state=True, cu_seqlens=s.spec_qsl,
                    ssm_state_indices=s.spec_state, num_accepted_tokens=s.nacc, use_qk_l2norm_in_kernel=True)
    xn = conv_fn(xn.transpose(0, 1), w, layer.conv1d.bias, activation=layer.activation, conv_states=conv_state,
                 has_initial_state=s.his, cache_indices=s.ns_state, query_start_loc=s.ns_qsl,
                 metadata=s.md[b]).transpose(0, 1)
    q, k, v, g, beta = post_conv(conv_output=xn, a=a_n, b=b_n, A_log=layer.A_log, dt_bias=layer.dt_bias,
                                 num_k_heads=layer.num_k_heads // layer.tp_size, head_k_dim=layer.head_k_dim,
                                 head_v_dim=layer.head_v_dim, apply_l2norm=True, output_g_exp=False)
    if s.fin is None:
        s.fin = torch.zeros(RC, *ssm_state.shape[1:], dtype=torch.float32, device=ssm_state.device)
    init = ssm_state[s.ck_state]
    init.masked_fill_((~s.ck_his).view(-1, 1, 1, 1), 0)
    o, fin = fi_chunk(q=q, k=k, v=v, g=torch.exp(g.float()), beta=beta.float(), initial_state=init.float(),
                      output_final_state=True, cu_seqlens=s.ck_qsl, use_cp=USE_CP, output_state=s.fin)
    ssm_state[s.ck_state] = fin.to(ssm_state.dtype)
    s.os.copy_(o_s)
    s.on[:b].copy_(o)
    if s.q_tail is None or s.g_tail.dtype != g.dtype or s.b_tail.dtype != beta.dtype:
        mk = lambda t: torch.zeros(RC * 64, *t.shape[1:], device=t.device, dtype=t.dtype)  # noqa: E731
        s.q_tail, s.k_tail, s.v_tail, s.g_tail, s.b_tail = mk(q), mk(k), mk(v), mk(g), mk(beta)
    torch.index_select(q, 0, s.ck_tidx, out=s.q_tail)
    torch.index_select(k, 0, s.ck_tidx, out=s.k_tail)
    torch.index_select(v, 0, s.ck_tidx, out=s.v_tail)
    torch.index_select(g, 0, s.ck_tidx, out=s.g_tail)
    torch.index_select(beta, 0, s.ck_tidx, out=s.b_tail)


# ---------------------------------------------------------------- scratch block (scheduler side)
def reserve_scratch_block(vllm_config, kv_cache_config) -> None:
    """Withdraw the last block of the KV pool from the allocator (called in Scheduler.__init__ before the
    BlockPool is created, after the worker allocated the tensors). Block id num_blocks-1 is never handed out."""
    global SCRATCH, _scratch_ok
    try:
        orig_blocks = int(vllm_config.cache_config.num_gpu_blocks)
        assert kv_cache_config is None or int(kv_cache_config.num_blocks) == orig_blocks, (kv_cache_config.num_blocks, orig_blocks)
        vllm_config.cache_config.num_gpu_blocks = orig_blocks - 1
        if kv_cache_config is not None:
            kv_cache_config.num_blocks = orig_blocks - 1
        _S_orig[0] = orig_blocks
    except Exception as e:  # noqa: BLE001
        _log("cannot withdraw the scratch block (%r) -> graph path disabled" % (e,))
        _S_orig[0] = None


_S_orig = [None]


def confirm_scratch(block_pool) -> None:
    global SCRATCH, _scratch_ok
    orig_blocks = _S_orig[0]
    n = None
    try:
        n = int(getattr(block_pool, "num_gpu_blocks", None) or len(block_pool.blocks))
    except Exception as e:  # noqa: BLE001
        _log("cannot read the block pool (%r)" % (e,))
    if orig_blocks is not None and n == orig_blocks - 1 and (SCRATCH is None or SCRATCH == orig_blocks - 1):
        SCRATCH = orig_blocks - 1
        _scratch_ok = True
        _log("block pool = %d blocks (id 0..%d); scratch slot %d outside the pool: OK" % (n, n - 1, SCRATCH))
    else:
        _log("WARNING: block_pool=%s orig=%s SCRATCH=%s -> graph path disabled (eager everywhere)" % (n, orig_blocks, SCRATCH))
        SCRATCH = None
        _scratch_ok = False


def _ptail_after_replay(layer, md, fi_chunk):
    """After replay: (a) checkpoint = fp32 state at the end of the main part -> bf16 into the cow slot + conv state;
    (b) recompute the tail [T_row, L_row) eagerly from that state and write back the request's output/state."""
    s = _S
    conv_state = layer.kv_cache[0]
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
    if not is_conv_state_dim_first():
        conv_state = conv_state.transpose(-1, -2)
    ssm_state = layer.kv_cache[1]
    g_id = RT.LAYER_GROUP.get(layer.prefix)
    w1 = layer.conv1d.weight.size(2) - 1
    for (i, im, T_row, L_row, row, k) in _SPLIT["tails"]:
        n = L_row - T_row
        a0 = k * 64
        fin_main = s.fin[im]
        cu2 = torch.tensor([0, n], dtype=torch.int32).to(ssm_state.device, non_blocking=True)
        o2, fin2 = fi_chunk(q=s.q_tail[a0:a0 + n], k=s.k_tail[a0:a0 + n], v=s.v_tail[a0:a0 + n],
                            g=torch.exp(s.g_tail[a0:a0 + n]), beta=s.b_tail[a0:a0 + n].float(),
                            initial_state=fin_main.unsqueeze(0).contiguous(), output_final_state=True, cu_seqlens=cu2, use_cp=False)
        s.on[T_row:L_row].copy_(o2)
        st_idx = md.non_spec_state_indices_tensor[i:i + 1]
        ssm_state.index_copy_(0, st_idx.long(), fin2.to(ssm_state.dtype))
        t = RT.STEP["tails"].get(row)
        slot = t[1][g_id] if (t is not None and g_id is not None and g_id < len(t[1])) else None
        if slot is not None:
            ssm_state[slot] = fin_main.to(ssm_state.dtype)
            conv_state[slot, :, :w1].copy_(s.xn[T_row - w1:T_row].transpose(0, 1))
            RT.STEP["fulfilled"][RT.STEP["row_req"].get(row)] = True
    RT.STAT["ck_graph"] += 1


def forward_core(layer, mixed_qkv, b, a, core_attn_out, eager) -> None:
    """Graph-or-eager GDN core. ``eager`` is the layer's original ``_forward_core``."""
    global _S, _KQ, _staged_shared, _last_gk, _pool, _side, SCRATCH
    from flashinfer.gdn_prefill import chunk_gated_delta_rule as fi_chunk
    from vllm.forward_context import get_forward_context
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn, causal_conv1d_update
    from vllm.third_party.flash_linear_attention.ops.fused_gdn_prefill_post_conv import fused_post_conv_prep
    from vllm.third_party.flash_linear_attention.ops.fused_sigmoid_gating import fused_sigmoid_gating_delta_rule_update
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadataBuilder as _GDNB

    raw = get_forward_context().attn_metadata
    if raw is None or not isinstance(raw, dict):
        return eager(mixed_qkv, b, a, core_attn_out)
    md = raw.get(layer.prefix)
    if md is None or md.num_prefills <= 0:
        return eager(mixed_qkv, b, a, core_attn_out)
    if _S is None:
        _KQ = int(getattr(layer, "num_spec", 0)) + 1
        _S = _Static(mixed_qkv.device, mixed_qkv.shape[1], b.shape[1], core_attn_out.shape[2], _KQ,
                     hk=layer.num_k_heads // layer.tp_size, kd=layer.head_k_dim)
        _pool = torch.cuda.graph_pool_handle()
        _side = torch.cuda.Stream()
        _log("static buffers: qkv=%d hv=%d v=%d KQ=%d P_MAX=%d D_MAX=%d R_MAX=%d (%.0f MiB, %d buckets)" % (
            mixed_qkv.shape[1], b.shape[1], core_attn_out.shape[2], _KQ, P_MAX, D_MAX, R_MAX, _S.bytes / 2**20, len(BUCKETS)))
    if SCRATCH is None and not _scratch_ok and CAPTURE:
        SCRATCH = int(layer.kv_cache[0].shape[0]) - 1   # provisional during warm-up; the scheduler confirms later
        _log("provisional scratch slot = %d (state tensor has %d slots)" % (SCRATCH, layer.kv_cache[0].shape[0]))
    if SCRATCH is None or SCRATCH >= layer.kv_cache[0].shape[0] or (not CAPTURE and not _scratch_ok):
        _stat["eager"] += 1
        _stat["reasons"]["no_scratch"] = _stat["reasons"].get("no_scratch", 0) + 1
        return eager(mixed_qkv, b, a, core_attn_out)
    plan, why = _plan(md, _KQ)
    if plan is None:
        _stat["eager"] += 1
        _stat["reasons"][why] = _stat["reasons"].get(why, 0) + 1
        return eager(mixed_qkv, b, a, core_attn_out)
    S, R, P, bkt = plan
    key = (layer.prefix, bkt)
    g = _graphs.get(key)
    if g is None and not CAPTURE:
        _stat["eager"] += 1
        _stat["reasons"]["no_graph_%d" % bkt] = _stat["reasons"].get("no_graph_%d" % bkt, 0) + 1
        return eager(mixed_qkv, b, a, core_attn_out)
    # staging: shared metadata once per step (keyed on the builder's step counter), state indices once per KV group
    _seq = getattr(_GDNB, "_step_seq", 0)
    sk = ((_seq, S, R, P) if _seq > 0 else (id(md.non_spec_query_start_loc), id(md.has_initial_state), id(md.nums_dict), S, R, P))
    if _DEBUG and _dbg[0] < 80:
        _dbg[0] += 1
        t = md.non_spec_state_indices_tensor
        _log("dbg %d %s S=%d R=%d P=%d bkt=%d shared_hit=%s ns_state=%s/%s his=%s qsl=%s" % (
            _dbg[0], layer.prefix, S, R, P, bkt, sk == _staged_shared,
            None if t is None else t.device, None if t is None else tuple(t.shape),
            None if md.has_initial_state is None else md.has_initial_state.device,
            None if md.non_spec_query_start_loc is None else md.non_spec_query_start_loc.device))
    if sk != _staged_shared:
        _stage_shared(md, S, R, P, bkt)
        _staged_shared = sk
        _last_gk = None
    gk = (id(md.non_spec_state_indices_tensor), id(md.spec_state_indices_tensor))
    if gk != _last_gk:
        _stage_group(md, S, R, P < bkt)
        _last_gk = gk
    s = _S
    if S > 0:
        si = md.spec_token_indx
        ni = md.non_spec_token_indx
        ks = si.numel()
        torch.index_select(mixed_qkv, 0, si, out=s.xs[:ks])
        torch.index_select(a, 0, si, out=s.as_[:ks])
        torch.index_select(b, 0, si, out=s.bs[:ks])
    else:
        ni = s.arange[:P]
        ks = 0
    torch.index_select(mixed_qkv, 0, ni, out=s.xn[:P])
    torch.index_select(a, 0, ni, out=s.an[:P])
    torch.index_select(b, 0, ni, out=s.bn[:P])
    if g is None:
        free = torch.cuda.mem_get_info()[0]
        if free < MINFREE:
            _stat["skip_mem"] += 1
            return eager(mixed_qkv, b, a, core_attn_out)
        t0 = time.perf_counter()
        body = lambda: _canon_body(layer, bkt, fi_chunk, causal_conv1d_fn, causal_conv1d_update,  # noqa: E731
                                   fused_post_conv_prep, fused_sigmoid_gating_delta_rule_update)
        cur = torch.cuda.current_stream()
        _side.wait_stream(cur)
        with torch.cuda.stream(_side):
            body()                      # warm (JIT) - result discarded, warm-up only
            _side.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=_pool, stream=_side):
                body()
        cur.wait_stream(_side)
        _graphs[key] = g
        _stat["capture"] += 1
        if _stat["capture"] % 48 == 1:
            _log("capture (%s, P_PAD=%d) %.0f ms, %d graphs, free %.0f MiB" % (
                layer.prefix, bkt, (time.perf_counter() - t0) * 1e3, len(_graphs), torch.cuda.mem_get_info()[0] / 2**20))
    g.replay()
    if _SPLIT is not None and _SPLIT["tails"]:
        _ptail_after_replay(layer, md, fi_chunk)
    if ks:
        core_attn_out.index_copy_(0, si if si.dtype == torch.int64 else si.long(), s.os[0, :ks])
    core_attn_out.index_copy_(0, ni if ni.dtype == torch.int64 else ni.long(), s.on[:P])
    _stat["replay"] += 1
    _stat["bucket"][bkt] = _stat["bucket"].get(bkt, 0) + 1
    _stat["S"][S] = _stat["S"].get(S, 0) + 1
    _stat["R"][R] = _stat["R"].get(R, 0) + 1
    if not CAPTURE and REPORT_EVERY > 0:
        now = time.monotonic()
        if now - _last_report[0] > REPORT_EVERY:
            _last_report[0] = now
            report()


def report():
    _log("graphs=%d replay=%d eager=%d capture=%d skip_mem=%d reasons=%s bucket=%s S=%s R=%s" % (
        len(_graphs), _stat["replay"], _stat["eager"], _stat["capture"], _stat["skip_mem"],
        dict(sorted(_stat["reasons"].items(), key=lambda x: -x[1])[:8]),
        dict(sorted(_stat["bucket"].items())), dict(sorted(_stat["S"].items())), dict(sorted(_stat["R"].items()))))
