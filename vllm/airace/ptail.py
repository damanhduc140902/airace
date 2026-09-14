# SPDX-License-Identifier: Apache-2.0
"""ptail v2: prefix-cache checkpoint at (almost) the end of the prompt, for the GDN + attention hybrid.

vLLM caches prefixes at block boundaries (1664 tokens for this model). In the agentic trace the prompt of
turn k+1 is the prompt of turn k plus its answer, so the shared prefix is L-1 tokens, but the cache hit
stops at the last block boundary and the warm turn recomputes L mod 1664 tokens (~830 on average).

ptail checkpoints the recurrent GDN state and the attention KV at T = start + floor((L-1-start)/64)*64
inside the last prefill chunk and registers a hash for tokens[P*1664:T] so that the next turn hits the
prefix cache at T:

  * producer (``register_after_allocate``, from KVCacheManager.allocate_slots of the last chunk): pick T,
    allocate one copy-on-write block per GDN group, attach {req: (T, cows)} to this step's SchedulerOutput;
  * worker (GDN core in qwen_gdn_linear_attn.py / gdn_cudagraph.py): FlashInfer chunk kernel with
    ``state_checkpoints`` returns the exact fp32 state at T (bitwise with the unsplit run), written to the
    cow slot + the conv state; attention KV of block P is already in place;
  * ``after_schedule``: once the worker confirms (``ptail_rt.DONE``), publish the hash on block P of the
    attention groups (kept when the block later fills, see ``cache_full_blocks_*``) and on the cows;
  * consumer (``probe_computed_blocks``, from KVCacheManager.get_computed_blocks): after the block-aligned
    hit, look up a checkpoint on the same parent hash, verify the token hash and return num_computed = T.

At most VLLM_PTAIL_MAX_LIVE (16) checkpoints are kept (LRU); a hit consumes its checkpoint.
Env: VLLM_FIX_PTAIL=1, VLLM_PTAIL_LOG (200), VLLM_PTAIL_DEBUG, VLLM_PTAIL_ALIGN (64), VLLM_PTAIL_TAIL_K (1),
VLLM_PTAIL_MAX_LIVE (16), VLLM_PTAIL_OFF_FILE (/root/.cache/vllm/ptail_off: existence disables ptail).
"""

import os
import traceback

from vllm.airace import env_flag, env_int, env_str, log as _alog
from vllm.airace import ptail_rt as RT

LOG_EVERY = max(1, env_int("VLLM_PTAIL_LOG", 200))
DEBUG = env_flag("VLLM_PTAIL_DEBUG", False)
TAIL_K = env_int("VLLM_PTAIL_TAIL_K", 1)
ALIGN = env_int("VLLM_PTAIL_ALIGN", 64)
MAX_LIVE = env_int("VLLM_PTAIL_MAX_LIVE", 16)
OFF_FILE = env_str("VLLM_PTAIL_OFF_FILE", "/root/.cache/vllm/ptail_off")

_S = {"reg": 0, "skip": 0, "pub": 0, "unful": 0, "probe": 0, "hit": 0, "hit_tokens": 0, "stale": 0, "mismatch": 0,
      "evict": 0, "consume": 0, "promote": 0, "err": 0}
_pend_new: list = []
_pend: list = []
_index: dict = {}
_live: list = []
_done: set = set()
_keys_by_block: dict = {}
_cfg = {"ok": None, "hash_fn": None, "bs": None, "n_groups": 0, "is_mamba": [], "step_seq": 0}


def _log(m):
    _alog("ptail", m)


def stats() -> str:
    return ("reg=%d skip=%d pub=%d unful=%d probe=%d hit=%d hit_tokens=%d stale=%d mismatch=%d evict=%d consume=%d promote=%d "
            "err=%d live=%d pend=%d index=%d | rt: %s"
            % (_S["reg"], _S["skip"], _S["pub"], _S["unful"], _S["probe"], _S["hit"], _S["hit_tokens"], _S["stale"], _S["mismatch"],
               _S["evict"], _S["consume"], _S["promote"], _S["err"], len(_live), len(_pend),
               sum(len(d) for d in _index.values()), RT.stats()))


def _off() -> bool:
    try:
        return os.path.exists(OFF_FILE)
    except Exception:  # noqa: BLE001
        return False


def _err(where, e):
    _S["err"] += 1
    if _S["err"] <= 5:
        _log("ERROR %s: %r" % (where, e))
        traceback.print_exc()


def active() -> bool:
    return bool(_cfg["ok"])


# ------------------------------------------------------------------ config check (lazy, at first schedule)
def ensure(sched) -> bool:
    if _cfg["ok"] is not None:
        return _cfg["ok"]
    from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator
    from vllm.v1.kv_cache_interface import MambaSpec
    ok = True
    try:
        cc = sched.cache_config
        km = sched.kv_cache_manager
        mgrs = km.coordinator.single_type_managers
        if cc.mamba_cache_mode != "align":
            _log("mamba_cache_mode=%r (need 'align') -> OFF" % (cc.mamba_cache_mode,))
            ok = False
        if getattr(sched, "mamba_partial_cache_hit", False):
            _log("fine-grained partial hits (prefix_match_unit) are on -> OFF")
            ok = False
        if sched.hash_block_size != sched.block_size:
            _log("hash_block_size=%d != block_size=%d -> OFF" % (sched.hash_block_size, sched.block_size))
            ok = False
        if not isinstance(km.coordinator, HybridKVCacheCoordinator):
            _log("coordinator %s is not hybrid -> OFF" % type(km.coordinator).__name__)
            ok = False
        bss = {m.block_size for m in mgrs}
        if len(bss) != 1 or next(iter(bss)) != sched.block_size:
            _log("KV groups have different block sizes %r -> OFF" % (bss,))
            ok = False
        if not km.enable_caching:
            _log("prefix caching is off -> OFF")
            ok = False
        if ok:
            from vllm.utils.hashing import get_hash_fn_by_name
            _cfg["hash_fn"] = get_hash_fn_by_name(cc.prefix_caching_hash_algo)
            _cfg["bs"] = sched.block_size
            _cfg["n_groups"] = len(mgrs)
            _cfg["is_mamba"] = [isinstance(m.kv_cache_spec, MambaSpec) for m in mgrs]
            _log("ready: block_size=%d KV groups=%d (mamba %d) hash=%s pool=%d blocks tail_k=%d align=%d max_live=%d cp_mode=%s"
                 % (sched.block_size, len(mgrs), sum(_cfg["is_mamba"]), cc.prefix_caching_hash_algo,
                    km.block_pool.num_gpu_blocks, TAIL_K, ALIGN, MAX_LIVE, RT.CP_MODE))
    except Exception as e:  # noqa: BLE001
        _err("ensure", e)
        ok = False
    _cfg["ok"] = ok
    return ok


# ------------------------------------------------------------------ producer: allocate_slots of the last prefill chunk
def register_after_allocate(km, request, num_new_tokens, num_new_computed_tokens, num_external_computed_tokens) -> None:
    if not _cfg["ok"]:
        return
    try:
        _register(km, request, num_new_tokens, int(num_new_computed_tokens or 0), int(num_external_computed_tokens or 0))
    except Exception as e:  # noqa: BLE001
        _err("register", e)


def _register(km, request, num_new_tokens, nnc, next_):
    from vllm.v1.core.kv_cache_utils import hash_block_tokens
    L = request.num_prompt_tokens
    if request.num_tokens != L:          # already has output (resume) -> skip
        return
    start = request.num_computed_tokens + nnc + next_
    if start + num_new_tokens != L:      # not the last chunk of the prompt
        return
    rid = request.request_id
    if rid in _done:
        return
    _done.add(rid)
    if request.lora_request is not None or getattr(request, "mm_features", None) or _off():
        return
    bs = _cfg["bs"]
    T = start + ((L - TAIL_K - start) // ALIGN) * ALIGN
    if T <= start or T % bs == 0:
        return
    P = T // bs
    mgrs = km.coordinator.single_type_managers
    attn, mam = [], []
    for g, mgr in enumerate(mgrs):
        blocks = mgr.req_to_blocks.get(rid)
        if blocks is None or len(blocks) <= P or blocks[P].is_null:
            _S["skip"] += 1
            if DEBUG:
                _log("register skipped: group %d req_to_blocks=%s P=%d" % (g, None if blocks is None else [b.block_id for b in blocks], P))
            return
        (mam if _cfg["is_mamba"][g] else attn).append((g, blocks[P]))
    bp = km.block_pool
    try:
        cows = bp.get_new_blocks(len(mam))
    except ValueError:
        _S["skip"] += 1
        return
    parent = request.block_hashes[P - 1] if P > 0 else None
    h = hash_block_tokens(_cfg["hash_fn"], parent, request._all_token_ids[P * bs:T], ("ptail", T))
    cows_all = [None] * len(mgrs)
    cow_pairs = []
    for (g, _), c in zip(mam, cows):
        cows_all[g] = c.block_id
        cow_pairs.append((g, c))
    _pend_new.append(dict(rid=rid, T=T, P=P, parent=parent, h=h, attn=attn, cows=cow_pairs, tail=(T, cows_all), step=None))
    _S["reg"] += 1
    if DEBUG:
        _log("register: %s start=%d L=%d T=%d P=%d attn=%s cows=%s" % (rid[-8:], start, L, T, P,
             [b.block_id for _, b in attn], [c.block_id for _, c in cow_pairs]))


# ------------------------------------------------------------------ hash bookkeeping
def _remove_key(bp, key, blk):
    if blk.block_hash == key:
        bp._remove_cached_block_hashes(blk)
    else:
        bp.cached_block_hash_to_block.pop(key, blk.block_id)
        s_ = bp.cached_block_hashes_by_block.get(blk.block_id)
        if s_ is not None:
            s_.discard(key)
            if not s_:
                bp.cached_block_hashes_by_block.pop(blk.block_id, None)
    d = _keys_by_block.get(blk.block_id)
    if d is not None:
        d.pop(key, None)
        if not d:
            _keys_by_block.pop(blk.block_id, None)


def _drop_entry(bp, e):
    from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id
    for g, blk in e["attn"]:
        _remove_key(bp, make_block_hash_with_group_id(e["h"], g), blk)
    for g, cow in e["cows"]:
        key = make_block_hash_with_group_id(e["h"], g)
        if cow.block_hash == key or bp.cached_block_hash_to_block.contain(key, cow.block_id):
            bp._remove_cached_block_hashes(cow)
    d = _index.get(e["parent"])
    if d is not None and d.get(e["T"]) == e["h"]:
        del d[e["T"]]
        if not d:
            del _index[e["parent"]]


def _publish(bp, e):
    from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id
    T = e["T"]
    for g, blk in e["attn"]:
        key = make_block_hash_with_group_id(e["h"], g)
        bp._insert_block_hash(key, blk, num_tokens=T)
        _keys_by_block.setdefault(blk.block_id, {})[key] = T
    for g, cow in e["cows"]:
        bp._insert_block_hash(make_block_hash_with_group_id(e["h"], g), cow, num_tokens=T)
    bp.free_blocks([c for _, c in e["cows"]])   # cows -> free queue with hash (cached, LRU eviction)
    _index.setdefault(e["parent"], {})[T] = e["h"]
    _live.append(e)
    _S["pub"] += 1
    while len(_live) > MAX_LIVE:
        _drop_entry(bp, _live.pop(0))
        _S["evict"] += 1
    if _S["pub"] % LOG_EVERY == 0:
        _log(stats())


def _unfulfilled(bp, e):
    bp.free_blocks([c for _, c in e["cows"]])
    _S["unful"] += 1


# ------------------------------------------------------------------ schedule(): attach tails to this step, publish finished ones
def after_schedule(sched, so) -> None:
    if _cfg["ok"] is None:
        ensure(sched)
    if not _cfg["ok"] or so is None:
        return
    try:
        _after_schedule(sched, so)
    except Exception as e:  # noqa: BLE001
        _err("after_schedule", e)


def _after_schedule(sched, so):
    global _pend_new, _pend
    bp = sched.kv_cache_manager.block_pool
    fin = getattr(so, "finished_req_ids", None)
    if fin:
        for rid in fin:
            _done.discard(rid)
    if _pend_new:
        _cfg["step_seq"] += 1
        seq = _cfg["step_seq"]
        so.ptail_step = seq
        so.ptail_tails = {e["rid"]: e["tail"] for e in _pend_new}
        for e in _pend_new:
            e["step"] = seq
        _pend.extend(_pend_new)
        _pend_new = []
    if _pend:
        still = []
        for e in _pend:
            done = RT.DONE.get(e["step"])
            if done is None:
                if _cfg["step_seq"] - e["step"] > 16:
                    _unfulfilled(bp, e)
                else:
                    still.append(e)
                continue
            if done.get(e["rid"], False):
                _publish(bp, e)
                if DEBUG:
                    _log("publish: %s T=%d P=%d | %s" % (e["rid"][-8:], e["T"], e["P"], stats()))
            else:
                _unfulfilled(bp, e)
                if DEBUG:
                    _log("unfulfilled: %s T=%d (worker did not write the checkpoint)" % (e["rid"][-8:], e["T"]))
        _pend = still
    if len(RT.DONE) > 128:
        for k in sorted(RT.DONE)[:-64]:
            RT.DONE.pop(k, None)


# ------------------------------------------------------------------ promotion: keep the ptail key when the attention block fills
def cache_full_blocks_pre(bp, blocks, num_cached_blocks, num_full_blocks) -> list:
    keep = []
    if not _keys_by_block:
        return keep
    try:
        for blk in blocks[num_cached_blocks:num_full_blocks]:
            d = _keys_by_block.get(blk.block_id)
            if not d:
                continue
            for key, T in list(d.items()):
                if blk.block_hash == key or bp.cached_block_hash_to_block.contain(key, blk.block_id):
                    keep.append((blk, key, T))
                else:
                    d.pop(key, None)
    except Exception as e:  # noqa: BLE001
        _err("cfb-pre", e)
    return keep


def cache_full_blocks_post(bp, keep) -> None:
    for blk, key, T in keep:
        try:
            if blk.block_hash is not None and blk.block_hash != key and not bp.cached_block_hash_to_block.contain(key, blk.block_id):
                bp._insert_block_hash(key, blk, num_tokens=T)
                _S["promote"] += 1
        except Exception as e:  # noqa: BLE001
            _err("cfb-post", e)


def on_reset_prefix_cache() -> None:
    _index.clear()
    _live.clear()
    _keys_by_block.clear()


# ------------------------------------------------------------------ consumer: probe after the block-aligned hit
def probe_computed_blocks(km, request, blocks, n):
    """Returns (KVCacheBlocks, num_computed) for a checkpoint hit, else None."""
    if not _cfg["ok"] or not _index or _off():
        return None
    try:
        return _probe(km, request, blocks, n)
    except Exception as e:  # noqa: BLE001
        _err("probe", e)
        return None


def _probe(km, request, blocks, n):
    from vllm.v1.core.kv_cache_utils import hash_block_tokens
    bs = _cfg["bs"]
    if n % bs != 0:
        return None
    if request.lora_request is not None or getattr(request, "mm_features", None):
        return None
    P = n // bs
    if P > 0 and len(request.block_hashes) < P:
        return None
    parent = request.block_hashes[P - 1] if P > 0 else None
    cands = _index.get(parent)
    if not cands:
        return None
    _S["probe"] += 1
    max_len = request.num_tokens - 1
    toks = request._all_token_ids
    gids = list(range(km.num_kv_cache_groups))
    bp = km.block_pool
    for T in sorted(cands, reverse=True):
        if T > max_len or T <= n:
            continue
        h = cands[T]
        if hash_block_tokens(_cfg["hash_fn"], parent, toks[P * bs:T], ("ptail", T)) != h:
            _S["mismatch"] += 1
            continue
        hit = bp.get_cached_block(h, gids)
        if hit is None:
            del cands[T]
            _S["stale"] += 1
            if not cands:
                del _index[parent]
            continue
        new_blocks = tuple(list(b) + [hit[g]] for g, b in enumerate(blocks.blocks))
        _S["hit"] += 1
        _S["hit_tokens"] += T - n
        for i, e in enumerate(_live):     # consume: the next turn of the conversation gets a new checkpoint
            if e["h"] == h:
                _live.pop(i)
                _drop_entry(bp, e)
                _S["consume"] += 1
                break
        if DEBUG:
            _log("probe: HIT T=%d (+%d tokens) req=%s" % (T, T - n, request.request_id[-8:]))
        if _S["hit"] % LOG_EVERY == 0:
            _log(stats())
        return km.create_kv_cache_blocks(new_blocks), T
    return None


# ------------------------------------------------------------------ worker hooks (same process)
def runner_before_execute(scheduler_output) -> None:
    RT.CUR_SO = scheduler_output


def runner_after_execute(scheduler_output) -> None:
    seq = getattr(scheduler_output, "ptail_step", None)
    if seq is not None:
        RT.DONE[seq] = dict(RT.STEP["fulfilled"]) if RT.STEP["seq"] == seq else {}


def prepare_attn_tails(model_state, input_batch, kv_cache_config, for_capture) -> None:
    """MambaHybridModelState.prepare_attn: map batch rows to the checkpoint offsets of this step."""
    try:
        if not RT.LAYER_GROUP:
            for g, grp in enumerate(kv_cache_config.kv_cache_groups):
                for ln in grp.layer_names:
                    RT.LAYER_GROUP[ln] = g
            RT.log("layer->group: %d layers, %d groups" % (len(RT.LAYER_GROUP), len(kv_cache_config.kv_cache_groups)))
            try:
                from vllm.v1.kv_cache_interface import MambaSpec
                hf = model_state.vllm_config.model_config.hf_text_config
                hk = int(getattr(hf, "linear_num_key_heads", 16))
                for grp in kv_cache_config.kv_cache_groups:
                    sp = grp.kv_cache_spec
                    if isinstance(sp, MambaSpec):
                        hv, k, v = (int(x) for x in sp.shapes[1][-3:])
                        RT.jit_warm(hk, hv, k, v, model_state.device)
                        break
            except Exception as e:  # noqa: BLE001
                RT.log("JIT warm skipped: %r" % (e,))
        so = RT.CUR_SO
        tails_req = getattr(so, "ptail_tails", None) if so is not None else None
        tails, row_req = {}, {}
        if tails_req and not for_capture:
            req_ids = input_batch.req_ids
            ns = input_batch.num_scheduled_tokens
            nc = input_batch.num_computed_tokens_np
            for r, rid in enumerate(req_ids):
                t = tails_req.get(rid)
                if t is None:
                    continue
                T, cows = t
                off = int(T) - int(nc[r])
                if 0 < off < int(ns[r]) and off % RT.CHUNK == 0:
                    tails[r] = (off, cows)
                    row_req[r] = rid
                elif DEBUG:
                    RT.log("tail skipped: req=%s T=%d nc=%d ns=%d" % (rid[-8:], T, int(nc[r]), int(ns[r])))
        RT.new_step(getattr(so, "ptail_step", 0) if so is not None else 0, tails, row_req)
    except Exception as e:  # noqa: BLE001
        _err("prepare_attn", e)
        RT.new_step(0, {}, {})
