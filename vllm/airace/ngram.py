# SPDX-License-Identifier: Apache-2.0
"""n-gram (prompt-lookup) draft overlay on top of the DFlash2 drafter.

Why: with ``ignore_eos`` the benchmark keeps generating after the model finished, and the
text falls into a chat-template loop where DFlash2 is out of phase (2.73 tokens/step vs 4.44
on real text; half of all mismatches are the pair ``</think>`` -> ``<|im_start|>``). Repeated
text (templates, code, JSON, tool calls) is exactly what an n-gram lookup predicts perfectly.

How: after ``DFlashSpeculator.propose`` has produced the K draft tokens, a Triton kernel looks
for the most recent occurrence of the last N tokens of the request in a backward window of
the request's own token history; if found, the K tokens that followed replace the DFlash2
draft. The verification rule is untouched, so the output distribution is unchanged (a
one-hot draft is accepted with probability p(x) whatever produced it) - only the hit rate
changes. Lossless by construction.

Env: VLLM_NGRAM_N (6; 0 = off), VLLM_NGRAM_NMIN (= N), VLLM_NGRAM_WINDOW (4096),
     VLLM_NGRAM_BLOCK (1024), VLLM_NGRAM_AGREE (0), VLLM_NGRAM_KEEP1 (0), VLLM_NGRAM_LOG (4000).
Steps with a prefill in the batch and dummy runs are skipped.
"""

import torch

from vllm.airace import env_flag, env_int, env_str, log
from vllm.triton_utils import tl, triton

N = env_int("VLLM_NGRAM_N", 6)
NMIN = env_int("VLLM_NGRAM_NMIN", 0) or N
WINDOW = env_int("VLLM_NGRAM_WINDOW", 4096)
AGREE = env_flag("VLLM_NGRAM_AGREE", False)
KEEP1 = env_flag("VLLM_NGRAM_KEEP1", False)
LOG_EVERY = env_int("VLLM_NGRAM_LOG", 4000)
BLOCK = env_int("VLLM_NGRAM_BLOCK", 1024)
# end-of-turn ids of Qwen3.8: <|im_end|> 248046 / <|endoftext|> 248044 (post-EOS flag for the ASD post-EOS budget)
EOS_IDS = [int(x) for x in env_str("VLLM_POSTEOS_IDS", "248046,248044").split(",") if x.strip()]
EOS_SCAN = env_int("VLLM_POSTEOS_SCAN", 64)

_S = {"stat": None, "calls": 0, "disabled": False}


def enabled() -> bool:
    from vllm.airace.asd import ASD
    return not _S["disabled"] and (N > 0 or ASD.posteos_on)


@triton.jit
def _ngram_kernel(draft_ptr, draft_stride, idx_map_ptr, tok_ptr, tok_stride, total_len_ptr, stat_ptr,
                  window, nblk, NG: tl.constexpr, NMIN: tl.constexpr, K: tl.constexpr, KPAD: tl.constexpr,
                  BLOCK: tl.constexpr, AGREE: tl.constexpr, KEEP1: tl.constexpr):
    """Scan backwards block by block for a suffix match of length >= NMIN; stop at the first block with a
    match (longest match inside the block, ties -> most recent); the K tokens after it become the draft."""
    b = tl.program_id(0)
    r = tl.load(idx_map_ptr + b).to(tl.int64)
    if r >= 0:
        L = tl.load(total_len_ptr + r).to(tl.int64)
        if L >= NG + K + 1:
            base = tok_ptr + r * tok_stride
            hi = L - K
            lo = tl.maximum(hi - window, 0)
            best = tl.zeros((), tl.int64) - 1
            for bi in range(nblk):
                if best < 0:
                    start = hi - bi * BLOCK
                    e = start - tl.arange(0, BLOCK)
                    inr = (e >= lo) & (e <= hi) & (e >= NG)
                    run = inr
                    mlen = tl.zeros([BLOCK], tl.int32)
                    for d in tl.static_range(NG):
                        pat = tl.load(base + L - 1 - d)
                        t = tl.load(base + e - 1 - d, mask=inr, other=-1)
                        run = run & (t == pat)
                        mlen += run.to(tl.int32)
                    ok = inr & (mlen >= NMIN)
                    score = mlen.to(tl.int64) * 1048576 + (e - lo)
                    bs = tl.max(tl.where(ok, score, -1), axis=0)
                    if bs >= 0:
                        best = tl.max(tl.where(ok & (score == bs), e, -1), axis=0)
            if best >= 0:
                k = tl.arange(0, KPAD)
                kmask = k < K
                nt = tl.load(base + best + k, mask=kmask, other=0).to(tl.int64)
                use = True
                if AGREE:
                    d0 = tl.load(draft_ptr + b * draft_stride)
                    n0 = tl.load(base + best)
                    use = d0 == n0.to(tl.int64)
                if use:
                    if KEEP1:
                        kmask = kmask & (k >= 1)
                    tl.store(draft_ptr + b * draft_stride + k, nt, mask=kmask)
                    tl.atomic_add(stat_ptr + 0, 1)
                tl.atomic_add(stat_ptr + 2, 1)
        tl.atomic_add(stat_ptr + 1, 1)


@triton.jit
def _eos_flag_kernel(flag_ptr, idx_map_ptr, tok_ptr, tok_stride, total_len_ptr, prefill_len_ptr, eos_a, eos_b,
                     SCAN: tl.constexpr):
    """Sticky flag: the request emitted an end-of-turn token in the last SCAN OUTPUT tokens (prompt excluded)."""
    b = tl.program_id(0)
    r = tl.load(idx_map_ptr + b).to(tl.int64)
    if r >= 0:
        if tl.load(flag_ptr + r) == 0:
            L = tl.load(total_len_ptr + r).to(tl.int64)
            pl = tl.load(prefill_len_ptr + r).to(tl.int64)
            off = tl.arange(0, SCAN)
            pos = L - SCAN + off
            t = tl.load(tok_ptr + r * tok_stride + pos, mask=(pos >= pl) & (pos < L), other=-1)
            hit = tl.max(tl.where((t == eos_a) | (t == eos_b), 1, 0), axis=0)
            if hit > 0:
                tl.store(flag_ptr + r, 1)


def _eos_flag(input_batch, rs, tok):
    from vllm.airace.asd import ASD
    if not ASD.posteos_on or ASD.posteos is None:
        return
    ea = EOS_IDS[0] if EOS_IDS else -1
    eb = EOS_IDS[1] if len(EOS_IDS) > 1 else ea
    _eos_flag_kernel[(input_batch.num_reqs,)](
        ASD.posteos, input_batch.idx_mapping, tok, tok.stride(0), rs.total_len.gpu, rs.prefill_len.gpu,
        ea, eb, SCAN=EOS_SCAN, num_warps=1)


def override(spec, input_batch, req_states) -> None:
    """Overwrite ``spec.draft_tokens[:num_reqs]`` with n-gram continuations where the history repeats."""
    if _S["disabled"] or req_states is None:
        return
    num_reqs = input_batch.num_reqs
    if num_reqs <= 0:
        return
    try:
        tok = req_states.all_token_ids.gpu
        _eos_flag(input_batch, req_states, tok)
        if input_batch.has_prefill:
            # total_len of a prefilling request is the whole prompt, but the model has only seen num_computed
            # tokens -> the last N tokens are not the current context. Skip the (rare) step.
            return
        if _S["stat"] is None:
            _S["stat"] = torch.zeros(4, dtype=torch.int32, device=spec.draft_tokens.device)
        _S["calls"] += 1
        if N <= 0:
            return
        K = spec.num_speculative_steps
        nblk = max(1, (WINDOW + BLOCK - 1) // BLOCK)
        _ngram_kernel[(num_reqs,)](
            spec.draft_tokens, spec.draft_tokens.stride(0), input_batch.idx_mapping, tok, tok.stride(0),
            req_states.total_len.gpu, _S["stat"], WINDOW, nblk,
            NG=N, NMIN=NMIN, K=K, KPAD=triton.next_power_of_2(K), BLOCK=BLOCK, AGREE=AGREE, KEEP1=KEEP1, num_warps=4)
        if LOG_EVERY > 0 and _S["calls"] % LOG_EVERY == 0:
            st = _S["stat"].tolist()
            log("ngram", "calls=%d requests=%d match=%d overwritten=%d (match %.1f%%, overwritten %.1f%% of requests) N=%d nmin=%d window=%d agree=%d keep1=%d"
                % (_S["calls"], st[1], st[2], st[0], 100.0 * st[2] / max(st[1], 1), 100.0 * st[0] / max(st[1], 1),
                   N, NMIN, WINDOW, int(AGREE), int(KEEP1)))
    except Exception as e:  # noqa: BLE001  - an auxiliary optimization must never kill the server
        log("ngram", "ERROR %r -> n-gram overlay disabled" % (e,))
        _S["disabled"] = True
