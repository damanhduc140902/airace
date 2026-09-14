# SPDX-License-Identifier: Apache-2.0
"""Stride-aware copy of vLLM's ``fused_sigmoid_gating_delta_rule_update`` (FLA) for the spec-decode GDN path.

Identical arithmetic (bitwise); only the addressing takes per-tensor token strides so q/k/v can be views
into the packed conv output and a/b views into the packed ba projection. Removes the torch.cat
(rearrange_mixed_qkv) and the a/b ``.contiguous()`` copies per GDN layer per decode step (~3 small kernels
x 48 layers). Env: VLLM_GDN_STRIDED=1 (default).
"""

import torch

from vllm.triton_utils import tl, triton


@triton.heuristics(
    {
        "USE_INITIAL_STATE": lambda args: args["h0"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        "IS_CONTINUOUS_BATCHING": lambda args: args["ssm_state_indices"] is not None,
        "IS_SPEC_DECODING": lambda args: args["num_accepted_tokens"] is not None,
    }
)
@triton.jit(do_not_specialize=["N", "T"])
def fused_sigmoid_gating_delta_rule_update_strided_kernel(
    A_log, a, b, dt_bias, beta, threshold, q, k, v, o, h0, ht, cu_seqlens, ssm_state_indices, num_accepted_tokens, scale,
    N: tl.int64, T: tl.int64,
    B: tl.constexpr, H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, V: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr,
    s_q_tok: tl.constexpr, s_k_tok: tl.constexpr, s_v_tok: tl.constexpr, s_a_tok: tl.constexpr, s_b_tok: tl.constexpr,
    stride_init_state_token: tl.constexpr, stride_final_state_token: tl.constexpr,
    stride_indices_seq: tl.constexpr, stride_indices_tok: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr, INPLACE_FINAL_STATE: tl.constexpr, USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    IS_VARLEN: tl.constexpr, IS_CONTINUOUS_BATCHING: tl.constexpr, IS_SPEC_DECODING: tl.constexpr, IS_KDA: tl.constexpr,
):
    i_k, i_v, i_nh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)
    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        all = T
        T = eos - bos
    else:
        bos, eos = i_n * T, i_n * T + T
        all = B * T
    if T == 0:
        return
    o_k = i_k * BK + tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    # strided addressing (head stride is K / V, element stride 1 -- asserted by the launcher)
    p_q = q + bos * s_q_tok + i_h * K + o_k
    p_k = k + bos * s_k_tok + i_h * K + o_k
    p_v = v + bos * s_v_tok + i_hv * V + o_v
    p_A_log = A_log + i_hv
    if not IS_KDA:
        p_a = a + bos * s_a_tok + i_hv
        p_dt_bias = dt_bias + i_hv
    else:
        p_a = a + (bos * HV + i_hv) * K + o_k
        p_dt_bias = dt_bias + i_hv * K + o_k
    p_b = b + bos * s_b_tok + i_hv
    p_o = o + ((i_k * all + bos) * HV + i_hv) * V + o_v
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_v[:, None] & mask_k[None, :]
    b_h = tl.zeros([BV, BK], dtype=tl.float32)
    if USE_INITIAL_STATE:
        if IS_CONTINUOUS_BATCHING:
            if IS_SPEC_DECODING:
                i_t = tl.load(num_accepted_tokens + i_n).to(tl.int64) - 1
            else:
                i_t = 0
            state_idx = tl.load(ssm_state_indices + i_n * stride_indices_seq + i_t).to(tl.int64)
            if state_idx <= 0:
                return
            p_h0 = h0 + state_idx * stride_init_state_token
        else:
            p_h0 = h0 + bos * HV * V * K
        p_h0 = p_h0 + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
        b_h += tl.load(p_h0, mask=mask_h, other=0).to(tl.float32)
    for i_t in range(0, T):
        b_q = tl.load(p_q, mask=mask_k, other=0).to(tl.float32)
        b_k = tl.load(p_k, mask=mask_k, other=0).to(tl.float32)
        b_v = tl.load(p_v, mask=mask_v, other=0).to(tl.float32)
        b_b = tl.load(p_b).to(tl.float32)
        x = tl.load(p_a).to(tl.float32) + tl.load(p_dt_bias).to(tl.float32)
        softplus_x = tl.where(beta * x <= threshold, (1 / beta) * tl.log(1 + tl.exp(beta * x)), x)
        b_g = -tl.exp(tl.load(p_A_log).to(tl.float32)) * softplus_x
        b_beta = tl.sigmoid(b_b.to(tl.float32))
        if USE_QK_L2NORM_IN_KERNEL:
            b_q = b_q * (tl.rsqrt(tl.sum(b_q * b_q) + 1e-6))
            b_k = b_k * (tl.rsqrt(tl.sum(b_k * b_k) + 1e-6))
        b_q = b_q * scale
        if not IS_KDA:
            b_h *= tl.exp(b_g)
        else:
            b_h *= tl.exp(b_g[None, :])
        b_v -= tl.sum(b_h * b_k[None, :], 1)
        b_v *= b_beta
        b_h += b_v[:, None] * b_k[None, :]
        b_o = tl.sum(b_h * b_q[None, :], 1)
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)
        if INPLACE_FINAL_STATE:
            final_state_idx = tl.load(ssm_state_indices + i_n * stride_indices_seq + i_t).to(tl.int64)
            if final_state_idx > 0:
                p_ht = ht + final_state_idx * stride_final_state_token
                p_ht = p_ht + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
                tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h)
        else:
            p_ht = ht + (bos + i_t) * stride_final_state_token
            p_ht = p_ht + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
            tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h)
        p_q += s_q_tok
        p_k += s_k_tok
        p_o += HV * V
        p_v += s_v_tok
        p_b += s_b_tok
        p_a += s_a_tok


_STAT = {"calls": 0, "views": 0}


def fused_sigmoid_gating_delta_rule_update_strided(
    A_log, a, b, dt_bias, q, k, v, beta=1.0, threshold=20.0, scale=None, initial_state=None, inplace_final_state=True,
    cu_seqlens=None, ssm_state_indices=None, num_accepted_tokens=None, use_qk_l2norm_in_kernel=False, is_kda=False,
):
    """Drop-in replacement of FLA's launcher: q,k [1,T,H,K], v [1,T,HV,V], a,b [1,T,HV] may be strided views
    (last dim contiguous, head stride == K / V). Falls back to .contiguous() for anything else."""
    assert not is_kda
    B, T, H, K, V = *k.shape, v.shape[-1]
    HV = v.shape[2]
    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    BK, BV = triton.next_power_of_2(K), min(triton.next_power_of_2(V), 32)
    NK, NV = triton.cdiv(K, BK), triton.cdiv(V, BV)
    assert NK == 1 and B == 1
    if scale is None:
        scale = k.shape[-1] ** -0.5

    def _prep(t, head_dim):
        if t.stride(-1) == 1 and t.stride(-2) == head_dim:
            _STAT["views"] += 1
            return t, t.stride(-3)
        t = t.contiguous()
        return t, t.stride(-3)

    def _prep2(t):
        if t.stride(-1) == 1:
            _STAT["views"] += 1
            return t, t.stride(-2)
        t = t.contiguous()
        return t, t.stride(-2)

    q, s_q = _prep(q, K)
    k, s_k = _prep(k, K)
    v, s_v = _prep(v, V)
    a, s_a = _prep2(a)
    b, s_b = _prep2(b)
    _STAT["calls"] += 1
    o = q.new_empty(NK, *v.shape)
    final_state = initial_state if inplace_final_state else q.new_empty(T, HV, V, K, dtype=initial_state.dtype)
    if ssm_state_indices is None:
        sis, sit = 1, 1
    elif ssm_state_indices.ndim == 1:
        sis, sit = ssm_state_indices.stride(0), 1
    else:
        sis, sit = ssm_state_indices.stride()
    grid = (NK, NV, N * HV)
    fused_sigmoid_gating_delta_rule_update_strided_kernel[grid](
        A_log=A_log, a=a, b=b, dt_bias=dt_bias, beta=beta, threshold=threshold, q=q, k=k, v=v, o=o, h0=initial_state, ht=final_state,
        cu_seqlens=cu_seqlens, ssm_state_indices=ssm_state_indices, num_accepted_tokens=num_accepted_tokens, scale=scale,
        N=N, T=T, B=B, H=H, HV=HV, K=K, V=V, BK=BK, BV=BV,
        s_q_tok=s_q, s_k_tok=s_k, s_v_tok=s_v, s_a_tok=s_a, s_b_tok=s_b,
        stride_init_state_token=initial_state.stride(0), stride_final_state_token=final_state.stride(0),
        stride_indices_seq=sis, stride_indices_tok=sit,
        INPLACE_FINAL_STATE=inplace_final_state, USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel, IS_KDA=is_kda,
        num_warps=4, num_stages=3,
    )
    return o.squeeze(0), final_state


def split_views(mixed_qkv, key_dim, value_dim, H, K, HV, V):
    """Zero-copy views of the packed conv output [T, 2*key_dim+value_dim] -> q,k [1,T,H,K], v [1,T,HV,V]."""
    T = mixed_qkv.shape[0]
    q = mixed_qkv[:, :key_dim].view(1, T, H, K)
    k = mixed_qkv[:, key_dim:2 * key_dim].view(1, T, H, K)
    v = mixed_qkv[:, 2 * key_dim:2 * key_dim + value_dim].view(1, T, HV, V)
    return q, k, v
