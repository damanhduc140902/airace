# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Backend for GatedDeltaNet attention."""

from dataclasses import dataclass
from typing import Literal

import dataclasses
import os
import torch

# [airace] memoized GDN metadata (gdnmemo / gdnmemo2) - team additions, see vllm/airace

_GM2 = os.environ.get("VLLM_GDNMEMO2", "1") == "1"
_GM2_CHECK = int(os.environ.get("VLLM_GDNMEMO2_CHECK", "0"))
_GM2_PREFILL = os.environ.get("VLLM_GDNMEMO2_PREFILL", "0") == "1"
_GM2_PCHECK = int(os.environ.get("VLLM_GDNMEMO2_PCHECK", "0"))
_GM2_SHARED_NAMES = ("spec_sequence_masks", "spec_token_indx", "non_spec_token_indx", "spec_query_start_loc", "non_spec_query_start_loc", "num_accepted_tokens")


def _gm2_gather_idx(seq_lens, kv_cache_spec, mamba_cache_mode):
    """[gdnmemo2] gather indices of mamba_get_block_table_tensor (align mode) - does NOT depend on the group -> compute once per step."""
    if mamba_cache_mode in ("all", "none"):
        return None
    start_indices = (seq_lens - 1) // kv_cache_spec.block_size
    start_indices.clamp_(min=0)
    offsets = torch.arange(1 + kv_cache_spec.num_speculative_blocks, device=seq_lens.device, dtype=torch.int32)
    return (start_indices.unsqueeze(1) + offsets).to(torch.int64)

from vllm.config import VllmConfig
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
)
from vllm.v1.attention.backends.utils import (
    NULL_BLOCK_ID,
    compute_causal_conv1d_metadata,
    mamba_get_block_table_tensor,
    split_decodes_and_prefills,
)
from vllm.v1.kv_cache_interface import MambaSpec


class GDNAttentionBackend(AttentionBackend):
    @staticmethod
    def get_name() -> str:
        return "GDN_ATTN"

    @staticmethod
    def get_builder_cls() -> type["GDNAttentionMetadataBuilder"]:
        return GDNAttentionMetadataBuilder

    @classmethod
    def is_ssm(cls) -> bool:
        return True


@dataclass
class GDNAttentionMetadata:
    num_prefills: int
    num_prefill_tokens: int
    num_decodes: int
    num_decode_tokens: int
    num_spec_decodes: int
    num_spec_decode_tokens: int
    num_actual_tokens: int

    has_initial_state: torch.Tensor | None = None

    spec_query_start_loc: torch.Tensor | None = None  # shape: [num_spec_decodes + 1,]
    non_spec_query_start_loc: torch.Tensor | None = (
        None  # shape: [batch - num_spec_decodes + 1,]
    )

    spec_state_indices_tensor: torch.Tensor | None = None  # shape: [batch, num_spec]
    non_spec_state_indices_tensor: torch.Tensor | None = (
        None  # shape: [batch - num_spec_decodes,]
    )
    spec_sequence_masks: torch.Tensor | None = None  # shape: [batch,]
    spec_token_indx: torch.Tensor | None = None
    non_spec_token_indx: torch.Tensor | None = None

    num_accepted_tokens: torch.Tensor | None = None  # shape: [batch,]

    # Pre-computed FLA chunk metadata (avoids GPU->CPU sync in prepare_chunk_indices)
    chunk_indices: torch.Tensor | None = None
    chunk_offsets: torch.Tensor | None = None
    # Chunk-kernel inputs for prefill
    prefill_query_start_loc: torch.Tensor | None = None
    prefill_state_indices: torch.Tensor | None = None
    prefill_has_initial_state: torch.Tensor | None = None

    # The following attributes are for triton implementation of causal_conv1d
    nums_dict: dict | None = None
    batch_ptr: torch.Tensor | None = None
    token_chunk_offset_ptr: torch.Tensor | None = None

    # [gdn2] spec-decode tokens occupy rows [0, num_spec_tokens) of the batch (host-side check) ->
    # _forward_core may slice instead of index_select / index_copy
    spec_first: bool = False
    num_spec_tokens: int = 0

    # [ptail] batch rows (index in the step's request order) of the non-spec sequences in metadata order, and of the
    # prefill sequences the chunk kernel sees (decodes peeled off when there are no spec decodes); CPU cu_seqlens of both.
    nonspec_rows: list | None = None
    prefill_rows: list | None = None
    non_spec_query_start_loc_cpu: torch.Tensor | None = None
    prefill_query_start_loc_cpu: torch.Tensor | None = None


class GDNAttentionMetadataBuilder(AttentionMetadataBuilder[GDNAttentionMetadata]):
    kv_cache_spec: MambaSpec
    _cudagraph_support = AttentionCGSupport.UNIFORM_BATCH

    reorder_batch_threshold: int = 1

    def __init__(
        self,
        kv_cache_spec: MambaSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        self.vllm_config = vllm_config
        self.compilation_config = vllm_config.compilation_config
        self.speculative_config = vllm_config.speculative_config
        self.kv_cache_spec = kv_cache_spec
        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
            _resolve_gdn_prefill_backend,
        )

        self.gdn_prefill_backend: Literal["triton", "flashinfer", "cutedsl"]
        _, self.gdn_prefill_backend = _resolve_gdn_prefill_backend(vllm_config)

        if self.speculative_config:
            assert self.speculative_config.num_speculative_tokens is not None
            self.num_spec: int = self.speculative_config.num_speculative_tokens
        else:
            self.num_spec = 0
        self.use_spec_decode: bool = self.num_spec > 0
        self._init_reorder_batch_threshold(1, self.use_spec_decode)

        self.use_full_cuda_graph: bool = (
            self.compilation_config.cudagraph_mode.has_full_cudagraphs()
        )

        self.decode_cudagraph_max_bs: int = (
            self.vllm_config.scheduler_config.max_num_seqs * (self.num_spec + 1)
        )
        if self.compilation_config.max_cudagraph_capture_size is not None:
            self.decode_cudagraph_max_bs = min(
                self.decode_cudagraph_max_bs,
                self.compilation_config.max_cudagraph_capture_size,
            )

        self.spec_state_indices_tensor: torch.Tensor = torch.empty(
            (self.decode_cudagraph_max_bs, self.num_spec + 1),
            dtype=torch.int32,
            device=device,
        )
        self.non_spec_state_indices_tensor: torch.Tensor = torch.empty(
            (self.decode_cudagraph_max_bs,),
            dtype=torch.int32,
            device=device,
        )
        self.spec_sequence_masks: torch.Tensor = torch.empty(
            (self.decode_cudagraph_max_bs,),
            dtype=torch.bool,
            device=device,
        )
        self.spec_token_indx: torch.Tensor = torch.empty(
            (self.decode_cudagraph_max_bs * (self.num_spec + 1),),
            dtype=torch.int32,
            device=device,
        )
        self.non_spec_token_indx: torch.Tensor = torch.empty(
            (self.decode_cudagraph_max_bs * (self.num_spec + 1),),
            dtype=torch.int32,
            device=device,
        )
        self.spec_query_start_loc: torch.Tensor = torch.empty(
            (self.decode_cudagraph_max_bs + 1,),
            dtype=torch.int32,
            device=device,
        )
        self.non_spec_query_start_loc: torch.Tensor = torch.empty(
            (self.decode_cudagraph_max_bs + 1,),
            dtype=torch.int32,
            device=device,
        )
        self.num_accepted_tokens: torch.Tensor = torch.empty(
            (self.decode_cudagraph_max_bs,),
            dtype=torch.int32,
            device=device,
        )
        # [gdnmemo2] alias the group-independent buffers across every GDN builder (graph capture happens later -> the graph reads the same addresses)
        if _GM2:
            _sk = (str(device), int(self.decode_cudagraph_max_bs), int(self.num_spec))
            _sh = GDNAttentionMetadataBuilder._shared
            if _sh is not None and _sh["key"] == _sk:
                for _n in _GM2_SHARED_NAMES:
                    setattr(self, _n, _sh[_n])
                GDNAttentionMetadataBuilder._n_builders += 1
            else:
                GDNAttentionMetadataBuilder._shared = dict(key=_sk, **{_n: getattr(self, _n) for _n in _GM2_SHARED_NAMES})
                GDNAttentionMetadataBuilder._n_builders = 1
            print("[gdnmemo2] builder #%d (max_bs=%d num_spec=%d) shared=%s check=%d" % (
                GDNAttentionMetadataBuilder._n_builders, self.decode_cudagraph_max_bs, self.num_spec,
                GDNAttentionMetadataBuilder._n_builders > 1, _GM2_CHECK), flush=True)

    def _gm2_check(self, meta, common_prefix_len, m, num_accepted_tokens, num_decode_draft_tokens_cpu, fast_build):
        """[gdnmemo2] compare the fast-path result against _build_full (first N calls only)."""
        GDNAttentionMetadataBuilder._gm2_checked += 1
        fast = {k: getattr(meta, k).clone() for k in ("spec_state_indices_tensor", "spec_sequence_masks", "spec_token_indx",
                                                        "spec_query_start_loc", "num_accepted_tokens") if getattr(meta, k) is not None}
        ref = self._build_full(common_prefix_len, m, num_accepted_tokens, num_decode_draft_tokens_cpu, fast_build)
        bad = []
        for k, v in fast.items():
            r = getattr(ref, k)
            if r is None or r.shape != v.shape or not torch.equal(r, v):
                bad.append(k)
        for k in ("num_prefills", "num_decodes", "num_spec_decodes", "num_spec_decode_tokens", "num_actual_tokens", "spec_first", "num_spec_tokens"):
            if getattr(ref, k) != getattr(meta, k):
                bad.append(k)
        print("[gdnmemo2] CHECK %d/%d %s (bs=%d n=%d)" % (GDNAttentionMetadataBuilder._gm2_checked, _GM2_CHECK,
              "MISMATCH " + ",".join(bad) if bad else "ok", meta.spec_state_indices_tensor.shape[0], meta.num_spec_decodes), flush=True)

    def _build_chunk_metadata(
        self,
        prefill_query_start_loc: torch.Tensor,
        prefill_query_start_loc_cpu: torch.Tensor,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from vllm.third_party.flash_linear_attention.ops.utils import FLA_CHUNK_SIZE

        if self.gdn_prefill_backend == "cutedsl":
            from vllm.model_executor.layers.mamba.ops.gdn_chunk_cutedsl import (
                prepare_metadata_cutedsl,
            )

            assert prefill_query_start_loc is not None
            assert prefill_query_start_loc_cpu is not None
            total_tokens = int(prefill_query_start_loc_cpu[-1].item())
            return prepare_metadata_cutedsl(
                prefill_query_start_loc,
                total_tokens,
                FLA_CHUNK_SIZE,
            )

        # Only prefill batches use FLA chunk ops.
        # Pre-compute on CPU and async-copy to GPU to avoid
        # GPU→CPU sync (.tolist()) in prepare_chunk_indices.
        from vllm.third_party.flash_linear_attention.ops.index import (
            prepare_chunk_indices,
            prepare_chunk_offsets,
        )

        assert prefill_query_start_loc_cpu is not None
        return (
            async_tensor_h2d(
                prepare_chunk_indices(prefill_query_start_loc_cpu, FLA_CHUNK_SIZE),
                device=device,
            ),
            async_tensor_h2d(
                prepare_chunk_offsets(prefill_query_start_loc_cpu, FLA_CHUNK_SIZE),
                device=device,
            ),
        )

    # [gdnmemo] One engine step calls build() once per GDN KV-cache group (~10x on
    # Qwen3.8-27B) with identical batch inputs; only the block table differs. For
    # prefill steps (no full-cudagraph buffer aliasing) reuse the first group's
    # result and recompute just the block-table-derived fields.
    _memo: dict | None = None
    _memo_hits: int = 0
    _shared: dict | None = None   # [gdnmemo2]
    _n_builders: int = 0
    _gm2_hits: int = 0
    _gm2_checked: int = 0
    _gm2_pchecked: int = 0
    _step_seq: int = 0   # [gdn2] increments once per engine step (memo miss) -> _gdn_graph stages shared metadata once per step

    def build(  # type: ignore[override]
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        num_accepted_tokens: torch.Tensor | None = None,
        num_decode_draft_tokens_cpu: torch.Tensor | None = None,
        fast_build: bool = False,
    ) -> GDNAttentionMetadata:
        m = common_attn_metadata
        aux_fullcg = lambda memo: bool(_GM2 and memo["aux"].get("fullcg_spec"))  # [gdnmemo2]
        # [gdn2] content-based key: the ~10 KV-cache groups of one step get distinct CommonAttentionMetadata objects (the id-based
        # key never matched -> _build_full ran once per group). Two steps with identical inputs produce identical metadata anyway.
        try:
            _nr = int(m.num_reqs)
            key = (
                int(m.num_actual_tokens),
                _nr,
                tuple(m.query_start_loc_cpu[: _nr + 1].tolist()),
                (tuple(m.seq_lens_cpu_upper_bound[:_nr].tolist()) if getattr(m, "seq_lens_cpu_upper_bound", None) is not None
                 else id(m.seq_lens)),   # CPU-side per-request upper bound (no D2H sync); seq_lens_cpu would sync
                None if num_decode_draft_tokens_cpu is None else tuple(num_decode_draft_tokens_cpu[:_nr].tolist()),
                id(m.seq_lens), id(m.query_start_loc_cpu),   # [gdnmemo2] the same object for every group within one step (id(num_accepted_tokens) changes per group)
                self.num_spec,
                self.use_spec_decode,
            )
        except Exception:  # noqa: BLE001
            key = (
                id(m.query_start_loc_cpu),
                id(num_accepted_tokens),
                id(num_decode_draft_tokens_cpu),
                int(m.num_actual_tokens),
                int(m.num_reqs),
                self.num_spec,
                self.use_spec_decode,
            )
        memo = GDNAttentionMetadataBuilder._memo
        if memo is not None and memo["key"] == key and aux_fullcg(memo):
            # [gdnmemo2] pure decode step (spec, full-cudagraph): only this group's state indices differ
            meta0, aux = memo["meta"], memo["aux"]
            bs, n = aux["batch_size"], aux["num_spec_decodes"]
            gidx = aux["gather_idx"]
            if gidx is not None:
                bt = torch.gather(m.block_table_tensor, 1, gidx)
            else:
                bt = mamba_get_block_table_tensor(m.block_table_tensor, m.seq_lens, self.kv_cache_spec,
                                                  self.vllm_config.cache_config.mamba_cache_mode)
            spec_state = bt[:, : self.num_spec + 1].index_select(0, aux["spec_idx"])
            self.spec_state_indices_tensor[:n].copy_(spec_state, non_blocking=True)
            if bs > n:
                self.spec_state_indices_tensor[n:bs].fill_(NULL_BLOCK_ID)
            GDNAttentionMetadataBuilder._gm2_hits += 1
            if GDNAttentionMetadataBuilder._gm2_hits % 20000 == 0:
                print("[gdnmemo2] fast hits=%d" % GDNAttentionMetadataBuilder._gm2_hits, flush=True)
            meta = dataclasses.replace(meta0, spec_state_indices_tensor=self.spec_state_indices_tensor[:bs])
            if _GM2_CHECK > 0 and GDNAttentionMetadataBuilder._gm2_checked < _GM2_CHECK:
                self._gm2_check(meta, common_prefix_len, common_attn_metadata, num_accepted_tokens, num_decode_draft_tokens_cpu, fast_build)
            return meta
        if memo is not None and memo["key"] == key:
            meta0, aux = memo["meta"], memo["aux"]
            bt = mamba_get_block_table_tensor(
                m.block_table_tensor,
                m.seq_lens,
                self.kv_cache_spec,
                self.vllm_config.cache_config.mamba_cache_mode,
            )
            if aux["spec"]:
                spec_state = bt[:, : self.num_spec + 1].index_select(0, aux["spec_idx"])
                non_spec_state = bt[:, 0].index_select(0, aux["non_spec_idx"])
            else:
                spec_state = None
                non_spec_state = bt[:, 0]
            prefill_state = (
                non_spec_state[aux["num_decodes"] :]
                if aux["split_non_spec"]
                else non_spec_state
            )
            GDNAttentionMetadataBuilder._memo_hits += 1
            if GDNAttentionMetadataBuilder._memo_hits % 5000 == 0:
                print(
                    "[gdnmemo] hits=%d" % GDNAttentionMetadataBuilder._memo_hits,
                    flush=True,
                )
            _meta = dataclasses.replace(
                meta0,
                spec_state_indices_tensor=spec_state,
                non_spec_state_indices_tensor=non_spec_state,
                prefill_state_indices=prefill_state,
            )
            if _GM2_PCHECK > 0 and GDNAttentionMetadataBuilder._gm2_pchecked < _GM2_PCHECK:
                GDNAttentionMetadataBuilder._gm2_pchecked += 1
                _ref = self._build_full(common_prefix_len, common_attn_metadata, num_accepted_tokens, num_decode_draft_tokens_cpu, fast_build)
                _bad = []
                for _f in dataclasses.fields(_ref):
                    _a, _b = getattr(_meta, _f.name), getattr(_ref, _f.name)
                    if isinstance(_b, torch.Tensor) or isinstance(_a, torch.Tensor):
                        if not (isinstance(_a, torch.Tensor) and isinstance(_b, torch.Tensor) and _a.shape == _b.shape and _a.dtype == _b.dtype and torch.equal(_a.cpu(), _b.cpu())):
                            _bad.append(_f.name)
                    elif _f.name != "nums_dict" and _a != _b:
                        _bad.append(_f.name)
                print("[gdnmemo2] PCHECK %d/%d %s (prefills=%d decodes=%d spec=%d)" % (GDNAttentionMetadataBuilder._gm2_pchecked, _GM2_PCHECK,
                      "MISMATCH " + ",".join(_bad) if _bad else "ok", _ref.num_prefills, _ref.num_decodes, _ref.num_spec_decodes), flush=True)
            return _meta
        GDNAttentionMetadataBuilder._step_seq += 1   # [gdn2] new step (or new batch composition)
        meta = self._build_full(
            common_prefix_len,
            common_attn_metadata,
            num_accepted_tokens,
            num_decode_draft_tokens_cpu,
            fast_build,
        )
        if ((not _GM2 or _GM2_PREFILL) and meta.num_prefills > 0) or (_GM2 and self._last_aux.get("fullcg_spec")):
            GDNAttentionMetadataBuilder._memo = dict(
                key=key,
                refs=(m.query_start_loc_cpu, num_accepted_tokens, num_decode_draft_tokens_cpu),
                meta=meta,
                aux=self._last_aux,
            )
        else:
            GDNAttentionMetadataBuilder._memo = None
        return meta

    def _build_full(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        num_accepted_tokens: torch.Tensor | None = None,
        num_decode_draft_tokens_cpu: torch.Tensor | None = None,
        fast_build: bool = False,
    ) -> GDNAttentionMetadata:
        m = common_attn_metadata
        spec_idx = non_spec_idx = None  # [gdnmemo]

        query_start_loc = m.query_start_loc
        query_start_loc_cpu = m.query_start_loc_cpu
        nums_dict, batch_ptr, token_chunk_offset_ptr = None, None, None
        _gidx = _gm2_gather_idx(m.seq_lens, self.kv_cache_spec, self.vllm_config.cache_config.mamba_cache_mode) if _GM2 else None  # [gdnmemo2]
        if _gidx is not None:
            block_table_tensor = torch.gather(m.block_table_tensor, 1, _gidx)
        else:
            block_table_tensor = mamba_get_block_table_tensor(
                m.block_table_tensor,
                m.seq_lens,
                self.kv_cache_spec,
                self.vllm_config.cache_config.mamba_cache_mode,
            )

        spec_sequence_masks_cpu: torch.Tensor | None = None
        if (
            not self.use_spec_decode
            or num_decode_draft_tokens_cpu is None
            or num_decode_draft_tokens_cpu[num_decode_draft_tokens_cpu >= 0]
            .sum()
            .item()
            == 0
        ):
            spec_sequence_masks = None
            num_spec_decodes = 0
        else:
            spec_sequence_masks_cpu = num_decode_draft_tokens_cpu >= 0
            num_spec_decodes = spec_sequence_masks_cpu.sum().item()
            if num_spec_decodes == 0:
                spec_sequence_masks = None
                spec_sequence_masks_cpu = None
            else:
                spec_sequence_masks = async_tensor_h2d(
                    spec_sequence_masks_cpu, device=query_start_loc.device
                )

        spec_first, num_spec_tokens = False, 0  # [gdn2]
        if spec_sequence_masks is None:
            num_decodes, num_prefills, num_decode_tokens, num_prefill_tokens = (
                split_decodes_and_prefills(m, decode_threshold=1)
            )
            num_spec_decode_tokens = 0
            spec_token_indx = None
            non_spec_token_indx = None
            spec_state_indices_tensor = None
            non_spec_state_indices_tensor = block_table_tensor[:, 0]
            spec_query_start_loc = None
            non_spec_query_start_loc = query_start_loc
            non_spec_query_start_loc_cpu = query_start_loc_cpu
            num_accepted_tokens = None
        else:
            query_lens = query_start_loc[1:] - query_start_loc[:-1]
            assert spec_sequence_masks_cpu is not None
            query_lens_cpu = query_start_loc_cpu[1:] - query_start_loc_cpu[:-1]
            # [syncfix] Indexing a CUDA tensor with a CPU bool mask forces a
            # blocking H2D copy (= device sync) on every spec-decode step. Build
            # the row indices on CPU once and move them asynchronously instead.
            spec_idx = async_tensor_h2d(
                torch.nonzero(spec_sequence_masks_cpu).squeeze(1),
                device=query_start_loc.device,
            )
            non_spec_idx = async_tensor_h2d(
                torch.nonzero(~spec_sequence_masks_cpu).squeeze(1),
                device=query_start_loc.device,
            )

            # Use CPU tensors to avoid CPU-GPU sync
            non_spec_query_lens_cpu = query_lens_cpu[~spec_sequence_masks_cpu]
            num_decodes = (non_spec_query_lens_cpu == 1).sum().item()
            # Exclude zero-length padded sequences from prefill count.
            num_zero_len = (non_spec_query_lens_cpu == 0).sum().item()
            num_prefills = non_spec_query_lens_cpu.size(0) - num_decodes - num_zero_len
            num_decode_tokens = num_decodes
            num_prefill_tokens = (
                non_spec_query_lens_cpu.sum().item() - num_decode_tokens
            )
            num_spec_decode_tokens = (
                query_lens_cpu.sum().item() - num_prefill_tokens - num_decode_tokens
            )
            # [gdn2] are the spec requests exactly the first num_spec_decodes requests of the batch?
            _k = int(num_spec_decodes)
            if _k > 0 and bool(spec_sequence_masks_cpu[:_k].all().item()) and not bool(
                spec_sequence_masks_cpu[_k:].any().item()
            ):
                spec_first = True
                num_spec_tokens = int(query_lens_cpu[:_k].sum().item())

            # num_decodes and num_spec_decodes are mutually exclusive.
            # Reclassify non-spec decodes as prefills when spec decodes
            # exist — the prefill kernel handles 1-token sequences with
            # initial state correctly, producing identical results.
            if num_decodes > 0 and num_spec_decodes > 0:
                num_prefills += num_decodes
                num_prefill_tokens += num_decode_tokens
                num_decodes = 0
                num_decode_tokens = 0

            if num_prefills == 0 and num_decodes == 0:
                spec_token_size = min(
                    num_spec_decodes * (self.num_spec + 1),
                    query_start_loc_cpu[-1].item(),
                )
                spec_token_indx = torch.arange(
                    spec_token_size,
                    dtype=torch.int32,
                    device=query_start_loc.device,
                )
                non_spec_token_indx = torch.empty(
                    0, dtype=torch.int32, device=query_start_loc.device
                )
                # Filter by spec_sequence_masks to exclude padded sequences
                spec_state_indices_tensor = block_table_tensor[
                    :, : self.num_spec + 1
                ].index_select(0, spec_idx)
                non_spec_state_indices_tensor = None
                # Padded sequences are always at the back, so the first
                # num_spec_decodes + 1 entries of query_start_loc already
                # contain the correct cumulative token counts.
                spec_query_start_loc = query_start_loc[: num_spec_decodes + 1]
                non_spec_query_start_loc = None
                non_spec_query_start_loc_cpu = None
            else:
                spec_token_masks = torch.repeat_interleave(
                    spec_sequence_masks,
                    query_lens,
                    output_size=query_start_loc_cpu[-1].item(),
                )
                index = torch.argsort(spec_token_masks, stable=True)
                num_non_spec_tokens = num_prefill_tokens + num_decode_tokens
                non_spec_token_indx = index[:num_non_spec_tokens]
                spec_token_indx = index[num_non_spec_tokens:]

                spec_state_indices_tensor = block_table_tensor[
                    :, : self.num_spec + 1
                ].index_select(0, spec_idx)
                non_spec_state_indices_tensor = block_table_tensor[:, 0].index_select(
                    0, non_spec_idx
                )

                spec_query_start_loc = torch.zeros(
                    num_spec_decodes + 1,
                    dtype=torch.int32,
                    device=query_start_loc.device,
                )
                torch.cumsum(
                    query_lens.index_select(0, spec_idx),
                    dim=0,
                    out=spec_query_start_loc[1:],
                )
                non_spec_query_start_loc = torch.zeros(
                    query_lens.size(0) - num_spec_decodes + 1,
                    dtype=torch.int32,
                    device=query_start_loc.device,
                )
                torch.cumsum(
                    query_lens.index_select(0, non_spec_idx),
                    dim=0,
                    out=non_spec_query_start_loc[1:],
                )
                non_spec_query_start_loc_cpu = torch.zeros(
                    query_lens_cpu.size(0) - num_spec_decodes + 1,
                    dtype=torch.int32,
                )
                torch.cumsum(
                    query_lens_cpu[~spec_sequence_masks_cpu],
                    dim=0,
                    out=non_spec_query_start_loc_cpu[1:],
                )

            assert num_accepted_tokens is not None
            num_accepted_tokens = num_accepted_tokens.index_select(0, spec_idx)

        prefill_query_start_loc_cpu = None  # [ptail]
        chunk_indices: torch.Tensor | None = None
        chunk_offsets: torch.Tensor | None = None
        prefill_query_start_loc: torch.Tensor | None = None
        prefill_state_indices: torch.Tensor | None = None
        prefill_has_initial_state: torch.Tensor | None = None
        if num_prefills > 0:
            # In a mixed non-spec batch, decodes are peeled off to the recurrent
            # kernel (decode-first front slice), so build chunk metadata from the
            # rebased prefill-only cu_seqlens; otherwise use the full non-spec one.
            # _forward_core keys off the same condition, so they agree.
            if spec_sequence_masks is None and num_decodes > 0:
                assert non_spec_query_start_loc is not None
                assert non_spec_query_start_loc_cpu is not None
                assert non_spec_state_indices_tensor is not None
                prefill_query_start_loc = (
                    non_spec_query_start_loc[num_decodes:] - num_decode_tokens
                )
                prefill_query_start_loc_cpu = (
                    non_spec_query_start_loc_cpu[num_decodes:] - num_decode_tokens
                )
                prefill_state_indices = non_spec_state_indices_tensor[num_decodes:]
            else:
                prefill_query_start_loc = non_spec_query_start_loc
                prefill_query_start_loc_cpu = non_spec_query_start_loc_cpu
                prefill_state_indices = non_spec_state_indices_tensor

            chunk_indices, chunk_offsets = self._build_chunk_metadata(
                prefill_query_start_loc,
                prefill_query_start_loc_cpu,
                query_start_loc.device,
            )

        # [ptail] rows of non-spec / prefill sequences (CPU, cheap)
        _nr = int(m.num_reqs)
        _qlc = query_start_loc_cpu[1:_nr + 1] - query_start_loc_cpu[:_nr]
        if spec_sequence_masks_cpu is None:
            nonspec_rows = list(range(_nr))
            prefill_rows = list(range(num_decodes, _nr)) if num_prefills > 0 else []
        else:
            nonspec_rows = [r for r in torch.nonzero(~spec_sequence_masks_cpu[:_nr]).squeeze(1).tolist() if int(_qlc[r]) > 0]
            prefill_rows = list(nonspec_rows)  # non-spec decodes are reclassified as prefills when spec decodes exist
        _pqsl_cpu = prefill_query_start_loc_cpu if num_prefills > 0 else None

        if num_prefills > 0:
            context_lens_tensor = m.compute_num_computed_tokens()
            has_initial_state = context_lens_tensor > 0
            if spec_sequence_masks_cpu is not None:
                has_initial_state = has_initial_state.index_select(0, non_spec_idx)
                assert non_spec_query_start_loc_cpu is not None
            nums_dict, batch_ptr, token_chunk_offset_ptr = (
                compute_causal_conv1d_metadata(
                    non_spec_query_start_loc_cpu,
                    device=query_start_loc.device,
                )
            )
            if spec_sequence_masks is None and num_decodes > 0:
                prefill_has_initial_state = has_initial_state[num_decodes:]
            else:
                prefill_has_initial_state = has_initial_state
        else:
            has_initial_state = None

        # Function code counted on either presency non-spec decode or spec decode,
        # but not both.
        assert not (num_decodes > 0 and num_spec_decodes > 0), (
            f"num_decodes: {num_decodes}, num_spec_decodes: {num_spec_decodes}"
        )

        # Prepare per-request tensors for cudagraph. m.num_actual_tokens is
        # token-padded for FULL graph replay, but the GDN state/query/accepted
        # metadata below is indexed by request.
        batch_size = m.num_reqs
        _fullcg_spec = (  # [gdnmemo2]
            self.use_full_cuda_graph
            and num_prefills == 0
            and num_decodes == 0
            and num_spec_decodes <= self.decode_cudagraph_max_bs
            and num_spec_decode_tokens <= self.decode_cudagraph_max_bs
        )

        if _fullcg_spec:
            assert spec_sequence_masks is not None
            self.spec_state_indices_tensor[:num_spec_decodes].copy_(
                spec_state_indices_tensor, non_blocking=True
            )
            spec_state_indices_tensor = self.spec_state_indices_tensor[:batch_size]
            spec_state_indices_tensor[num_spec_decodes:].fill_(NULL_BLOCK_ID)

            self.spec_sequence_masks[:num_spec_decodes].copy_(
                spec_sequence_masks[:num_spec_decodes], non_blocking=True
            )
            spec_sequence_masks = self.spec_sequence_masks[:batch_size]
            spec_sequence_masks[num_spec_decodes:].fill_(False)

            assert non_spec_token_indx is not None and spec_token_indx is not None
            self.non_spec_token_indx[: non_spec_token_indx.size(0)].copy_(
                non_spec_token_indx, non_blocking=True
            )
            non_spec_token_indx = self.non_spec_token_indx[
                : non_spec_token_indx.size(0)
            ]

            self.spec_token_indx[: spec_token_indx.size(0)].copy_(
                spec_token_indx, non_blocking=True
            )
            spec_token_indx = self.spec_token_indx[: spec_token_indx.size(0)]

            self.spec_query_start_loc[: num_spec_decodes + 1].copy_(
                spec_query_start_loc, non_blocking=True
            )
            spec_num_query_tokens = spec_query_start_loc[-1]  # type: ignore[index]
            spec_query_start_loc = self.spec_query_start_loc[: batch_size + 1]
            spec_query_start_loc[num_spec_decodes + 1 :].fill_(spec_num_query_tokens)

            self.num_accepted_tokens[:num_spec_decodes].copy_(
                num_accepted_tokens, non_blocking=True
            )
            num_accepted_tokens = self.num_accepted_tokens[:batch_size]
            num_accepted_tokens[num_spec_decodes:].fill_(1)

        if (
            self.use_full_cuda_graph
            and num_prefills == 0
            and num_spec_decodes == 0
            and num_decodes <= self.decode_cudagraph_max_bs
        ):
            self.non_spec_state_indices_tensor[:num_decodes].copy_(
                non_spec_state_indices_tensor, non_blocking=True
            )
            non_spec_state_indices_tensor = self.non_spec_state_indices_tensor[
                :batch_size
            ]
            non_spec_state_indices_tensor[num_decodes:].fill_(NULL_BLOCK_ID)

            self.non_spec_query_start_loc[: num_decodes + 1].copy_(
                non_spec_query_start_loc, non_blocking=True
            )
            non_spec_num_query_tokens = non_spec_query_start_loc[-1]  # type: ignore[index]
            non_spec_query_start_loc = self.non_spec_query_start_loc[: batch_size + 1]
            non_spec_query_start_loc[num_decodes + 1 :].fill_(non_spec_num_query_tokens)

        self._last_aux = dict(  # [gdnmemo]
            spec=spec_sequence_masks is not None,
            spec_idx=spec_idx,
            non_spec_idx=non_spec_idx,
            split_non_spec=(spec_sequence_masks is None and num_decodes > 0),
            num_decodes=num_decodes,
            fullcg_spec=bool(_fullcg_spec and spec_sequence_masks is not None and spec_idx is not None),  # [gdnmemo2]
            batch_size=int(batch_size),
            num_spec_decodes=int(num_spec_decodes),
            gather_idx=_gidx,
        )
        attn_metadata = GDNAttentionMetadata(
            num_prefills=num_prefills,
            num_prefill_tokens=num_prefill_tokens,
            num_decodes=num_decodes,
            num_decode_tokens=num_decode_tokens,
            num_spec_decodes=num_spec_decodes,
            num_spec_decode_tokens=num_spec_decode_tokens,
            num_actual_tokens=m.num_actual_tokens,
            has_initial_state=has_initial_state,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets,
            prefill_query_start_loc=prefill_query_start_loc,
            prefill_state_indices=prefill_state_indices,
            prefill_has_initial_state=prefill_has_initial_state,
            spec_query_start_loc=spec_query_start_loc,
            non_spec_query_start_loc=non_spec_query_start_loc,
            spec_state_indices_tensor=spec_state_indices_tensor,
            non_spec_state_indices_tensor=non_spec_state_indices_tensor,
            spec_sequence_masks=spec_sequence_masks,
            spec_token_indx=spec_token_indx,
            non_spec_token_indx=non_spec_token_indx,
            num_accepted_tokens=num_accepted_tokens,
            nums_dict=nums_dict,
            batch_ptr=batch_ptr,
            token_chunk_offset_ptr=token_chunk_offset_ptr,
            spec_first=spec_first,
            num_spec_tokens=num_spec_tokens,
            nonspec_rows=nonspec_rows,
            prefill_rows=prefill_rows,
            non_spec_query_start_loc_cpu=non_spec_query_start_loc_cpu,
            prefill_query_start_loc_cpu=_pqsl_cpu,
        )
        return attn_metadata

    def build_for_cudagraph_capture(
        self, common_attn_metadata: CommonAttentionMetadata
    ):
        """
        This method builds the metadata for full cudagraph capture.
        Currently, only decode is supported for full cudagraphs with Mamba.
        """
        m = common_attn_metadata

        assert (
            m.num_reqs <= self.decode_cudagraph_max_bs
            and m.num_actual_tokens <= self.decode_cudagraph_max_bs
        ), (
            f"GDN only supports decode-only full CUDAGraph capture. "
            f"Make sure batch size ({m.num_reqs}) <= "
            f"cudagraph capture sizes ({self.decode_cudagraph_max_bs}), "
            f"and number of tokens ({m.num_actual_tokens}) <= "
            f"cudagraph capture sizes ({self.decode_cudagraph_max_bs})."
        )

        num_accepted_tokens = torch.diff(m.query_start_loc)
        num_decode_draft_tokens_cpu = (num_accepted_tokens - 1).cpu()

        return self.build(0, m, num_accepted_tokens, num_decode_draft_tokens_cpu)
