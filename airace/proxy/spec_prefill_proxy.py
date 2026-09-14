#!/usr/bin/env python3
"""Speculative-prefill proxy: an OpenAI-compatible front end that prunes long messages before vLLM sees them.

Every user or tool message of at least ``PRUNE_MIN_TOKENS`` tokens is reduced to a ``KEEP_RATIO`` fraction
of itself, scored by a small model, keeping the first ``HEAD_TOKENS`` and last ``TAIL_TOKENS`` tokens
intact. The decision is a pure function of the message content and is cached under ``sha256(message)``, so
a later turn of the same conversation that re-sends the message gets byte-identical pruned text and vLLM's
prefix cache still hits. Everything else (system messages, assistant turns, tool definitions, streaming,
the reasoning parser) passes through untouched.

Run it inside the vLLM image, which already has torch, transformers and aiohttp:

    BACKEND=http://127.0.0.1:8001 PORT=8000 KEEP_RATIO=0.2 SCORER=attn python3 spec_prefill_proxy.py

``GET /prune_stats`` returns the counters (requests, messages pruned, tokens in/kept, scorer time, cache
hits, fallbacks). ``KEEP_RATIO=1`` makes the proxy a pass-through, which is the control condition.

Scoring (SCORER)
    attn   the shipped one: a small model (SCORER_MODEL, first ATTN_LAYERS layers only) scores each unit
           of the message by the attention from a constructed "query" to the unit's tokens, SpecPrefill
           style. The query is the first user message, the preceding assistant turn and up to three
           following messages; when the message being cut is itself the last one, the query is its own
           last QUERY_SELF_TAIL characters, because that is where the question usually sits. Without that
           the scorer only ever sees the opening of a document: RULER niah_multikey_1 @32k went 100 -> 54
           at KEEP 0.5 and -> 40 at 0.3 before this was fixed.
    lm     surprisal from the same small model (LLMLingua style)
    zlib   compression-ratio heuristic, no GPU
    len    keep the longest units; none = disabled

Units are lines or sentences (UNIT=line|sentence|auto). After the top units are kept, a BM25 **refill**
pass restores anchor units that scored low but are lexically essential: when the last message of a request
is a short user message (a new question), the units already cut from earlier messages are scored against
it with BM25 and the best ones (plus REFILL_CTX neighbours, up to REFILL_TOKENS tokens) are inserted as a
short "restored excerpt" message immediately before the question. The frozen cut itself is never rewritten,
so the prefix cache survives; only the turn that asks a question pays for the extra prefill. This exists
because the cut is frozen against the *first* question: internal QA at KEEP 0.3 answered 91 % of first
questions but only 47 % / 62 % of the second and third.

Environment
    BACKEND, PORT, KEEP_RATIO, PRUNE_MIN_TOKENS, HEAD_TOKENS, TAIL_TOKENS, PRUNE_ROLES, UNIT, LOG
    SCORER, SCORER_MODEL, TARGET_TOKENIZER
    ATTN_LAYERS, ATTN_QTOK, ATTN_WINDOW, ATTN_BATCH, ATTN_POOL
    QUERY_SELF_HEAD, QUERY_SELF_TAIL
    REFILL_TOKENS (0 = off), REFILL_ROLES, REFILL_CTX, REFILL_QUERY_CHARS, REFILL_MAX_QUERY_CHARS,
    REFILL_MAX_LINES, REFILL_ALPHA_MIN, REFILL_MIN_SCORE, REFILL_KEPT_RATIO, REFILL_CODE_PUNCT_MAX,
    REFILL_MIN_WORDS, REFILL_BLOCK_MAX, REFILL_MAX_ANCHORS
    SC_*  (scorer speed, all lossless - see below)

Scorer speed switches. Each one is verified to leave the cut byte-identical; the regression suite is
17 recorded cases compared byte by byte. Together they took the scorer from 255 ms to about 31 ms per cut
message under load, which matters because that time sits directly on top of a 100 ms TTFT scoring floor.

    SC_ASYNC   queue every GPU kernel first, count the 27B tokens on the CPU while the GPU runs, sync once
    SC_SPEC    queue the GPU work before the exact 27B token count is known, when the 0.5B count already
               exceeds SC_SPEC x PRUNE_MIN_TOKENS (the result is dropped if the message turns out short)
    SC_TRIM    skip the forward of the last scored layer and the final norm - only the hidden state going
               *into* that layer is needed, which is the previous layer's output, bit for bit
    SC_NOPACK  skip the packed-sequence check of transformers (find_packed_sequence_indices calls .max(),
               a GPU sync on every forward, and always returns None for one sequence per row)
    SC_THREADS tokenize with the 27B tokenizer in two threads with two instances, next to the GPU work
    SC_SCALE_TOK       estimate per-unit 27B token counts from the 0.5B ones instead of tokenizing each unit
    SC_TERMS_ON_DEMAND compute BM25 terms only when a refill actually happens (about 1 request in 500)
    SC_LAZY_TERMS      compute them in a background thread after the response has been returned
    SC_GC              gc.freeze() after warm-up and a high gen-2 threshold
    SC_GRAPH   run the forward and the attention scoring inside a fixed-shape CUDA graph. Every message has
               a different (window, query) shape, so cuDNN SDPA rebuilt its plan and cuBLASLt re-picked a
               kernel on every call - about 40 ms per forward (17 ms for a repeated shape versus 55-70 ms
               for a new one). Rows are the window plus the query padded to ATTN_WINDOW + ATTN_QTOK; the
               attention is causal, so the padding cannot affect a real row. One graph per batch size
               1..ATTN_BATCH, captured once at start-up (about 1 s, 1.7 GB in a shared pool). The scores
               match the eager path to about 1e-6 for the same batch. This requires patching
               transformers' ``is_tracing``: it treats stream capture as tracing, builds a 4-D mask, and
               that path is 3.4x slower in cuDNN and rejected by flash attention. A capture or replay
               error falls back to eager automatically (counter ``v5_graph_fallback``).
    SC_GRAPH_HCHUNK  head groups per logits chunk, to bound the temporary memory
    SC_GRAPH_TAIL    bucket sizes for the final (short) window, so it does not pad to the full ATTN_WINDOW;
                     empty = off, which is what was benchmarked
    SC_SDPA    force an SDPA backend (cudnn|flash|"")
"""

import asyncio
import hashlib
import json
import os
import re
import time
import zlib

import numpy as np
from concurrent.futures import ThreadPoolExecutor

_ID_RE = re.compile(r"\d|[A-Z]{2,}[-_0-9A-Z]*|[/\\][\w.-]+|`|[=:]\s*\S")   # so, ma in hoa, duong dan, code

import aiohttp
from aiohttp import web

BACKEND = os.environ.get("BACKEND", "http://127.0.0.1:8001")
PORT = int(os.environ.get("PORT", "8000"))
KEEP_RATIO = float(os.environ.get("KEEP_RATIO", "0.5"))
PRUNE_MIN_TOKENS = int(os.environ.get("PRUNE_MIN_TOKENS", "4096"))
HEAD_TOKENS = int(os.environ.get("HEAD_TOKENS", "256"))
TAIL_TOKENS = int(os.environ.get("TAIL_TOKENS", "512"))
SCORER = os.environ.get("SCORER", "attn")
SCORER_MODEL = os.environ.get("SCORER_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
TARGET_TOKENIZER = os.environ.get("TARGET_TOKENIZER", "/models/Qwen3.8-27B-FP8")
UNIT = os.environ.get("UNIT", "auto")
LOG = os.environ.get("LOG", "1") == "1"
ROLES = set(os.environ.get("PRUNE_ROLES", "user,tool").split(","))
ATTN_LAYERS = [int(x) for x in os.environ.get("ATTN_LAYERS", "6,9,12,15").split(",") if x.strip()]
ATTN_QTOK = int(os.environ.get("ATTN_QTOK", "256"))
ATTN_WINDOW = int(os.environ.get("ATTN_WINDOW", "8192"))
ATTN_BATCH = int(os.environ.get("ATTN_BATCH", "4"))
ATTN_POOL = int(os.environ.get("ATTN_POOL", "0"))
# --- v3 (scorer nhanh hon, cung ket qua) ---
SC_ASYNC = os.environ.get("SC_ASYNC", "1") == "1"          # xep GPU truoc, dem token 27B trong luc GPU chay, sync 1 lan
SC_SPEC = float(os.environ.get("SC_SPEC", "1.25"))        # >0: xep GPU truoc n_tokens(27B) khi token 0.5B >= SC_SPEC x MIN; 0 = tat
SC_TRIM = os.environ.get("SC_TRIM", "1") == "1"            # bo forward tang cuoi duoc cham + norm cuoi
SC_LAZY_TERMS = os.environ.get("SC_LAZY_TERMS", "1") == "1"  # BM25 term/df cho refill tinh o thread nen
SC_NOPACK = os.environ.get("SC_NOPACK", "1") == "1"        # bo kiem tra packed-sequence cua HF (find_packed_sequence_indices: .max()==0 -> sync GPU moi forward; voi 1 chuoi/hang luon None)
SC_THREADS = os.environ.get("SC_THREADS", "1") == "1"      # dem token 27B (ca van ban + tung don vi) o 2 thread rieng, 2 instance tokenizer rieng, song song voi tok_s + xep GPU
# v4 (duc-lab-10-9): SC_SCALE_TOK (bo tokenizer 27B tung don vi, uoc tu 0.5B), SC_TERMS_ON_DEMAND (khong tinh BM25 term nen), SC_GC (gc.freeze + nguong gen2 cao)
SC_SCALE_TOK = os.environ.get("SC_SCALE_TOK", "1") == "1"
SC_TERMS_ON_DEMAND = os.environ.get("SC_TERMS_ON_DEMAND", "1") == "1"
SC_GC = os.environ.get("SC_GC", "0") == "1"
# v5: CUDA graph cho scorer (xem dau file). SC_GRAPH_HCHUNK: so nhom head khi tinh logits [B,H/hc,Qm,W] fp32 (giam bo nho tam). SC_SDPA: ep backend SDPA (cudnn|flash|"").
SC_GRAPH = os.environ.get("SC_GRAPH", "1") == "1"
SC_GRAPH_HCHUNK = int(os.environ.get("SC_GRAPH_HCHUNK", "2"))
# v5.1: cua so CUOI (ngan hon ATTN_WINDOW, luon 1 hang) dung graph B=1 voi cua so bucket nho nhat >= wl -> bot GPU pad (13k: cua so 4.8k chay 8.4k -> 6.1k). "" = tat.
SC_GRAPH_TAIL = [int(x) for x in os.environ.get("SC_GRAPH_TAIL", "").split(",") if x.strip()]   # mac dinh TAT (ban bench best109_p5l69 khong co); bat: "2048,4096,6144"
SC_SDPA = os.environ.get("SC_SDPA", "")
import gc      # gom hang xom: diem don vi = max trong +-POOL don vi (giu ngu canh lien tuc)
# --- v2 ---
# Query cho scorer khi message user dang cat CHINH LA message cuoi: dau ngan (huong dan nhiem vu) + duoi ngan (cau hoi).
# unit_attention lay TRUNG BINH attention tren 256 token query cuoi -> query phai NGAN va dung phan mo ta nhiem vu, khong duoc lan
# vao noi dung: v2.0 dung duoi 1500 ky tu (chua ~200 token noi dung) lam RULER niah_multivalue 98 -> 41, vt 96 -> 68 @32k KEEP 0.3.
# Cu (prune_proxy.py) = HEAD 1500 + TAIL 0. v2.1 mac dinh HEAD 500 + TAIL 300.
QUERY_SELF_HEAD = int(os.environ.get("QUERY_SELF_HEAD", "500"))
QUERY_SELF_TAIL = int(os.environ.get("QUERY_SELF_TAIL", "300"))
REFILL_TOKENS = int(os.environ.get("REFILL_TOKENS", "768"))
REFILL_ROLES = set(x for x in os.environ.get("REFILL_ROLES", "user").split(",") if x)
REFILL_CTX = int(os.environ.get("REFILL_CTX", "1"))
REFILL_QUERY_CHARS = int(os.environ.get("REFILL_QUERY_CHARS", "2000"))
# v2.2 GATE HINH DANG cua "cau hoi" (bench BTC keep03_v2: refill ban 333/477 request, 295 la user message NHIEU DONG = tool output dan vao,
# 16 code 1 dong, chi 4 co '?'; kv computed 2.9k -> 7.8k token/request, ERS 0.8404 -> 0.7266). Cau hoi that: ngan, it dong, chu cai nhieu.
REFILL_MAX_QUERY_CHARS = int(os.environ.get("REFILL_MAX_QUERY_CHARS", "600"))
REFILL_MAX_LINES = int(os.environ.get("REFILL_MAX_LINES", "2"))
REFILL_ALPHA_MIN = float(os.environ.get("REFILL_ALPHA_MIN", "0.6"))        # ti le chu cai / ky tu khong trang
REFILL_REQUIRE_QMARK = os.environ.get("REFILL_REQUIRE_QMARK", "0") == "1"
# v2.2 GATE LIEN QUAN: chi nap don vi DA CAT co diem BM25 > max(REFILL_MIN_SCORE, REFILL_KEPT_RATIO x diem cao nhat cua don vi DANG GIU)
# -> khong nap khi noi dung dang giu da khop cau hoi tot bang/hon; khong nap khi cau hoi chi khop tu pho bien.
REFILL_MIN_SCORE = float(os.environ.get("REFILL_MIN_SCORE", "2.0"))
REFILL_KEPT_RATIO = float(os.environ.get("REFILL_KEPT_RATIO", "0.5"))
REFILL_CODE_PUNCT_MAX = float(os.environ.get("REFILL_CODE_PUNCT_MAX", "0.03"))   # ti le ky tu (){}[]=;<>|$\ -> code/log, khong phai cau hoi
REFILL_MIN_WORDS = int(os.environ.get("REFILL_MIN_WORDS", "3"))
# v2.3: moi don vi "mo neo" (qua gate) duoc mo rong thanh KHOI: REFILL_CTX dong phia tren + cac dong phia duoi toi dong trong hoac REFILL_BLOCK_MAX dong
# (signature ham nhieu dong, gia tri mac dinh, than ham); toi da REFILL_MAX_ANCHORS mo neo de ngan sach khong bi chia vun.
# v2.2 chi lay +-1 dong -> refill trung binh 43 token/luot trong qab, nparams 52 %.
REFILL_BLOCK_MAX = int(os.environ.get("REFILL_BLOCK_MAX", "12"))
REFILL_MAX_ANCHORS = int(os.environ.get("REFILL_MAX_ANCHORS", "8"))
REFILL_HEADER = os.environ.get("REFILL_HEADER",
    "The following excerpts from earlier messages were omitted for length and are restored here because they look relevant to the next message.\n")

_PROF_KEYS = ("p_split", "p_tok_s", "p_launch", "p_wait_total", "p_wait_units", "p_collect", "p_select", "p_n")


def _p(k, t0):
    """Cong thoi gian buoc k (ms). Chi CPU wall-time, khong sync GPU."""
    _stats[k] = _stats.get(k, 0.0) + (time.time() - t0) * 1000


_stats = {"requests": 0, "pruned_msgs": 0, "cache_hits": 0, "tokens_in": 0, "tokens_kept": 0, "score_ms": 0.0, "proxy_ms": 0.0, "scorer_fallback": 0,
          "refill_calls": 0, "refill_msgs": 0, "refill_units": 0, "refill_tokens": 0, "refill_ms": 0.0}
_cache: dict[str, str] = {}          # sha256(content) -> pruned content
_units: dict[str, tuple] = {}        # v2: sha256(content) -> (units, n_units, keep_set, docs, df, avgdl) de refill (docs/df tinh san luc cat)
_refill_executor = ThreadPoolExecutor(max_workers=2)   # v2.2: BM25 la CPU, chay ngoai event loop va ngoai thread scorer GPU
# scorer lm dung GPU -> tuan tu; zlib/len la CPU (zlib + tokenizer Rust nha GIL) -> 4 thread de chiu concurrency cao
_executor = ThreadPoolExecutor(max_workers=1 if SCORER in ("lm", "attn") else int(os.environ.get("PRUNE_WORKERS", "4")))


def _log(msg):
    if LOG:
        print("[prune] " + msg, flush=True)


# ----------------------------------------------------------------------------- scorer
class Scorer:
    def __init__(self):
        import torch
        from transformers import AutoTokenizer
        self.torch = torch
        self.tok_t = AutoTokenizer.from_pretrained(TARGET_TOKENIZER, trust_remote_code=True)
        self.tok_t2 = AutoTokenizer.from_pretrained(TARGET_TOKENIZER, trust_remote_code=True) if SC_THREADS else self.tok_t   # v3: instance rieng cho thread 2 (PyO3 khong cho muon &mut dong thoi)
        self._tpool = ThreadPoolExecutor(max_workers=2) if SC_THREADS else None
        self._pins: list = []                                     # v3: bo dem pinned theo chi so batch, cap 1 lan, dung lai (collect sync truoc message sau)
        self.lm = None
        self._hid = {}
        if SCORER in ("lm", "attn"):
            from transformers import AutoModelForCausalLM
            self.tok_s = AutoTokenizer.from_pretrained(SCORER_MODEL)
            self.lm = AutoModelForCausalLM.from_pretrained(SCORER_MODEL, torch_dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
            torch.manual_seed(0)
            if SCORER == "attn":
                L = max(ATTN_LAYERS) + 1
                full = list(self.lm.model.layers)
                self._score_layers = {li: full[li] for li in ATTN_LAYERS}   # v3: q_proj/k_proj/input_layernorm cua tang cham, ke ca tang bi cat khoi forward
                if SC_NOPACK:
                    import transformers.masking_utils as _mu
                    _mu.find_packed_sequence_indices = lambda position_ids: None   # v3: moi hang = 1 chuoi lien tuc -> ket qua that luon None; ban goc .max()==0 sync GPU moi forward
                if SC_TRIM and L >= 2:
                    self.lm.model.layers = self.lm.model.layers[:L - 1]      # v3: khong forward tang L-1 (chi can hidden VAO no = output tang L-2) va norm cuoi
                    self.lm.model.norm = torch.nn.Identity()
                    for li in ATTN_LAYERS:
                        if li == L - 1:
                            full[L - 2].register_forward_hook(self._mk_out_hook(li))
                        else:
                            self.lm.model.layers[li].register_forward_pre_hook(self._mk_hook(li), with_kwargs=True)
                else:
                    self.lm.model.layers = self.lm.model.layers[:L]          # chi can toi layer cuoi duoc cham -> bot compute
                    for li in ATTN_LAYERS:
                        self.lm.model.layers[li].register_forward_pre_hook(self._mk_hook(li), with_kwargs=True)
            try:
                t0 = time.time()
                if SCORER == "attn":
                    self.unit_attention(["warm up line number %d of the scorer\n" % i for i in range(400)], "which line mentions number 123?")
                else:
                    self.unit_surprisal(["warm up line number %d of the scorer" % i for i in range(400)])
                torch.cuda.synchronize()
                _log("warm-up scorer %.0f ms" % ((time.time() - t0) * 1000))
            except Exception as e:  # noqa: BLE001
                _log("warm-up scorer loi: %r" % (e,))
        self._graphs = {}
        self._gstage: list = []
        self._tail_buckets: list = []
        if SCORER == "attn" and self.lm is not None and SC_GRAPH:
            try:
                import transformers.masking_utils as _mu
                _mu.is_tracing = lambda t=None: torch.jit.is_tracing() or isinstance(t, torch.fx.Proxy)   # v5: bo dieu kien "CUDA stream capturing" (padding_mask=None -> khong co sync)
                if SC_SDPA in ("cudnn", "flash"):
                    torch.backends.cuda.enable_cudnn_sdp(SC_SDPA == "cudnn"); torch.backends.cuda.enable_flash_sdp(SC_SDPA == "flash"); torch.backends.cuda.enable_mem_efficient_sdp(False)
                t0 = time.time()
                self._graph_capture()
                torch.cuda.synchronize()
                r0 = torch.cuda.memory_reserved() / 2**20
                torch.cuda.empty_cache()                                   # v5: tra khoi cache cua warm-up eager (pool graph rieng, khong bi anh huong) -> bot ~0.5-1 GB GPU
                _log("v5: CUDA graph (B,W)=%s capture %.0f ms | mem reserved %.0f -> %.0f MiB sau empty_cache" % (sorted(self._graphs), (time.time() - t0) * 1000, r0, torch.cuda.memory_reserved() / 2**20))
            except Exception as e:  # noqa: BLE001
                _log("v5: capture CUDA graph loi %r -> eager" % (e,)); self._graphs = {}; torch.cuda.empty_cache()
        _log("scorer=%s model=%s target_tok=%s" % (SCORER, SCORER_MODEL if self.lm is not None else "-", TARGET_TOKENIZER))

    # ------------------------------------------------------------ v5: CUDA graph
    def _graph_compute(self, B, W, ids, qidx, kmask, qw, wl_f):
        """cung phep tinh voi _attn_launch_eager cho 1 batch nhung hinh co dinh [B, S=W+Qm] (W = ATTN_WINDOW hoac bucket cua so cuoi);
        moi thu phu thuoc wl/Qn la tensor (qidx, kmask, qw, wl_f)."""
        torch = self.torch
        from transformers.models.qwen2.modeling_qwen2 import rotate_half
        model = self.lm.model
        Qm = ATTN_QTOK
        S = W + Qm
        with torch.inference_mode():
            self._hid.clear()
            model(input_ids=ids, use_cache=False)
            pos = torch.arange(S, device=ids.device)[None, :].expand(B, S)
            acc = torch.zeros((B, W), dtype=torch.float32, device=ids.device)
            for li in ATTN_LAYERS:
                layer = self._score_layers[li]
                at = layer.self_attn
                h = layer.input_layernorm(self._hid[li])                                   # [B,S,D]
                cos, sin = model.rotary_emb(h, pos)
                H = getattr(at, "num_heads", None) or at.config.num_attention_heads
                KVH = getattr(at, "num_key_value_heads", None) or at.config.num_key_value_heads
                hd = getattr(at, "head_dim", None) or (h.shape[-1] // H)
                hq = h.index_select(1, qidx)                                             # hang cau hoi (j<Qn: wl+j; con lai hang cuoi, trong so 0)
                q = at.q_proj(hq).view(B, Qm, H, hd).transpose(1, 2)                     # [B,H,Qm,hd]
                k = at.k_proj(h[:, :W]).view(B, W, KVH, hd).transpose(1, 2)              # [B,KVH,W,hd] chi cot cua so
                cq, sq = cos.index_select(1, qidx).unsqueeze(1), sin.index_select(1, qidx).unsqueeze(1)
                q = q * cq + rotate_half(q) * sq
                k = k * cos[:, :W].unsqueeze(1) + rotate_half(k) * sin[:, :W].unsqueeze(1)
                k = k.repeat_interleave(H // KVH, dim=1)                                 # [B,H,W,hd]
                step = max(1, -(-H // SC_GRAPH_HCHUNK))
                acc_l = torch.zeros((B, W), dtype=torch.float32, device=ids.device)
                for h0 in range(0, H, step):
                    logits = torch.matmul(q[:, h0:h0 + step], k[:, h0:h0 + step].transpose(-1, -2)).float() / (hd ** 0.5)   # [B,hc,Qm,W]
                    logits += kmask                                                      # cot >= wl: -inf
                    p = torch.softmax(logits, dim=-1)
                    p *= qw[None, None, :, None]                                         # hang j<Qn: 1/Qn, con lai 0
                    acc_l += p.sum(dim=(1, 2))
                    del logits, p
                acc += acc_l * (1.0 / H)                                                 # = softmax(...).mean(dim=(1,2)) cua eager
                del q, k, h, hq, acc_l
            acc *= wl_f                                                                  # chuan ve 1/token nhu eager (x wl)
            acc[:, :2] = 0.0
            acc /= len(ATTN_LAYERS)
            self._hid.clear()
            return acc

    def _graph_capture(self):
        torch = self.torch
        pool = torch.cuda.graph_pool_handle()
        shapes = [(B, ATTN_WINDOW) for B in range(ATTN_BATCH, 0, -1)]                  # lon truoc (pool chung, nhu vLLM)
        shapes += [(1, Wb) for Wb in sorted(set(SC_GRAPH_TAIL), reverse=True) if 0 < Wb < ATTN_WINDOW]   # v5.1: bucket cua so cuoi
        for B, W in shapes:
            S = W + ATTN_QTOK
            ids = torch.zeros((B, S), dtype=torch.long, device="cuda")
            qidx = torch.zeros(ATTN_QTOK, dtype=torch.long, device="cuda")
            kmask = torch.zeros(W, dtype=torch.float32, device="cuda")
            qw = torch.full((ATTN_QTOK,), 1.0 / ATTN_QTOK, dtype=torch.float32, device="cuda")
            wl_f = torch.full((), float(W), dtype=torch.float32, device="cuda")
            st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(st):
                for _ in range(2):
                    self._graph_compute(B, W, ids, qidx, kmask, qw, wl_f)               # warm-up (plan cuDNN/cuBLASLt cho hinh nay) truoc capture
            torch.cuda.current_stream().wait_stream(st)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=pool):
                acc = self._graph_compute(B, W, ids, qidx, kmask, qw, wl_f)
            self._graphs[(B, W)] = dict(g=g, ids=ids, qidx=qidx, kmask=kmask, qw=qw, wl_f=wl_f, acc=acc, S=S, W=W)
        self._tail_buckets = sorted(Wb for (B, Wb) in self._graphs if B == 1 and Wb < ATTN_WINDOW)

    def _graph_stage(self, bi):
        """bo dem pinned cho batch thu bi (ids + qidx + kmask + qw + wl); cap 1 lan; an toan vi collect() sync truoc message ke tiep."""
        torch = self.torch
        while len(self._gstage) <= bi:
            self._gstage.append(dict(ids=torch.zeros((ATTN_BATCH, ATTN_WINDOW + ATTN_QTOK), dtype=torch.long).pin_memory(),
                                     qidx=torch.zeros(ATTN_QTOK, dtype=torch.long).pin_memory(), kmask=torch.zeros(ATTN_WINDOW, dtype=torch.float32).pin_memory(),
                                     qw=torch.zeros(ATTN_QTOK, dtype=torch.float32).pin_memory(), wl_f=torch.zeros((), dtype=torch.float32).pin_memory()))
        return self._gstage[bi]

    def _attn_launch(self, units, query, ids_per_unit):
        """v5: graph neu co (SC_GRAPH), loi -> eager; state cung dang cho _attn_collect."""
        if self._graphs:
            try:
                return self._attn_launch_graph(units, query, ids_per_unit)
            except Exception as e:  # noqa: BLE001
                _stats["v5_graph_fallback"] = _stats.get("v5_graph_fallback", 0) + 1
                _log("v5: graph launch loi %r -> eager" % (e,))
                self.torch.cuda.synchronize()
        return self._attn_launch_eager(units, query, ids_per_unit)

    def _attn_launch_graph(self, units, query, ids_per_unit):
        torch = self.torch
        lens = [len(x) for x in ids_per_unit]
        flat = [t for ids in ids_per_unit for t in ids]
        if not flat:
            return dict(lens=lens, n=0, parts=[])
        q_ids = self.tok_s(query, add_special_tokens=False)["input_ids"][-ATTN_QTOK:] if query else []
        if len(q_ids) < 8:
            q_ids = flat[-ATTN_QTOK:]
        Qn = len(q_ids)
        W = ATTN_WINDOW
        flat_np = np.asarray(flat, dtype=np.int64)
        q_np = np.asarray(q_ids, dtype=np.int64)
        groups: dict[int, list[int]] = {}
        for st in range(0, len(flat), W):
            groups.setdefault(min(W, len(flat) - st), []).append(st)
        parts = []
        bi = 0
        for wl, sts in groups.items():
            for b0 in range(0, len(sts), ATTN_BATCH):
                grp = sts[b0:b0 + ATTN_BATCH]
                B = len(grp)
                Wg = ATTN_WINDOW
                if B == 1 and wl < ATTN_WINDOW:                                          # v5.1: cua so cuoi -> bucket nho nhat >= wl
                    for Wb in self._tail_buckets:
                        if Wb >= wl:
                            Wg = Wb; break
                gb = self._graphs[(B, Wg)]
                Sg = gb["S"]
                stg = self._graph_stage(bi)
                bi += 1
                ids_np = stg["ids"].numpy()
                for i, st in enumerate(grp):
                    ids_np[i, :wl] = flat_np[st:st + wl]
                    ids_np[i, wl:wl + Qn] = q_np
                    ids_np[i, wl + Qn:Sg] = 0
                qi = stg["qidx"].numpy(); qi[:] = wl + Qn - 1; qi[:Qn] = wl + np.arange(Qn)
                km = stg["kmask"].numpy(); km[:wl] = 0.0; km[wl:Wg] = -np.inf
                qwn = stg["qw"].numpy(); qwn[:] = 0.0; qwn[:Qn] = 1.0 / Qn
                stg["wl_f"].fill_(float(wl))
                gb["ids"].copy_(stg["ids"][:B, :Sg], non_blocking=True)
                gb["qidx"].copy_(stg["qidx"], non_blocking=True)
                gb["kmask"].copy_(stg["kmask"][:Wg], non_blocking=True)
                gb["qw"].copy_(stg["qw"], non_blocking=True)
                gb["wl_f"].copy_(stg["wl_f"], non_blocking=True)
                gb["g"].replay()
                parts.append((grp, wl, gb["acc"][:, :wl].clone()))                       # clone: replay ke tiep (cung pool) co the ghi de acc
        _stats["v5_graph_batches"] = _stats.get("v5_graph_batches", 0) + bi
        return dict(lens=lens, n=len(flat), parts=parts)

    def _mk_hook(self, li):
        def hook(module, args, kwargs):
            self._hid[li] = args[0] if args else kwargs.get("hidden_states")
            return None
        return hook

    def _mk_out_hook(self, li):
        def hook(module, args, out):                                  # v3: output tang li-1 == hidden vao tang li
            self._hid[li] = out if self.torch.is_tensor(out) else out[0]
            return None
        return hook

    def unit_attention(self, units, query):
        """diem quan trong kieu SpecPrefill: attention (softmax trong cua so, trung binh head/layer/token cau hoi) tu token CAU HOI toi tung token
        cua message, model nho; cua so ATTN_WINDOW token + cau hoi noi duoi, batch ATTN_BATCH; diem don vi = max token. Cau hoi rong -> dung duoi message."""
        torch = self.torch
        from transformers.models.qwen2.modeling_qwen2 import rotate_half
        ids_per_unit = self.tok_s(units, add_special_tokens=False)["input_ids"]
        flat = [t for ids in ids_per_unit for t in ids]
        if not flat:
            return [0.0] * len(units)
        q_ids = self.tok_s(query, add_special_tokens=False)["input_ids"][-ATTN_QTOK:] if query else []
        if len(q_ids) < 8:
            q_ids = flat[-ATTN_QTOK:]
        Qn = len(q_ids)
        W = ATTN_WINDOW
        tok_score = torch.zeros(len(flat), dtype=torch.float32)
        groups: dict[int, list[int]] = {}
        for st in range(0, len(flat), W):                       # nhom cua so cung do dai (cua so cuoi ngan hon chay rieng, khong can pad)
            groups.setdefault(min(W, len(flat) - st), []).append(st)
        model = self.lm.model
        with torch.inference_mode():
            for wl, sts in groups.items():
                for b0 in range(0, len(sts), ATTN_BATCH):
                    grp = sts[b0:b0 + ATTN_BATCH]
                    ids = torch.tensor([flat[st:st + wl] + q_ids for st in grp], dtype=torch.long).cuda()
                    B, S = ids.shape
                    self._hid.clear()
                    model(input_ids=ids, use_cache=False)
                    pos = torch.arange(S, device=ids.device)[None, :].expand(B, S)
                    acc = torch.zeros((B, wl), dtype=torch.float32, device=ids.device)
                    for li in ATTN_LAYERS:
                        layer = self._score_layers[li]                     # v3: tang cuoi co the khong con trong model.layers
                        at = layer.self_attn
                        h = layer.input_layernorm(self._hid[li])          # q/k tinh tren hidden da qua input_layernorm
                        cos, sin = model.rotary_emb(h, pos)
                        H = getattr(at, "num_heads", None) or at.config.num_attention_heads
                        KVH = getattr(at, "num_key_value_heads", None) or at.config.num_key_value_heads
                        hd = getattr(at, "head_dim", None) or (h.shape[-1] // H)
                        q = at.q_proj(h[:, -Qn:]).view(B, Qn, H, hd).transpose(1, 2)        # [B,H,Qn,hd]
                        k = at.k_proj(h).view(B, S, KVH, hd).transpose(1, 2)                  # [B,KVH,S,hd]
                        q = q * cos[:, -Qn:].unsqueeze(1) + rotate_half(q) * sin[:, -Qn:].unsqueeze(1)
                        k = k * cos.unsqueeze(1) + rotate_half(k) * sin.unsqueeze(1)
                        k = k.repeat_interleave(H // KVH, dim=1)[:, :, :wl]                   # chi cot token cua so
                        logits = torch.matmul(q, k.transpose(-1, -2)).float() / (hd ** 0.5)  # [B,H,Qn,wl]
                        acc += torch.softmax(logits, dim=-1).mean(dim=(1, 2)) * wl           # trung binh head + token cau hoi, chuan ve 1/token
                        del logits, q, k
                    acc[:, :2] = 0.0                                                          # bo attention sink dau cua so
                    acc = (acc / len(ATTN_LAYERS)).cpu()
                    for i, st in enumerate(grp):
                        tok_score[st:st + wl] = acc[i]
                    self._hid.clear()
        out, i = [], 0
        for ids_u in ids_per_unit:
            n = len(ids_u)
            out.append(float(tok_score[i:i + n].max()) if n else 0.0)
            i += n
        if ATTN_POOL > 0:
            raw = out
            out = [max(raw[max(0, j - ATTN_POOL): j + ATTN_POOL + 1]) for j in range(len(raw))]
        return out

    # ------------------------------------------------------------ v3: cung phep tinh voi unit_attention, tach 2 pha
    def _attn_launch_eager(self, units, query, ids_per_unit):
        """Pha 1 (khong sync GPU): xep forward + cham attention cho MOI cua so vao stream. ids_per_unit = tok_s(units). Tra state cho _attn_collect."""
        torch = self.torch
        from transformers.models.qwen2.modeling_qwen2 import rotate_half
        lens = [len(x) for x in ids_per_unit]
        flat = [t for ids in ids_per_unit for t in ids]
        if not flat:
            return dict(lens=lens, n=0, parts=[])
        q_ids = self.tok_s(query, add_special_tokens=False)["input_ids"][-ATTN_QTOK:] if query else []
        if len(q_ids) < 8:
            q_ids = flat[-ATTN_QTOK:]
        Qn = len(q_ids)
        W = ATTN_WINDOW
        groups: dict[int, list[int]] = {}
        for st in range(0, len(flat), W):
            groups.setdefault(min(W, len(flat) - st), []).append(st)
        model = self.lm.model
        parts = []
        bi = 0
        with torch.inference_mode():
            for wl, sts in groups.items():
                for b0 in range(0, len(sts), ATTN_BATCH):
                    grp = sts[b0:b0 + ATTN_BATCH]
                    rows = torch.tensor([flat[st:st + wl] + q_ids for st in grp], dtype=torch.long)
                    buf = self._pin_buf(bi, rows.shape[0], rows.shape[1])
                    buf.copy_(rows)
                    ids = buf.cuda(non_blocking=True)                     # H2D tu pinned, khong chan CPU, khong doi kernel truoc
                    bi += 1
                    B, S = ids.shape
                    self._hid.clear()
                    model(input_ids=ids, use_cache=False)
                    pos = torch.arange(S, device=ids.device)[None, :].expand(B, S)
                    acc = torch.zeros((B, wl), dtype=torch.float32, device=ids.device)
                    for li in ATTN_LAYERS:
                        layer = self._score_layers[li]
                        at = layer.self_attn
                        h = layer.input_layernorm(self._hid[li])
                        cos, sin = model.rotary_emb(h, pos)
                        H = getattr(at, "num_heads", None) or at.config.num_attention_heads
                        KVH = getattr(at, "num_key_value_heads", None) or at.config.num_key_value_heads
                        hd = getattr(at, "head_dim", None) or (h.shape[-1] // H)
                        q = at.q_proj(h[:, -Qn:]).view(B, Qn, H, hd).transpose(1, 2)
                        k = at.k_proj(h).view(B, S, KVH, hd).transpose(1, 2)
                        q = q * cos[:, -Qn:].unsqueeze(1) + rotate_half(q) * sin[:, -Qn:].unsqueeze(1)
                        k = k * cos.unsqueeze(1) + rotate_half(k) * sin.unsqueeze(1)
                        k = k.repeat_interleave(H // KVH, dim=1)[:, :, :wl]
                        logits = torch.matmul(q, k.transpose(-1, -2)).float() / (hd ** 0.5)
                        acc += torch.softmax(logits, dim=-1).mean(dim=(1, 2)) * wl
                        del logits, q, k
                    acc[:, :2] = 0.0
                    parts.append((grp, wl, acc / len(ATTN_LAYERS)))       # con tren GPU, chua sync
                    self._hid.clear()
        return dict(lens=lens, n=len(flat), parts=parts)

    def _pin_buf(self, bi, B, S):
        """bo dem pinned cho batch thu bi (cap 1 lan o kich thuoc toi da, dung lai; an toan vi collect() sync truoc message ke tiep)."""
        torch = self.torch
        while len(self._pins) <= bi:
            self._pins.append(torch.empty((ATTN_BATCH, ATTN_WINDOW + ATTN_QTOK), dtype=torch.long).pin_memory())
        buf = self._pins[bi]
        if buf.shape[0] < B or buf.shape[1] < S:
            buf = self._pins[bi] = torch.empty((max(B, buf.shape[0]), max(S, buf.shape[1])), dtype=torch.long).pin_memory()
        return buf[:B, :S]

    def _attn_collect(self, state):
        """Pha 2: sync (.cpu()), ghep diem token, max theo don vi -> giong unit_attention (max tung doan bang np.maximum.reduceat, cung gia tri)."""
        torch = self.torch
        lens = state["lens"]
        if state["n"] == 0:
            return [0.0] * len(lens)
        tok_score = torch.zeros(state["n"], dtype=torch.float32)
        for grp, wl, acc in state["parts"]:
            acc = acc.cpu()
            for i, st in enumerate(grp):
                tok_score[st:st + wl] = acc[i]
        lens_np = np.asarray(lens, dtype=np.int64)
        nz = lens_np > 0
        res = np.zeros(len(lens), dtype=np.float32)
        if nz.any():
            starts = np.concatenate(([0], np.cumsum(lens_np)[:-1]))
            res[nz] = np.maximum.reduceat(tok_score.numpy(), starts[nz])   # doan i = [start_i, start_{i+1}) (don vi rong da loai) ; doan cuoi den het
        out = [float(x) for x in res]
        if ATTN_POOL > 0:
            raw = out
            out = [max(raw[max(0, j - ATTN_POOL): j + ATTN_POOL + 1]) for j in range(len(raw))]
        return out

    def n_tokens(self, text):
        return len(self.tok_t(text, add_special_tokens=False)["input_ids"])

    def split_units(self, text):
        """chia thanh don vi (dong hoac cau); giu ky tu ket thuc de ghep lai y nguyen."""
        if UNIT == "line" or (UNIT == "auto" and text.count("\n") >= 20):
            parts = text.split("\n")
            units = [p + "\n" for p in parts[:-1]] + ([parts[-1]] if parts[-1] else [])
            out = []
            for u in units:                      # don vi qua dai (van ban khong co cau/dong) -> chia ~40 tu de xep hang duoc
                if u.count(" ") > 60:
                    ws = u.split(" ")
                    for i in range(0, len(ws), 40):
                        piece = " ".join(ws[i:i + 40])
                        if i + 40 < len(ws):
                            piece += " "
                        out.append(piece)
                else:
                    out.append(u)
            return out, "line"
        units = re.findall(r"[^.!?]*[.!?]+[\s]*|[^.!?]+$", text)
        out = []
        for u in units:                      # don vi qua dai (van ban khong co cau/dong) -> chia ~40 tu de xep hang duoc
            if u.count(" ") > 60:
                ws = u.split(" ")
                for i in range(0, len(ws), 40):
                    piece = " ".join(ws[i:i + 40])
                    if i + 40 < len(ws):
                        piece += " "
                    out.append(piece)
            else:
                out.append(u)
        return out, "sentence"

    def unit_surprisal(self, units):
        """mean surprisal (nat/token) cua tung don vi; cua so 2048 token (+256 ngu canh) chay theo BATCH (it launch, chiu duoc chia se GPU)."""
        torch = self.torch
        ids_per_unit = self.tok_s(units, add_special_tokens=False)["input_ids"]
        flat = [t for ids in ids_per_unit for t in ids]
        if not flat:
            return [0.0] * len(units)
        W, CTX, BATCH = 2048, 256, 16
        pad = self.tok_s.pad_token_id if self.tok_s.pad_token_id is not None else 0
        starts = list(range(0, len(flat), W))
        surpr = torch.full((len(flat),), 10.0, dtype=torch.float32)
        lm_head = self.lm.get_output_embeddings()
        with torch.inference_mode():
            for b0 in range(0, len(starts), BATCH):
                group = starts[b0:b0 + BATCH]
                segs = [flat[max(0, st - CTX): min(len(flat), st + W)] for st in group]
                maxlen = max(len(x) for x in segs)
                ids = torch.full((len(segs), maxlen), pad, dtype=torch.long)
                attn = torch.zeros((len(segs), maxlen), dtype=torch.long)
                for i, seg in enumerate(segs):
                    ids[i, :len(seg)] = torch.tensor(seg)
                    attn[i, :len(seg)] = 1
                ids = ids.cuda(non_blocking=True)
                attn = attn.cuda(non_blocking=True)
                hidden = self.lm.model(input_ids=ids, attention_mask=attn, use_cache=False).last_hidden_state  # [B, L, H]
                for i, st in enumerate(group):
                    seg_len = len(segs[i])
                    off = st - max(0, st - CTX)              # vi tri cua token `st` trong cua so
                    h0 = off - 1 if off > 0 else 0           # hidden du doan token (h0+1)..(seg_len-1)
                    h = hidden[i, h0: seg_len - 1]
                    tgt = ids[i, h0 + 1: seg_len]
                    parts = []
                    for c0 in range(0, h.shape[0], 512):     # logits theo khuc 512 token (~300 MB) thay vi ca cua so
                        lg = lm_head(h[c0:c0 + 512]).float()
                        parts.append(torch.logsumexp(lg, dim=-1) - lg.gather(1, tgt[c0:c0 + 512, None])[:, 0])
                    if parts:
                        sv = torch.cat(parts).cpu()
                        first = max(0, st - CTX) + h0 + 1     # chi so toan cuc cua token dau tien duoc cham
                        surpr[first:first + sv.numel()] = sv
        out_scores = []
        i = 0
        for ids_u in ids_per_unit:
            n = len(ids_u)
            out_scores.append(float(surpr[i:i + n].mean()) if n else 0.0)
            i += n
        return out_scores

    def unit_zlib(self, units, n_units):
        """diem quan trong CPU: so byte nen (zlib, streaming, ngu canh = toan bo van ban truoc) tang them cua don vi / so token.
        Don vi lap lai / de doan -> it byte moi -> diem thap. Xac dinh, ~50 MB/s."""
        c = zlib.compressobj(6)
        scores = []
        for u, n in zip(units, n_units):
            out = c.compress(u.encode("utf-8", "ignore")) + c.flush(zlib.Z_SYNC_FLUSH)
            sc = len(out) / max(1, n)
            if _ID_RE.search(u):          # so / ma / dinh danh / duong dan: thong tin dac thu -> uu tien giu
                sc *= 1.5
            scores.append(sc)
        return scores

    def prune(self, text, query=""):
        t0 = time.time()
        state = None
        _t = time.time()
        units, kind = self.split_units(text)
        _p("p_split", _t)
        use_v3 = SC_ASYNC and SCORER == "attn" and self.lm is not None and KEEP_RATIO < 1.0 and len(units) >= 4
        f_total = f_units = None
        if use_v3 and self._tpool is not None:                                # v3: tokenizer 27B chay o 2 thread rieng (Rust nha GIL), song song voi tok_s + xep GPU
            f_total = self._tpool.submit(self.n_tokens, text)
            if not SC_SCALE_TOK:                                              # v4: bo tokenizer 27B tung don vi (xem SC_SCALE_TOK)
                f_units = self._tpool.submit(lambda: [len(x) for x in self.tok_t2(units, add_special_tokens=False)["input_ids"]])
        ids_s = None
        if use_v3:
            try:
                _t = time.time()
                ids_s = self.tok_s(units, add_special_tokens=False)["input_ids"]
                _p("p_tok_s", _t)
                if SC_SPEC > 0 and sum(len(x) for x in ids_s) >= SC_SPEC * PRUNE_MIN_TOKENS:
                    _t = time.time()
                    state = self._attn_launch(units, query, ids_s)        # v3: xep GPU truoc ca khi chua biet n_total (27B)
                    _p("p_launch", _t)
            except Exception as e:  # noqa: BLE001
                _log("scorer v3 launch loi (%r) -> duong cu" % (e,)); self.torch.cuda.empty_cache(); state = None; use_v3 = False
        _t = time.time()
        n_total = f_total.result() if f_total is not None else self.n_tokens(text)
        _p("p_wait_total", _t)
        if n_total < PRUNE_MIN_TOKENS or KEEP_RATIO >= 1.0:
            if state is not None:                                            # doan sai (hiem): bo ket qua GPU
                self._attn_collect(state); _stats["v3_spec_waste"] = _stats.get("v3_spec_waste", 0) + 1
            if f_units is not None:
                f_units.result()
            return text, n_total, n_total, None
        if len(units) < 4:
            return text, n_total, n_total, None
        if use_v3 and state is None:
            try:
                _t = time.time()
                state = self._attn_launch(units, query, ids_s)            # v3: xep GPU truoc, dem token 27B trong luc GPU chay
                _p("p_launch", _t)
            except Exception as e:  # noqa: BLE001
                _log("scorer v3 launch loi (%r) -> duong cu" % (e,)); self.torch.cuda.empty_cache(); state = None
        _t = time.time()
        if f_units is not None:
            n_units = f_units.result()
        elif SC_SCALE_TOK and ids_s is not None:                              # v4: uoc so token 27B tung don vi tu token 0.5B, chuan theo n_total 27B
            s_lens = [len(x) for x in ids_s]
            ratio = n_total / max(1, sum(s_lens))
            n_units = [(max(1, int(round(l * ratio))) if l > 0 else 0) for l in s_lens]
            _stats["v4_scale_tok"] = _stats.get("v4_scale_tok", 0) + 1
        else:
            n_units = [len(x) for x in self.tok_t(units, add_special_tokens=False)["input_ids"]]
        _p("p_wait_units", _t)
        _t_sel = time.time()
        head_idx, acc = set(), 0
        for i, n in enumerate(n_units):
            if acc >= HEAD_TOKENS:
                break
            head_idx.add(i)
            acc += n
        tail_idx, acc = set(), 0
        for i in range(len(units) - 1, -1, -1):
            if acc >= TAIL_TOKENS:
                break
            tail_idx.add(i)
            acc += n_units[i]
        forced = head_idx | tail_idx
        budget = int(n_total * KEEP_RATIO)
        kept_tokens = sum(n_units[i] for i in forced)
        cand = [i for i in range(len(units)) if i not in forced]
        order = None
        if SCORER == "lm" and self.lm is not None:
            try:
                scores = self.unit_surprisal(units)
                order = sorted(cand, key=lambda i: (-scores[i], i))      # quan trong = surprisal cao
            except Exception as e:  # noqa: BLE001
                _log("scorer lm loi (%r) -> fallback len" % (e,))
                _stats["scorer_fallback"] += 1
                self.torch.cuda.empty_cache()
        if SCORER == "attn" and self.lm is not None:
            try:
                _p("p_select", _t_sel)
                _t = time.time()
                scores = self._attn_collect(state) if state is not None else self.unit_attention(units, query)   # v3: sync 1 lan
                _p("p_collect", _t)
                _t_sel = time.time()
                order = sorted(cand, key=lambda i: (-scores[i], i))      # quan trong = duoc cau hoi attend nhieu
            except Exception as e:  # noqa: BLE001
                _log("scorer attn loi (%r) -> fallback zlib" % (e,))
                _stats["scorer_fallback"] += 1
                self.torch.cuda.empty_cache()
        if order is None and SCORER in ("zlib", "attn"):
            scores = self.unit_zlib(units, n_units)
            order = sorted(cand, key=lambda i: (-scores[i], i))
        if order is None:
            if SCORER in ("lm", "len"):
                order = sorted(cand, key=lambda i: (-n_units[i], i))
            else:
                order = cand[::2] + cand[1::2]                             # none: giu xen ke
        keep = set(forced)
        for i in order:
            if kept_tokens >= budget:
                break
            keep.add(i)
            kept_tokens += n_units[i]
        out = "".join(units[i] for i in range(len(units)) if i in keep)
        _p("p_select", _t_sel)
        _stats["p_n"] = _stats.get("p_n", 0) + 1
        _stats["score_ms"] += (time.time() - t0) * 1000
        rec = None
        if REFILL_TOKENS > 0 and SC_LAZY_TERMS:                        # v3: term/df tinh o thread nen (prune_content -> _terms_bg)
            rec = (units, n_units, keep)
        elif REFILL_TOKENS > 0:                                        # v2.2: tinh san term/df cho BM25 (1 lan/message)
            docs = [_terms(u) for u in units]
            df = {}
            for d in docs:
                for t in set(d):
                    df[t] = df.get(t, 0) + 1
            rec = (units, n_units, keep, docs, df, sum(len(d) for d in docs) / max(1, len(docs)))
        return out, n_total, kept_tokens, rec                          # v2: tra them don vi + tap giu de refill


_scorer: Scorer | None = None


def _prune_sync(text, query=""):
    return _scorer.prune(text, query)


def _terms_bg(h, units, n_units, keep):
    """v3: tinh docs/df/avgdl cho BM25 o thread nen; chi ghi de neu ban ghi van la 3-tuple."""
    docs = [_terms(u) for u in units]
    df = {}
    for d in docs:
        for t in set(d):
            df[t] = df.get(t, 0) + 1
    cur = _units.get(h)
    if cur is not None and len(cur) == 3:
        _units[h] = (units, n_units, keep, docs, df, sum(len(d) for d in docs) / max(1, len(docs)))


# ----------------------------------------------------------------------------- v2: refill (BM25 tren cac don vi DA CAT, theo cau hoi moi)
_TERM_RE = re.compile(r"[A-Za-z][A-Za-z0-9]*|\d+")
_CAMEL_RE = re.compile(r"([a-z0-9])([A-Z])")


_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")


def _terms(s):
    """tu khoa: GIU dinh danh nguyen ven (get_pip_packages, RMSNorm -> hiem, idf cao) VA cac phan tach camelCase / snake_case; chu thuong; giu so.
    v2.2: truoc chi tach phan -> 'get_pip_packages' thanh get/pip/packages, deu pho bien trong file -> dong def mat diem."""
    out = []
    for tok in _IDENT_RE.findall(s):
        low = tok.lower().strip("_")
        if len(low) >= 2:
            out.append(low)
        parts = [p for p in _CAMEL_RE.sub(r"\1 \2", tok).replace("_", " ").lower().split() if len(p) >= 2]
        if len(parts) > 1:
            out.extend(parts)
    return out


def question_like(text):
    """v2.2 gate hinh dang: user message co phai cau hoi (ngan, it dong, nhieu chu cai) hay la noi dung dan vao (tool output/code/log)."""
    if not text or len(text) > REFILL_MAX_QUERY_CHARS:
        return False
    if text.count("\n") > REFILL_MAX_LINES:
        return False
    if REFILL_REQUIRE_QMARK and "?" not in text:
        return False
    ns = [c for c in text if not c.isspace()]
    if not ns:
        return False
    if sum(1 for c in ns if c in "(){}[]=;<>|$\\") / len(ns) > REFILL_CODE_PUNCT_MAX:     # code / log / JSON
        return False
    if len(re.findall(r"[A-Za-z]{2,}", text)) < REFILL_MIN_WORDS:
        return False
    return sum(1 for c in ns if c.isalpha()) / len(ns) >= REFILL_ALPHA_MIN


def _bm25_scores(units, cand, q_terms, docs=None, df=None, avgdl=None, k1=1.5, b=0.75):
    """diem BM25 cua tung don vi trong `cand` (chi so) voi cac tu khoa cau hoi; idf tinh tren TAT CA don vi cua message.
    docs/df/avgdl: da tinh san luc cat (v2.2); thieu thi tinh tai cho."""
    import math
    if docs is None:
        docs = [_terms(u) for u in units]
    N = len(docs)
    if avgdl is None:
        avgdl = sum(len(d) for d in docs) / max(1, N)
    if df is None:
        df = {}
        for d in docs:
            for t in set(d):
                df[t] = df.get(t, 0) + 1
    qt = [t for t in set(q_terms) if 0 < df.get(t, 0) <= 0.5 * N]      # bo tu khong co / qua pho bien trong message
    if not qt:
        return {}
    idf = {t: math.log(1 + (N - df[t] + 0.5) / (df[t] + 0.5)) for t in qt}
    out = {}
    for i in cand:
        d = docs[i]
        if not d:
            continue
        tf = {}
        for t in d:
            if t in idf:
                tf[t] = tf.get(t, 0) + 1
        if not tf:
            continue
        dl = len(d)
        out[i] = sum(idf[t] * f * (k1 + 1) / (f + k1 * (1 - b + b * dl / avgdl)) for t, f in tf.items())
    return out


def build_refill(pruned, query, budget=None):
    """pruned: list (k, role, h) cac message da cat trong request (theo thu tu); query: van ban cau hoi moi.
    Tra ve (text trich doan hoac "", so token, so don vi, so message co trich doan)."""
    budget = REFILL_TOKENS if budget is None else budget
    q_terms = _terms(query[-REFILL_QUERY_CHARS:])
    if not q_terms or budget <= 0:
        return "", 0, 0, 0
    pool = []                                                   # (score, k, idx)
    info = {}
    for k, role, h in pruned:
        rec = _units.get(h)
        if not rec:
            continue
        units, n_units, keep = rec[0], rec[1], rec[2]
        docs, df, avgdl = (rec[3], rec[4], rec[5]) if len(rec) >= 6 else (None, None, None)
        sc = _bm25_scores(units, range(len(units)), q_terms, docs, df, avgdl)   # cham CA don vi giu + cat
        if not sc:
            continue
        best_kept = max((s for i, s in sc.items() if i in keep), default=0.0)
        thr = max(REFILL_MIN_SCORE, REFILL_KEPT_RATIO * best_kept)      # v2.2 gate lien quan: phai hon ca don vi dang giu tot nhat
        info[k] = (units, n_units, keep, role)
        pool.extend((s, k, i) for i, s in sc.items() if i not in keep and s > thr)
    if not pool:
        return "", 0, 0, 0
    pool.sort(key=lambda x: (-x[0], x[1], x[2]))
    chosen = {}                                                 # k -> set(idx)
    tok = 0
    for s, k, i in pool[:REFILL_MAX_ANCHORS]:                   # v2.3: toi da N mo neo, moi mo neo mo rong thanh khoi
        if tok >= budget:
            break
        units, n_units, keep, role = info[k]
        ids = [i] + [i - d for d in range(1, REFILL_CTX + 1) if i - d >= 0]
        j = i + 1
        while j < len(units) and (j - i) <= REFILL_BLOCK_MAX and units[j].strip():   # xuong toi dong trong / het khoi
            ids.append(j)
            j += 1
        for j in sorted(set(ids)):
            if j in keep or j in chosen.setdefault(k, set()):   # da co trong ngu canh / da chon
                continue
            if tok + n_units[j] > budget and j != i:
                continue
            chosen[k].add(j)
            tok += n_units[j]
    parts = [REFILL_HEADER]
    n_units_total = 0
    for k in sorted(chosen):
        units, n_units, keep, role = info[k]
        ids = sorted(chosen[k])
        if not ids:
            continue
        n_units_total += len(ids)
        parts.append("\n[Excerpt restored from %s message #%d]\n" % (role, k + 1))
        prev = None
        for j in ids:
            if prev is not None and j != prev + 1:
                parts.append("...\n")
            u = units[j]
            parts.append(u if u.endswith("\n") else u + "\n")
            prev = j
    return "".join(parts), tok, n_units_total, len([k for k in chosen if chosen[k]])


def _msg_text(m):
    c = m.get("content")
    if isinstance(c, list):
        c = " ".join(p.get("text", "") for p in c if isinstance(p, dict))
    c = c if isinstance(c, str) else ""
    tc = m.get("tool_calls")
    if isinstance(tc, list) and tc:
        try:
            c += " " + " ".join(json.dumps(t.get("function", t), ensure_ascii=False) for t in tc if isinstance(t, dict))
        except Exception:  # noqa: BLE001
            pass
    return c


def _query_for(msgs, i):
    """\"cau hoi\" cho message thu i (scorer attn): user dau (nhiem vu) + assistant ngay truoc (tool call / yeu cau) + toi da 3 message sau. Cuoi cung = gan cau hoi nhat.
    v2: (a) khong lay phan DAU cua chinh message i (no la noi dung, khong phai cau hoi); (b) message user cuoi cung (khong co message sau)
    -> them QUERY_SELF_TAIL ky tu CUOI cua no, vi cau hoi thuong nam cuoi (RULER, user dan tai lieu roi hoi)."""
    parts = []
    for k, m in enumerate(msgs):
        if isinstance(m, dict) and m.get("role") == "user":
            if k != i:
                parts.append(_msg_text(m)[:1500])
            elif QUERY_SELF_HEAD > 0:
                parts.append(_msg_text(m)[:QUERY_SELF_HEAD])          # v2.1: chinh message nay -> chi lay phan mo dau NGAN
            break
    j = i - 1
    while j >= 0 and not (isinstance(msgs[j], dict) and msgs[j].get("role") in ("assistant", "user")):
        j -= 1
    if j >= 0:
        parts.append(_msg_text(msgs[j])[-1500:])
    following = [m for m in msgs[i + 1:i + 4] if isinstance(m, dict)]
    for m in following:
        parts.append(_msg_text(m)[:1000])
    if not following and QUERY_SELF_TAIL > 0 and isinstance(msgs[i], dict) and msgs[i].get("role") == "user":
        parts.append(_msg_text(msgs[i])[-QUERY_SELF_TAIL:])
    return "\n".join(p for p in parts if p)


async def prune_content(content, query=""):
    """content: str | list[parts]. Tra ve noi dung da rut gon (cache theo hash); tra ve chinh object cu neu khong doi."""
    if isinstance(content, str):
        if len(content) < PRUNE_MIN_TOKENS * 2:      # uoc luong nhanh: < 2 ky tu/token -> chac chan duoi nguong
            return content
        h = hashlib.sha256(content.encode("utf-8", "ignore")).hexdigest()
        if h in _cache:
            _stats["cache_hits"] += 1
            return _cache[h]
        loop = asyncio.get_running_loop()
        pruned, n_in, n_keep, rec = await loop.run_in_executor(_executor, _prune_sync, content, query)
        if pruned is not content:
            _stats["pruned_msgs"] += 1
            _stats["tokens_in"] += n_in
            _stats["tokens_kept"] += n_keep
            if rec is not None and REFILL_TOKENS > 0:
                _units[h] = rec                                   # v2: giu don vi + tap da giu de refill o cac luot sau
                if len(rec) == 3 and not SC_TERMS_ON_DEMAND:      # v3: BM25 term/df tinh nen; v4: bo, tinh khi refill that su can (build_refill tu tinh)
                    _refill_executor.submit(_terms_bg, h, *rec)
                if SC_GC:
                    gc.freeze()                                       # v4: doi tuong cache (units, ids) khong bi GC quet lai -> tranh pause gen2 dai
            _log("prune %s tokens %d -> %d (%.0f%%) cache=%d" % (h[:8], n_in, n_keep, 100.0 * n_keep / max(1, n_in), len(_cache) + 1))
        _cache[h] = pruned
        return pruned
    if isinstance(content, list):
        out = []
        changed = False
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                t2 = await prune_content(part["text"], query)
                if t2 is not part["text"]:
                    part = dict(part)
                    part["text"] = t2
                    changed = True
            out.append(part)
        return out if changed else content
    return content


# ----------------------------------------------------------------------------- proxy
def _fwd_headers(request):
    return {k: v for k, v in request.headers.items() if k.lower() not in ("host", "content-length", "transfer-encoding")}


async def _stream_back(request, resp):
    out = web.StreamResponse(status=resp.status, headers={k: v for k, v in resp.headers.items() if k.lower() not in ("content-length", "transfer-encoding", "connection")})
    await out.prepare(request)
    async for chunk in resp.content.iter_any():
        await out.write(chunk)
    await out.write_eof()
    return out


async def handle_chat(request: web.Request):
    t0 = time.time()
    _stats["requests"] += 1
    body = await request.read()
    try:
        data = json.loads(body)
        msgs = data.get("messages")
        if isinstance(msgs, list) and KEEP_RATIO < 1.0:
            new_msgs = []
            changed = False
            pruned_here = []                               # v2: (k, role, hash) cac message da cat trong request nay
            for i, m in enumerate(msgs):
                if isinstance(m, dict) and m.get("role") in ROLES and m.get("content") is not None:
                    c2 = await prune_content(m["content"], _query_for(msgs, i) if SCORER == "attn" else "")
                    if c2 is not m["content"]:
                        if isinstance(m["content"], str):
                            pruned_here.append((i, m.get("role"), hashlib.sha256(m["content"].encode("utf-8", "ignore")).hexdigest()))
                        m = dict(m)
                        m["content"] = c2
                        changed = True
                new_msgs.append(m)
            # v2: refill - message cuoi la cau hoi ngan cua user -> nap lai cac don vi da cat lien quan, chen truoc cau hoi
            if pruned_here and REFILL_TOKENS > 0 and new_msgs:
                last = new_msgs[-1]
                if isinstance(last, dict) and last.get("role") in REFILL_ROLES and last is msgs[-1]:   # `is`: cau hoi khong bi cat
                    qtext = _msg_text(last)
                    _stats["refill_seen"] = _stats.get("refill_seen", 0) + 1
                    if question_like(qtext):                                                            # v2.2 gate hinh dang
                        t1 = time.time()
                        cand = [(k, r, h) for k, r, h in pruned_here if k < len(msgs) - 1]
                        loop = asyncio.get_running_loop()
                        text, ntok, nunit, nmsg = await loop.run_in_executor(_refill_executor, build_refill, cand, qtext)  # v2.2: ngoai event loop
                        _stats["refill_calls"] += 1
                        _stats["refill_ms"] += (time.time() - t1) * 1000
                        if text:
                            new_msgs.insert(len(new_msgs) - 1, {"role": "user", "content": text})
                            _stats["refill_msgs"] += nmsg
                            _stats["refill_units"] += nunit
                            _stats["refill_tokens"] += ntok
                            changed = True
                            _log("refill %d token / %d don vi tu %d message cho cau hoi %r" % (ntok, nunit, nmsg, qtext[:60]))
            if changed:                                    # khong doi -> gui nguyen body goc
                data["messages"] = new_msgs
                body = json.dumps(data, ensure_ascii=False).encode("utf-8")
    except Exception as e:  # noqa: BLE001
        _log("khong parse duoc body, pass-through: %r" % (e,))
    _stats["proxy_ms"] += (time.time() - t0) * 1000
    session = request.app["session"]
    async with session.post(BACKEND + request.rel_url.path_qs, data=body, headers=_fwd_headers(request)) as resp:
        return await _stream_back(request, resp)


async def handle_passthrough(request: web.Request):
    session = request.app["session"]
    body = await request.read()
    async with session.request(request.method, BACKEND + request.rel_url.path_qs, data=body if body else None, headers=_fwd_headers(request)) as resp:
        return await _stream_back(request, resp)


async def handle_stats(request: web.Request):
    s = dict(_stats)
    s["cache_size"] = len(_cache)
    s["units_size"] = len(_units)
    s["keep_pct"] = 100.0 * s["tokens_kept"] / max(1, s["tokens_in"])
    s["v2"] = {"query_self_head": QUERY_SELF_HEAD, "query_self_tail": QUERY_SELF_TAIL, "refill_tokens": REFILL_TOKENS, "refill_roles": sorted(REFILL_ROLES),
               "refill_ctx": REFILL_CTX, "gate": {"max_chars": REFILL_MAX_QUERY_CHARS, "max_lines": REFILL_MAX_LINES, "alpha_min": REFILL_ALPHA_MIN,
                                                  "require_qmark": REFILL_REQUIRE_QMARK, "min_score": REFILL_MIN_SCORE, "kept_ratio": REFILL_KEPT_RATIO,
                                                  "code_punct_max": REFILL_CODE_PUNCT_MAX, "min_words": REFILL_MIN_WORDS,
                                                  "block_max": REFILL_BLOCK_MAX, "max_anchors": REFILL_MAX_ANCHORS}}
    return web.json_response(s)


async def on_startup(app):
    app["session"] = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_read=None), connector=aiohttp.TCPConnector(limit=0))


async def on_cleanup(app):
    await app["session"].close()


def main():
    global _scorer
    _scorer = Scorer()
    app = web.Application(client_max_size=1 << 30)
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    app.router.add_post("/v1/chat/completions", handle_chat)
    app.router.add_get("/prune_stats", handle_stats)
    app.router.add_route("*", "/{tail:.*}", handle_passthrough)
    if SC_GC:
        gc.collect(); gc.freeze(); gc.set_threshold(50000, 50, 50)          # v4: model/tokenizer/warm-up thanh permanent; gen0 rong hon
    _log("proxy :%d -> %s keep=%.2f min_tokens=%d head=%d tail=%d unit=%s roles=%s" % (PORT, BACKEND, KEEP_RATIO, PRUNE_MIN_TOKENS, HEAD_TOKENS, TAIL_TOKENS, UNIT, sorted(ROLES)))
    _log("v5: SC_SCALE_TOK=%d SC_TERMS_ON_DEMAND=%d SC_GC=%d SC_GRAPH=%d (graphs=%s) SC_GRAPH_TAIL=%s SC_GRAPH_HCHUNK=%d SC_SDPA=%s (timer p_*)" % (
        SC_SCALE_TOK, SC_TERMS_ON_DEMAND, SC_GC, SC_GRAPH, sorted(_scorer._graphs) if _scorer is not None else "-", SC_GRAPH_TAIL, SC_GRAPH_HCHUNK, SC_SDPA or "-"))
    _log("v2: query_self_head=%d query_self_tail=%d refill_tokens=%d refill_roles=%s refill_ctx=%d refill_query_chars=%d | gate: max_chars=%d max_lines=%d alpha_min=%.2f qmark=%s min_score=%.1f kept_ratio=%.2f"
         % (QUERY_SELF_HEAD, QUERY_SELF_TAIL, REFILL_TOKENS, sorted(REFILL_ROLES), REFILL_CTX, REFILL_QUERY_CHARS,
            REFILL_MAX_QUERY_CHARS, REFILL_MAX_LINES, REFILL_ALPHA_MIN, REFILL_REQUIRE_QMARK, REFILL_MIN_SCORE, REFILL_KEPT_RATIO))
    web.run_app(app, host="0.0.0.0", port=PORT, access_log=None)


if __name__ == "__main__":
    main()
