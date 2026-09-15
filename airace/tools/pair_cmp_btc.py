#!/usr/bin/env python3
"""pair_cmp_btc.py TAG_A TAG_B - pair every request across two runs of the official benchmark
(concurrency 20, max context length 500000) and compare TTFT, scoring s_ttft on the official scale
(F=100 ms, C=2000 ms).

USE THIS, DO NOT USE THE RAW ERS DELTA: run-to-run noise at the same configuration is about +/-0.006
ERS, so a smaller delta is not a signal. Pairing request by request does show it.

Point R3 at the directory holding the runs; it is read as
R3/bench/artifacts/<tag>-btc-c<CONC>-mcl<MCL>-s<SEED>/profile_export.jsonl, and a plain
R3/bench/artifacts/<tag>/ is accepted as well.
"""
import json, sys, os, statistics as st

BASE = os.environ.get("R3", "")
if not BASE:
    sys.exit("set R3=/path/to/the/run/tree (it holds bench/artifacts/<tag>/profile_export.jsonl)")
CONC = os.environ.get("CONCURRENCY", "20")
MCL = os.environ.get("MAX_CONTEXT_LENGTH", "500000")
SEED = os.environ.get("SEED", "20260707")
SUB = "%s-btc-c" + CONC + "-mcl" + MCL + "-s" + SEED
PAT = os.path.join(BASE, "bench", "artifacts", SUB, "profile_export.jsonl")


def s_ttft(t, F=100.0, C=2000.0):
    v = (C - t) / (C - F)
    v = 0.0 if v < 0 else (1.0 if v > 1 else v)
    return 0.5 * v ** 2


def load(tag):
    p = PAT % tag
    if not os.path.exists(p):
        alt = os.path.join(BASE, "bench", "artifacts", tag, "profile_export.jsonl")
        if os.path.exists(alt):
            p = alt
        else:
            raise SystemExit("no artifact found for tag %r:\n  %s" % (tag, p))
    d = {}
    for l in open(p, encoding="utf-8"):
        l = l.strip()
        if not l:
            continue
        r = json.loads(l)
        m, me = r["metadata"], r["metrics"]
        if m.get("benchmark_phase") != "profiling":
            continue
        t = me.get("time_to_first_token", {}).get("value")
        if t is None:
            continue
        k = (m["source_trace_id"], m.get("source_kind"), m["source_outer_idx"], m["turn_index"], 0)
        if k in d:
            k = k[:4] + (me["input_sequence_length"]["value"],)
        d[k] = t
    return d


if len(sys.argv) < 3:
    raise SystemExit(__doc__)
a, b = load(sys.argv[1]), load(sys.argv[2])
common = sorted(set(a) & set(b), key=lambda k: b[k] - a[k])
if not common:
    raise SystemExit("no request could be paired between the two runs")
d = [b[k] - a[k] for k in common]
print("%s: n=%d  %s: n=%d  cap ghep=%d" % (sys.argv[1], len(a), sys.argv[2], len(b), len(common)))
print("delta TTFT (B-A) ms: median %+.0f mean %+.0f ; B nhanh hon o %d/%d"
      % (st.median(d), st.mean(d), sum(1 for x in d if x < 0), len(d)))
ga = sum(s_ttft(a[k]) for k in common) / len(common)
gb = sum(s_ttft(b[k]) for k in common) / len(common)
print("s_ttft (contest scale 100/2000) over the paired requests: A %.4f  B %.4f  (delta %+.4f ERS)"
      % (ga, gb, gb - ga))
print("  dead >2s: A %d  B %d   | clamped <=100ms: A %d  B %d"
      % (sum(1 for k in common if a[k] > 2000), sum(1 for k in common if b[k] > 2000),
         sum(1 for k in common if a[k] <= 100), sum(1 for k in common if b[k] <= 100)))
print("biggest improvements (cid, kind, outer, turn, isl, A->B):")
for k in common[:8]:
    print("  %s %s oi%d t%d isl=%s  %.0f -> %.0f"
          % (k[0][:8], (k[1] or "")[5:], k[2], k[3], k[4], a[k], b[k]))
print("top hoi quy:")
for k in common[-8:][::-1]:
    print("  %s %s oi%d t%d isl=%s  %.0f -> %.0f"
          % (k[0][:8], (k[1] or "")[5:], k[2], k[3], k[4], a[k], b[k]))
print("chi co o B: %d, chi co o A: %d (khac so request hoan thanh trong 900 s)"
      % (len([k for k in b if k not in a]), len([k for k in a if k not in b])))
