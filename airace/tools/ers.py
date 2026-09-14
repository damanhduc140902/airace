#!/usr/bin/env python3
"""Score an aiperf profile_export.jsonl with the Effective Request Score, on four scales at once.

    ERS = mean_i ( w * s_ttft + (1 - w) * s_tpot )
    s   = clamp((C - x) / (C - F), 0, 1) ** gamma

  btc       TTFT F=100 ms C=2000 ms | TPOT F=1 ms C=50 ms     <-- the scale that counts (gamma 2, w 0.5)
            A request above 2000 ms TTFT or 50 ms TPOT scores zero on that component; one below the
            floor is clamped at 1.0, and making it faster earns nothing more.
  simulate  F=0/0, C=6000/100. The lowest floor the formula allows (F must be < C, and a latency is
            never negative), so s = (1 - x/C)^2 and no request ever reaches 1.0: every improvement at
            any latency shows up in the score. Useful for comparing two configurations whose requests
            are mostly already clamped on the btc scale, and for reading numbers measured before the
            btc scale was published.
  official  F=200/8, C=6000/100  - the round-2 scale, kept to compare against older runs.
  strict    F=20/1, C=6000/100   - an intermediate scale.

simulate, official and strict share the ceilings 6000/100 and differ only in their floors, so a "dead
request" (s = 0) means the same thing on those three. btc has its own, lower ceilings (2000/50 ms), so
it kills requests that the other three still score.

NOTE: ERS is a MEAN over requests, not a percentile. Percentiles are for diagnosis and tie-breaks only.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys


class Scale:
    def __init__(self, name, f_ttft, c_ttft, f_tpot, c_tpot, gamma=2.0, w=0.5):
        self.name = name
        self.f_ttft, self.c_ttft = float(f_ttft), float(c_ttft)
        self.f_tpot, self.c_tpot = float(f_tpot), float(c_tpot)
        self.gamma, self.w = float(gamma), float(w)

    def s(self, x, F, C):
        v = (C - x) / (C - F)
        v = 0.0 if v < 0 else (1.0 if v > 1 else v)
        return v ** self.gamma

    def __str__(self):
        return ("%-9s TTFT F=%-6g C=%-6g ms | TPOT F=%-5g C=%-5g ms | gamma=%g w=%g"
                % (self.name, self.f_ttft, self.c_ttft,
                   self.f_tpot, self.c_tpot, self.gamma, self.w))


def pct(sorted_list, q):
    """Keep the round 1/2 formula unchanged so the numbers stay comparable with the old ones."""
    if not sorted_list:
        return float("nan")
    return sorted_list[min(len(sorted_list) - 1, int(q * len(sorted_list)))]


def parse(path, phase="profiling"):
    """Read the file once and return RAW latencies. No scoring here."""
    n = zero = 0
    ttfts, tpots, osls, isls = [], [], [], []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            md, m = r.get("metadata", {}), r.get("metrics", {})
            if phase and md.get("benchmark_phase") != phase:
                continue
            n += 1
            if md.get("was_cancelled"):
                zero += 1
                continue
            osl = m.get("output_sequence_length", {}).get("value", 0)
            ttft = m.get("time_to_first_token", {}).get("value")
            if not osl or ttft is None:
                zero += 1
                continue
            dec = m.get("decode_duration", {}).get("value")
            if dec is None:
                lat = m.get("request_latency", {}).get("value", ttft)
                dec = lat - ttft
            tpot = dec / (osl - 1) if osl > 1 else 0.0
            ttfts.append(ttft)
            tpots.append(tpot)
            osls.append(osl)
            isls.append(m.get("input_sequence_length", {}).get("value", 0))
    return {"n": n, "zero": zero, "ttfts": ttfts, "tpots": tpots,
            "osls": osls, "isls": isls}


def score(raw, sc):
    """Score the raw latency set on one scale. A zero-request scores 0."""
    n = raw["n"]
    if not n:
        return None
    tot = tot_a = tot_b = 0.0
    sat_t = sat_p = dead_t = dead_p = 0
    for ttft, tpot in zip(raw["ttfts"], raw["tpots"]):
        a = sc.s(ttft, sc.f_ttft, sc.c_ttft)
        b = sc.s(tpot, sc.f_tpot, sc.c_tpot)
        tot += sc.w * a + (1 - sc.w) * b
        tot_a += a
        tot_b += b
        sat_t += a >= 1.0
        sat_p += b >= 1.0
        dead_t += a <= 0.0
        dead_p += b <= 0.0
    return {"ers": tot / n, "s_ttft": tot_a / n, "s_tpot": tot_b / n,
            "sat_ttft": sat_t, "sat_tpot": sat_p,
            "dead_ttft": dead_t, "dead_tpot": dead_p}


def stats(vals):
    if not vals:
        return {k: float("nan") for k in
                ("mean", "p50", "p90", "p95", "p99", "max", "min")}
    v = sorted(vals)
    return {"min": v[0], "mean": sum(v) / len(v), "p50": pct(v, .50),
            "p90": pct(v, .90), "p95": pct(v, .95), "p99": pct(v, .99),
            "max": v[-1]}


def run_label(path):
    parts = path.replace("\\", "/").rstrip("/").split("/")
    return "/".join(parts[-3:-1]) if len(parts) >= 3 else path


def main():
    ap = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=__doc__)
    ap.add_argument("paths", nargs="*",
                    default=["artifacts/*/*/profile_export.jsonl"],
                    help="glob to profile_export.jsonl")
    ap.add_argument("--phase", default="profiling",
                    help="benchmark_phase to take (default: profiling)")
    ap.add_argument("--f-ttft", type=float, default=0.0,
                    help="TTFT floor of the SIMULATE scale, ms (default 0 = lowest possible)")
    ap.add_argument("--c-ttft", type=float, default=6000.0)
    ap.add_argument("--f-tpot", type=float, default=0.0,
                    help="TPOT floor of the SIMULATE scale, ms (default 0 = lowest possible)")
    ap.add_argument("--c-tpot", type=float, default=100.0)
    ap.add_argument("--f-ttft-btc", type=float, default=100.0,
                    help="TTFT floor of the BTC scale, ms (published by BTC 2026-09-08)")
    ap.add_argument("--c-ttft-btc", type=float, default=2000.0)
    ap.add_argument("--f-tpot-btc", type=float, default=1.0,
                    help="TPOT floor of the BTC scale, ms")
    ap.add_argument("--c-tpot-btc", type=float, default=50.0)
    ap.add_argument("--gamma", type=float, default=2.0)
    ap.add_argument("--w", type=float, default=0.5)
    ap.add_argument("--json", default="", help="write results to a JSON file")
    a = ap.parse_args()

    btc = Scale("btc", a.f_ttft_btc, a.c_ttft_btc, a.f_tpot_btc, a.c_tpot_btc,
                a.gamma, a.w)
    simulate = Scale("simulate", a.f_ttft, a.c_ttft, a.f_tpot, a.c_tpot,
                     a.gamma, a.w)
    official = Scale("official", 200.0, 6000.0, 8.0, 100.0, 2.0, 0.5)
    strict = Scale("strict", 20.0, 6000.0, 1.0, 100.0, 2.0, 0.5)
    scales = [btc, simulate, official, strict]

    files = []
    for pat in a.paths:
        files.extend(sorted(glob.glob(pat)))
    if not files:
        print("Khong tim thay file nao khop: %s" % " ".join(a.paths), file=sys.stderr)
        return 1

    rows = []
    for f in files:
        raw = parse(f, a.phase)
        if not raw["n"]:
            continue
        rows.append({"run": run_label(f), "path": f, "raw": raw,
                     "sc": {s.name: score(raw, s) for s in scales},
                     "ttft": stats(raw["ttfts"]), "tpot": stats(raw["tpots"]),
                     "osl": stats(raw["osls"]), "isl": stats(raw["isls"])})
    if not rows:
        print("Khong co request nao o phase %s." % a.phase, file=sys.stderr)
        return 1

    rows.sort(key=lambda r: -r["sc"]["btc"]["ers"])

    print()
    print("  THANG CHAM (chi ha floor, giu nguyen ceiling):")
    for s in scales:
        mark = ("  <== CHINH (BTC cong bo 2026-09-08)" if s.name == "btc"
                else "  (gia lap cu, san 0 - chi de so nguoc so cu)"
                if s.name == "simulate" else "")
        print("    " + str(s) + mark)
    print()

    print("=" * 104)
    print("  DIEM ERS  (= trung binh tung request, KHONG phai percentile)")
    print("=" * 104)
    print("  %-24s %5s %5s | %9s %9s %9s %9s | %7s %7s | %s %s"
          % ("run", "N", "ZERO", "BTC", "simulate", "official", "strict",
             "s_ttft", "s_tpot", "kep@1.0 t/p", "chet t/p"))
    print("  " + "-" * 116)
    for r in rows:
        b = r["sc"]["btc"]
        print("  %-24s %5d %5d | %9.4f %9.4f %9.4f %9.4f | %7.4f %7.4f | %d/%d %d/%d"
              % (r["run"], r["raw"]["n"], r["raw"]["zero"],
                 b["ers"], r["sc"]["simulate"]["ers"],
                 r["sc"]["official"]["ers"], r["sc"]["strict"]["ers"],
                 b["s_ttft"], b["s_tpot"],
                 b["sat_ttft"], b["sat_tpot"], b["dead_ttft"], b["dead_tpot"]))
    print("  (s_ttft / s_tpot / kep@1.0 / chet la cua thang BTC)")
    print("  ZERO = request loi/huy (4xx do vuot max-model-len, timeout...) -> tinh 0 diem.")

    print()
    print("=" * 104)
    print("  RAW LATENCY - not clamped, not normalised. This is what the kernels actually did.")
    print("  TTFT/TPOT in ms, ISL/OSL in tokens.")
    print("=" * 104)
    for metric, fmt in (("ttft", "%9.0f"), ("tpot", "%9.2f"),
                        ("isl", "%9.0f"), ("osl", "%9.0f")):
        print("  %s" % metric.upper())
        print("    %-22s %9s %9s %9s %9s %9s %9s %9s"
              % ("run", "min", "mean", "p50", "p90", "p95", "p99", "max"))
        for r in rows:
            st = r[metric]
            print(("    %-22s" + fmt * 7)
                  % (r["run"], st["min"], st["mean"], st["p50"], st["p90"],
                     st["p95"], st["p99"], st["max"]))
        print()

    print("=" * 104)
    for r in rows:
        s = r["sc"]["btc"]
        tot = len(r["raw"]["ttfts"])
        if not tot:
            continue
        if s["sat_ttft"] or s["sat_tpot"]:
            print("  [%s] thang BTC: %d/%d request da kep TTFT@1.0 (<=%gms), %d/%d kep TPOT@1.0 (<=%gms)."
                  % (r["run"], s["sat_ttft"], tot, btc.f_ttft,
                     s["sat_tpot"], tot, btc.f_tpot))
            print("    -> a clamped request cannot score any higher; further work only pays on the rest.")
        else:
            print("  [%s] thang BTC: 0 request kep 1.0" % r["run"])
        if s["dead_ttft"] or s["dead_tpot"]:
            print("    MAT TRANG (thang BTC): %d/%d request TTFT=0 diem (>%gms), %d/%d TPOT=0 diem (>%gms)."
                  % (s["dead_ttft"], tot, btc.c_ttft,
                     s["dead_tpot"], tot, btc.c_tpot))
        sim = r["sc"]["simulate"]
        print("    Doi chieu thang gia lap cu (C 6000/100): ERS %.4f -> chenh %+.4f so thang BTC."
              % (sim["ers"], sim["ers"] - s["ers"]))
    print("=" * 104)

    if a.json:
        out = []
        for r in rows:
            out.append({
                "run": r["run"], "path": r["path"],
                "n": r["raw"]["n"], "zero": r["raw"]["zero"],
                "ers": r["sc"],
                "scales": {s.name: {"f_ttft": s.f_ttft, "c_ttft": s.c_ttft,
                                    "f_tpot": s.f_tpot, "c_tpot": s.c_tpot,
                                    "gamma": s.gamma, "w": s.w} for s in scales},
                "latency": {k: r[k] for k in ("ttft", "tpot", "isl", "osl")},
            })
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
        print("  JSON -> %s" % a.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
