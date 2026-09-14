#!/usr/bin/env python3
"""ers_loss.py <profile_export.jsonl> - break down ERS SCORE LOSS on the BTC scale (2026-09-08).

    ERS = mean_i(0.5*s_ttft + 0.5*s_tpot),  s = clamp((C-x)/(C-F),0,1)^2
    TTFT: F=100 ms  C=2000 ms      TPOT: F=1 ms  C=50 ms

Why this exists instead of just looking at ERS: the floor F=100 ms means a request faster than
100 ms is already CLAMPED at 1.0 (optimizing it further earns nothing), and the ceiling C=2000 ms
means a request slower than 2 s has already lost everything (dragging it back to 2.0 s earns
nothing). Score only moves in the MIDDLE BAND, so find which band the loss is in before optimizing.

Prints: score loss by TTFT / TPOT band, TTFT by ISL (to tell whether prefill is the culprit),
and sensitivity: "shave N ms off TTFT / scale TPOT by f, and ERS goes up by this much".
The sensitivity part is RECOMPUTED FROM THE MEASURED NUMBERS, not a real run.
"""
import json, sys

F_T, C_T, F_P, C_P = 100.0, 2000.0, 1.0, 50.0


def s(x, F, C, g=2.0):
    v = (C - x) / (C - F)
    v = 0.0 if v < 0 else (1.0 if v > 1 else v)
    return v ** g


def load(path):
    rows, dead_zero = [], 0
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        md, m = r.get("metadata", {}), r.get("metrics", {})
        if md.get("benchmark_phase") != "profiling":
            continue
        osl = m.get("output_sequence_length", {}).get("value", 0)
        ttft = m.get("time_to_first_token", {}).get("value")
        if md.get("was_cancelled") or not osl or ttft is None:
            dead_zero += 1
            continue
        dec = m.get("decode_duration", {}).get("value")
        if dec is None:
            dec = m.get("request_latency", {}).get("value", ttft) - ttft
        rows.append((ttft, dec / (osl - 1) if osl > 1 else 0.0,
                     m.get("input_sequence_length", {}).get("value", 0), osl))
    return rows, dead_zero


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    rows, zero = load(sys.argv[1])
    n = len(rows) + zero
    if not rows:
        print("khong co request nao o phase profiling")
        return 1
    ers = sum(0.5 * s(t, F_T, C_T) + 0.5 * s(p, F_P, C_P) for t, p, _, _ in rows) / n
    print("N=%d (loi/huy=%d, tinh 0 diem)  ERS(BTC)=%.4f" % (n, zero, ers))
    if zero:
        print("  !! %d requests errored -> %.4f ERS lost outright. Check --max-model-len (see airace/scripts/serve.sh)."
              % (zero, 1.0 * zero / n))
    print()
    print("MAT DIEM THEO DAI TTFT (moi request dong gop toi da 0.5):")
    tot = 0.0
    for lo, hi in [(0, 100), (100, 250), (250, 500), (500, 1000), (1000, 2000), (2000, 10 ** 9)]:
        sel = [r for r in rows if lo <= r[0] < hi]
        if not sel:
            continue
        loss = sum(0.5 * (1 - s(t, F_T, C_T)) for t, _, _, _ in sel) / n
        tot += loss
        tag = "  <- da kep 1.0" if hi == 100 else ("  <- mat trang" if lo == 2000 else "")
        print("  TTFT %5d-%-7s : %4d req (%4.1f%%)  mat %.4f  | ISL tb %7.0f OSL tb %6.0f%s"
              % (lo, "inf" if hi > 10 ** 8 else hi, len(sel), 100 * len(sel) / n, loss,
                 sum(r[2] for r in sel) / len(sel), sum(r[3] for r in sel) / len(sel), tag))
    print("  -> tong mat tu TTFT: %.4f" % tot)
    print()
    print("MAT DIEM THEO DAI TPOT:")
    totp = 0.0
    for lo, hi in [(0, 2), (2, 5), (5, 10), (10, 20), (20, 50), (50, 10 ** 9)]:
        sel = [r for r in rows if lo <= r[1] < hi]
        if not sel:
            continue
        loss = sum(0.5 * (1 - s(p, F_P, C_P)) for _, p, _, _ in sel) / n
        totp += loss
        print("  TPOT %3d-%-5s ms : %4d req (%4.1f%%)  mat %.4f  | OSL tb %6.0f"
              % (lo, "inf" if hi > 10 ** 8 else hi, len(sel), 100 * len(sel) / n, loss,
                 sum(r[3] for r in sel) / len(sel)))
    print("  -> tong mat tu TPOT: %.4f" % totp)
    print()
    print("TTFT BY INPUT LENGTH (if p50 does not grow with ISL the cost is fixed overhead, NOT prefill):")
    for lo, hi in [(0, 10000), (10000, 50000), (50000, 100000), (100000, 200000), (200000, 10 ** 9)]:
        sel = sorted(r[0] for r in rows if lo <= r[2] < hi)
        if not sel:
            continue
        print("  ISL %6d-%-8s : %4d req  TTFT p50 %6.0f p90 %6.0f max %6.0f  | chet(>2s) %d"
              % (lo, "inf" if hi > 10 ** 8 else hi, len(sel), sel[len(sel) // 2],
                 sel[min(len(sel) - 1, int(.9 * len(sel)))], sel[-1],
                 sum(1 for x in sel if x > 2000)))
    print()
    print("SENSITIVITY (recomputed on the measured latencies, NOT a new run):")
    for d in (25, 50, 75, 100, 150):
        e = sum(0.5 * s(max(t - d, 0), F_T, C_T) + 0.5 * s(p, F_P, C_P) for t, p, _, _ in rows) / n
        print("  moi request bot %3d ms TTFT : ERS %.4f  (%+.4f)" % (d, e, e - ers))
    for f in (0.9, 0.8, 0.7):
        e = sum(0.5 * s(t, F_T, C_T) + 0.5 * s(p * f, F_P, C_P) for t, p, _, _ in rows) / n
        print("  TPOT x%.1f                    : ERS %.4f  (%+.4f)" % (f, e, e - ers))
    return 0


if __name__ == "__main__":
    sys.exit(main())
