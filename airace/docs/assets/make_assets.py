#!/usr/bin/env python3
"""Generate the README artwork: a wordmark and an architecture diagram, in a light and a dark palette.

    python3 airace/docs/assets/make_assets.py

Writes airace-banner-{light,dark}.svg and airace-architecture-{light,dark}.svg next to this file. The
README picks the right one with <picture media="(prefers-color-scheme: dark)">. Keeping both in one
generator is the point: the two palettes cannot drift apart.

Plain SVG with no external fonts, so GitHub renders it inline and it stays sharp at any width.
"""

import os

LIGHT = dict(
    bg="#ffffff", panel="#f6f8fa", panel2="#eef2f6", line="#d0d7de", fg="#1f2328", dim="#59636e",
    accent="#0969da", accent_soft="#ddf4ff", good="#1a7f37", good_soft="#dafbe1",
    warn="#9a6700", warn_soft="#fff8c5", bad="#cf222e", bad_soft="#ffebe9", shadow="#00000010",
)
DARK = dict(
    bg="#0d1117", panel="#161b22", panel2="#1c2430", line="#30363d", fg="#e6edf3", dim="#9198a1",
    accent="#4493f8", accent_soft="#0c2d6b", good="#3fb950", good_soft="#0f2f18",
    warn="#d29922", warn_soft="#3a2d09", bad="#f85149", bad_soft="#42161a", shadow="#00000040",
)

FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif"
MONO = "ui-monospace,SFMono-Regular,'SF Mono',Menlo,Consolas,monospace"


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def banner(c):
    """Wordmark: AI RACE in heavy italic red with a white outline, the way the event brands it."""
    red, deep, outline = "#e01b2d", "#8c0f1c", c["bg"]
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 200" width="900" height="200" role="img" aria-label="airace">
  <rect width="900" height="200" rx="16" fill="{c['bg']}"/>
  <g font-family="{FONT}" font-size="76" font-weight="800" font-style="italic" text-anchor="middle" letter-spacing="1">
    <text x="452" y="100" fill="{deep}" opacity=".55">AI RACE</text>
    <text x="450" y="98" fill="{red}" stroke="{outline}" stroke-width="7" paint-order="stroke" stroke-linejoin="round">AI RACE</text>
  </g>
  <g font-family="{FONT}" text-anchor="middle">
    <text x="450" y="136" font-size="17.5" fill="{c['dim']}">Qwen3.8-27B-FP8 on a single H200, three and a half times faster</text>
    <g font-family="{MONO}" font-size="13">
      <rect x="236" y="154" width="188" height="28" rx="14" fill="{c['panel']}" stroke="{c['line']}"/>
      <text x="330" y="173" fill="{c['dim']}">vLLM v0.28.0 fork</text>
      <rect x="436" y="154" width="228" height="28" rx="14" fill="{red}" fill-opacity=".12" stroke="{red}" stroke-opacity=".5"/>
      <text x="550" y="173" fill="{red}">ERS 0.2327 &#8594; 0.8727</text>
    </g>
  </g>
</svg>
"""


def box(x, y, w, h, fill, stroke, title, lines, c, title_color=None, mono_first=False, rx=12):
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}"/>']
    out.append(f'<text x="{x + 16}" y="{y + 27}" font-size="15" font-weight="700" fill="{title_color or c["fg"]}">{esc(title)}</text>')
    ly = y + 50
    for i, ln in enumerate(lines):
        fam = MONO if (mono_first and i == 0) else FONT
        size = 12 if fam == MONO else 13
        out.append(f'<text x="{x + 16}" y="{ly}" font-size="{size}" font-family="{fam}" fill="{c["dim"]}">{esc(ln)}</text>')
        ly += 20
    return "".join(out)


def arrow(x1, y, x2, c, label=None, sub=None):
    mid = (x1 + x2) / 2
    s = [f'<line x1="{x1}" y1="{y}" x2="{x2 - 9}" y2="{y}" stroke="{c["accent"]}" stroke-width="2"/>',
         f'<path d="M{x2} {y} l-10 -5 v10 z" fill="{c["accent"]}"/>']
    if label:
        s.append(f'<text x="{mid}" y="{y - 12}" text-anchor="middle" font-size="12.5" font-family="{MONO}" fill="{c["accent"]}">{esc(label)}</text>')
    if sub:
        s.append(f'<text x="{mid}" y="{y + 20}" text-anchor="middle" font-size="11.5" fill="{c["dim"]}">{esc(sub)}</text>')
    return "".join(s)


def architecture(c):
    W, H = 1240, 600
    p = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
         f'aria-label="airace serving architecture"><rect width="{W}" height="{H}" rx="16" fill="{c["bg"]}"/>',
         f'<g font-family="{FONT}">']

    p.append(f'<text x="34" y="44" font-size="17" font-weight="700" fill="{c["fg"]}">Serving path</text>')
    p.append(f'<text x="34" y="66" font-size="13" fill="{c["dim"]}">Agentic traces: prompts average 112k tokens, the longest served is 300k, and only about 6% of a prompt is genuinely new.</text>')

    # client
    p.append(box(34, 92, 210, 108, c["panel"], c["line"], "Client", [
        "aiperf, or any OpenAI",
        "chat client. Streaming,",
        "ISL 4k - 500k.",
    ], c))

    p.append(arrow(252, 146, 316, c))

    # proxy
    p.append(box(324, 92, 300, 250, c["bad_soft"], c["bad"], "Speculative-prefill proxy", [
        ":8000  Qwen2.5-0.5B scorer",
        "Every user or tool message",
        "of 4096+ tokens is scored by",
        "attention from a constructed",
        "query, cut to KEEP = 0.20,",
        "then frozen by sha256 so the",
        "next turn still hits the cache.",
        "BM25 refill for late questions.",
    ], c, title_color=c["bad"], mono_first=True))

    p.append(arrow(632, 146, 700, c, "-62%", "110,906 -> 41,923 tokens"))

    # engine
    p.append(f'<rect x="708" y="92" width="498" height="404" rx="14" fill="{c["panel"]}" stroke="{c["line"]}"/>')
    p.append(f'<text x="726" y="119" font-size="15" font-weight="700" fill="{c["fg"]}">vLLM v0.28 engine &#183; this fork</text>')
    p.append(f'<text x="726" y="140" font-size="12" font-family="{MONO}" fill="{c["dim"]}">:8001  block 1664  fp8 KV  mml 500000</text>')
    p.append(f'<text x="726" y="162" font-size="12.5" fill="{c["dim"]}">Rust frontend &#8594; V1 scheduler &#8594; chunked prefill</text>')
    p.append(f'<text x="726" y="181" font-size="12.5" fill="{c["dim"]}">prefix cache 88.5% &#183; CPU KV offload 143 GiB &#183; ptail checkpoint</text>')

    p.append(box(726, 196, 224, 148, c["accent_soft"], c["accent"], "Prefill", [
        "FA3 fp8, D9 column-major V",
        "DeepGEMM + Triton quantizer",
        "GDN core in CUDA graphs",
        "0 preemptions",
    ], c, title_color=c["accent"]))

    p.append(box(964, 196, 224, 148, c["good_soft"], c["good"], "Decode", [
        "DFlash2 drafter K=7 (int4)",
        "n-gram overlay, lossless",
        "ASD verifier, budget B=16",
        "Humming W4A16 MLP, int8 head",
    ], c, title_color=c["good"]))

    # results strip inside engine
    p.append(f'<rect x="726" y="360" width="462" height="118" rx="12" fill="{c["panel2"]}" stroke="{c["line"]}"/>')
    p.append(f'<text x="744" y="385" font-size="13" font-weight="700" fill="{c["fg"]}">Measured, organizer command, 900 s at concurrency 20</text>')
    stats = [("ERS", "0.8727", "from 0.2327"), ("TTFT p50", "204 ms", "from 927 ms"),
             ("TPOT p50", "3.24 ms", "from 31.0 ms"), ("Requests", "507", "from 138")]
    for i, (k, v, s) in enumerate(stats):
        x = 744 + i * 114
        p.append(f'<text x="{x}" y="{408}" font-size="11" fill="{c["dim"]}">{esc(k)}</text>')
        p.append(f'<text x="{x}" y="{434}" font-size="21" font-weight="700" font-family="{MONO}" fill="{c["fg"]}">{esc(v)}</text>')
        p.append(f'<text x="{x}" y="{454}" font-size="11" fill="{c["dim"]}">{esc(s)}</text>')

    # return arrow
    p.append(f'<path d="M708 520 H 140 v -300" fill="none" stroke="{c["good"]}" stroke-width="2" stroke-dasharray="5 4"/>')
    p.append(f'<path d="M140 212 l-5 10 h10 z" fill="{c["good"]}"/>')
    p.append(f'<text x="424" y="542" text-anchor="middle" font-size="12.5" font-family="{MONO}" fill="{c["good"]}">streamed tokens &#183; 4.73 tokens per forward step</text>')

    # proxy note
    p.append(f'<text x="324" y="372" font-size="12" fill="{c["dim"]}">Cutting the prompt is worth three times</text>')
    p.append(f'<text x="324" y="390" font-size="12" fill="{c["dim"]}">all of our capacity engineering: it shortens</text>')
    p.append(f'<text x="324" y="408" font-size="12" fill="{c["dim"]}">prefill, the per-step KV read and the queue</text>')
    p.append(f'<text x="324" y="426" font-size="12" fill="{c["dim"]}">at the same time.</text>')

    p.append("</g></svg>\n")
    return "".join(p)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    for name, fn in (("banner", banner), ("architecture", architecture)):
        for theme, pal in (("light", LIGHT), ("dark", DARK)):
            path = os.path.join(here, "airace-%s-%s.svg" % (name, theme))
            with open(path, "w", encoding="utf-8") as f:
                f.write(fn(pal))
            print("wrote", os.path.relpath(path, os.path.dirname(os.path.dirname(os.path.dirname(here)))))


if __name__ == "__main__":
    main()
