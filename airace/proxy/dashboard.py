# SPDX-License-Identifier: Apache-2.0
"""A serving console for the airace stack, served by the proxy itself.

Open http://<host>:8000/ while the stack is running. The page shows what the two containers are doing
right now - how much of each prompt the speculative-prefill proxy is throwing away, how well the prefix
cache is holding, how many tokens each forward step produces - and lets you talk to the model.

It is read-only and off the request path: the page polls ``GET /airace/stats``, which reads the proxy's
own counter dict and scrapes the engine's Prometheus endpoint. Nothing a client sends is routed through
this module, and the only cost while a benchmark runs is one metrics scrape per second per open tab -
and the page stops polling entirely when its tab is hidden.

Wire-up is three lines in the proxy (see ``register`` below), and the whole page is one self-contained
HTML string - no CDN, no build step, nothing to install.
"""

import time

from aiohttp import web


# --------------------------------------------------------------------------------------- engine metrics
def _parse_prometheus(text):
    """Pull the handful of vLLM series the console shows out of the Prometheus text format."""
    out = {}
    for line in text.splitlines():
        if not line or line[0] == "#":
            continue
        try:
            name, value = line.rsplit(" ", 1)
            value = float(value)
        except ValueError:
            continue
        if "{" in name:
            name = name[: name.index("{")]
        if name.endswith("_total") or name.endswith("_sum") or name.endswith("_count"):
            out[name] = out.get(name, 0.0) + value
        else:
            out.setdefault(name, value)
    return out


def _engine_view(m):
    def tot(n):
        return m.get(n + "_total", m.get(n, 0.0)) or 0.0

    def avg(n):
        c = tot(n + "_count")
        return (tot(n + "_sum") / c) if c else 0.0

    hits, queries = tot("vllm:prefix_cache_hits"), tot("vllm:prefix_cache_queries")
    drafts = tot("vllm:spec_decode_num_drafts")
    draft_tokens = tot("vllm:spec_decode_num_draft_tokens")
    accepted = tot("vllm:spec_decode_num_accepted_tokens")
    prompt_tokens = avg("vllm:request_prompt_tokens")
    return {
        "running": m.get("vllm:num_requests_running", 0.0),
        "waiting": m.get("vllm:num_requests_waiting", 0.0),
        "kv_usage": 100.0 * m.get("vllm:kv_cache_usage_perc", 0.0),
        "prefix_hit": 100.0 * hits / queries if queries else 0.0,
        "prompt_tokens": prompt_tokens,
        "kv_computed": avg("vllm:request_prefill_kv_computed_tokens"),
        "kv_computed_pct": 100.0 * avg("vllm:request_prefill_kv_computed_tokens") / prompt_tokens if prompt_tokens else 0.0,
        "prefill_ms": avg("vllm:request_prefill_time_seconds") * 1000.0,
        "queue_ms": avg("vllm:request_queue_time_seconds") * 1000.0,
        "ttft_ms": avg("vllm:time_to_first_token_seconds") * 1000.0,
        "tpot_ms": avg("vllm:inter_token_latency_seconds") * 1000.0,   # what vLLM 0.28 calls TPOT
        "acceptance": 100.0 * accepted / draft_tokens if draft_tokens else 0.0,
        "tokens_per_step": tot("vllm:generation_tokens") / drafts if drafts else 1.0,
        "preemptions": tot("vllm:num_preemptions"),
        "generated": tot("vllm:generation_tokens"),
        "finished": tot("vllm:request_success"),
    }


# ------------------------------------------------------------------------------------------- handlers
def _make_stats_handler(cfg, stats, cache, units, backend, started):
    prev = {"t": None, "requests": 0, "generated": 0.0, "score_ms": 0.0, "pruned": 0}

    async def handle(request):
        proxy = dict(stats)
        proxy["cache_size"] = len(cache)
        proxy["units_size"] = len(units)
        tokens_in = max(1.0, proxy.get("tokens_in", 0))
        proxy["keep_pct"] = 100.0 * proxy.get("tokens_kept", 0) / tokens_in
        pruned = proxy.get("pruned_msgs", 0)
        proxy["score_ms_per_msg"] = proxy.get("score_ms", 0.0) / pruned if pruned else 0.0
        proxy["proxy_ms_per_req"] = proxy.get("proxy_ms", 0.0) / max(1, proxy.get("requests", 0))

        engine = {}
        try:
            async with request.app["session"].get(backend + "/metrics", timeout=3) as r:
                if r.status == 200:
                    engine = _engine_view(_parse_prometheus(await r.text()))
        except Exception:
            engine = {}

        now = time.time()
        rate = {"requests_per_s": 0.0, "tokens_per_s": 0.0, "prunes_per_s": 0.0}
        if prev["t"] is not None and now > prev["t"]:
            dt = now - prev["t"]
            rate["requests_per_s"] = max(0.0, (proxy.get("requests", 0) - prev["requests"]) / dt)
            rate["prunes_per_s"] = max(0.0, (pruned - prev["pruned"]) / dt)
            if engine:
                rate["tokens_per_s"] = max(0.0, (engine.get("generated", 0.0) - prev["generated"]) / dt)
        prev.update(t=now, requests=proxy.get("requests", 0), pruned=pruned,
                    generated=engine.get("generated", prev["generated"]), score_ms=proxy.get("score_ms", 0.0))

        return web.json_response({
            "uptime_s": now - started,
            "config": cfg,
            "proxy": proxy,
            "engine": engine,
            "rate": rate,
            "engine_up": bool(engine),
        })

    return handle


async def _handle_index(request):
    return web.Response(text=_PAGE, content_type="text/html")


def register(app, cfg, stats, cache, units, backend):
    """Add the console to the proxy's aiohttp app.

    Call this BEFORE the catch-all passthrough route, or every path would be forwarded to the engine.
    ``stats`` / ``cache`` / ``units`` are the proxy's live objects and are only ever read.
    """
    started = time.time()
    app.router.add_get("/", _handle_index)
    app.router.add_get("/airace", _handle_index)
    app.router.add_get("/airace/stats", _make_stats_handler(cfg, stats, cache, units, backend, started))


# ------------------------------------------------------------------------------------------------ page
_PAGE = r"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>airace - serving console</title>
<style>
  :root{
    --bg:#0b0f14; --panel:#121820; --panel2:#161d27; --line:#243040; --fg:#e6edf3; --dim:#8b9bb0;
    --accent:#4da3ff; --good:#3fb950; --warn:#d29922; --bad:#f85149; --mono:ui-monospace,SFMono-Regular,"SF Mono",Menlo,Consolas,monospace;
  }
  @media (prefers-color-scheme: light){
    :root{ --bg:#f6f8fa; --panel:#fff; --panel2:#f0f3f6; --line:#d8dee4; --fg:#1f2328; --dim:#636c76; --accent:#0969da; }
  }
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
  header{display:flex;align-items:center;gap:14px;padding:16px 22px;border-bottom:1px solid var(--line);background:var(--panel)}
  .logo{font-weight:700;letter-spacing:-.4px;font-size:18px}
  .logo span{color:var(--accent)}
  .sub{color:var(--dim);font-size:12.5px}
  .dot{width:8px;height:8px;border-radius:50%;background:var(--bad);display:inline-block;margin-right:6px;vertical-align:1px}
  .dot.on{background:var(--good);box-shadow:0 0 0 3px color-mix(in srgb,var(--good) 25%,transparent)}
  .pill{margin-left:auto;display:flex;gap:8px;flex-wrap:wrap}
  .pill code{background:var(--panel2);border:1px solid var(--line);border-radius:999px;padding:3px 10px;font-family:var(--mono);font-size:11.5px;color:var(--dim)}
  main{padding:20px 22px 40px;max-width:1500px;margin:0 auto}
  h2{font-size:12px;text-transform:uppercase;letter-spacing:.08em;color:var(--dim);margin:26px 0 10px;font-weight:600}
  h2:first-child{margin-top:4px}
  .grid{display:grid;gap:12px;grid-template-columns:repeat(auto-fit,minmax(190px,1fr))}
  .card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:14px 16px}
  .card .k{color:var(--dim);font-size:11.5px;text-transform:uppercase;letter-spacing:.06em}
  .card .v{font-family:var(--mono);font-size:26px;font-weight:600;margin-top:6px;letter-spacing:-.5px}
  .card .u{font-size:13px;color:var(--dim);font-weight:400;margin-left:3px}
  .card .s{color:var(--dim);font-size:12px;margin-top:3px}
  .card canvas{display:block;width:100%;height:34px;margin-top:8px}
  .bar{height:7px;border-radius:99px;background:var(--panel2);overflow:hidden;margin-top:10px;border:1px solid var(--line)}
  .bar i{display:block;height:100%;background:var(--accent);transition:width .45s ease}
  .bar i.good{background:var(--good)} .bar i.warn{background:var(--warn)} .bar i.bad{background:var(--bad)}
  .split{display:grid;gap:12px;grid-template-columns:1.1fr .9fr}
  @media (max-width:1040px){.split{grid-template-columns:1fr}}
  .panel{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:16px 18px}
  .panel h3{margin:0 0 4px;font-size:14px}
  .panel p.hint{margin:0 0 14px;color:var(--dim);font-size:12.5px}
  table{width:100%;border-collapse:collapse;font-size:13px}
  td{padding:7px 0;border-bottom:1px solid var(--line)}
  tr:last-child td{border-bottom:0}
  td.n{text-align:right;font-family:var(--mono)}
  td.lbl{color:var(--dim)}
  #log{height:270px;overflow:auto;background:var(--panel2);border:1px solid var(--line);border-radius:10px;padding:12px;font:12.5px/1.6 var(--mono);white-space:pre-wrap;word-break:break-word}
  #log .me{color:var(--accent)} #log .err{color:var(--bad)}
  .row{display:flex;gap:8px;margin-top:10px}
  input,button,select{font:inherit;border-radius:9px;border:1px solid var(--line);background:var(--panel2);color:var(--fg);padding:9px 12px}
  input{flex:1;font-family:var(--mono);font-size:13px}
  button{cursor:pointer;background:var(--accent);color:#fff;border-color:transparent;font-weight:600;padding:9px 18px}
  button:disabled{opacity:.5;cursor:default}
  footer{color:var(--dim);font-size:12px;margin-top:26px;text-align:center}
  a{color:var(--accent)}
</style></head><body>

<header>
  <div>
    <div class="logo">ai<span>race</span></div>
    <div class="sub">Qwen3.8-27B-FP8 &middot; one H200 &middot; speculative prefill + DFlash2 + ASD</div>
  </div>
  <div class="pill" id="pills"></div>
</header>

<main>
  <h2>Right now</h2>
  <div class="grid" id="live"></div>

  <h2>Speculative prefill</h2>
  <div class="split">
    <div class="panel">
      <h3>How much of each prompt reaches the model</h3>
      <p class="hint">Messages of at least <b id="minTok">4096</b> tokens are scored by a 0.5B model and cut to the
      keep ratio, then frozen by content hash so the next turn still hits the prefix cache.</p>
      <div id="keepBar"></div>
      <table id="pruneTbl"></table>
    </div>
    <div class="panel">
      <h3>Engine</h3>
      <p class="hint">Read from the engine's Prometheus endpoint once per second.</p>
      <table id="engTbl"></table>
    </div>
  </div>

  <h2>Try it</h2>
  <div class="panel">
    <h3>Chat with the served model</h3>
    <p class="hint">Goes through the proxy exactly like benchmark traffic: same pruning, same engine, streamed back token by token.</p>
    <div id="log"></div>
    <div class="row">
      <input id="msg" placeholder="Ask something, or paste a long document to watch it get pruned" autocomplete="off">
      <button id="send">Send</button>
    </div>
  </div>

  <footer>airace &middot; <a href="https://github.com/damanhduc140902/airace">source</a> &middot; polls <code>/airace/stats</code></footer>
</main>

<script>
const $ = s => document.querySelector(s);
const hist = {};
const fmt = (n, d=0) => n===undefined||n===null||!isFinite(n) ? "-" : n.toLocaleString(undefined,{minimumFractionDigits:d,maximumFractionDigits:d});
const compact = n => !isFinite(n) ? "-" : n>=1e9 ? (n/1e9).toFixed(1)+"B" : n>=1e6 ? (n/1e6).toFixed(1)+"M" : n>=1e3 ? (n/1e3).toFixed(1)+"k" : String(Math.round(n));

function spark(id, v, color){
  const a = hist[id] = hist[id] || [];
  a.push(v); if (a.length > 180) a.shift();
  const c = document.getElementById(id); if (!c) return;
  const dpr = window.devicePixelRatio || 1, w = c.clientWidth, h = 34;
  if (c.width !== w*dpr || c.height !== h*dpr){ c.width = w*dpr; c.height = h*dpr; }
  const g = c.getContext("2d"); g.setTransform(dpr,0,0,dpr,0,0); g.clearRect(0,0,w,h);
  if (a.length < 2) return;
  const mx = Math.max(...a, 1e-9), mn = Math.min(...a, 0), sp = (mx-mn)||1;
  const x = i => i*(w/(a.length-1)), y = val => h-2 - ((val-mn)/sp)*(h-6);
  g.beginPath(); a.forEach((val,i)=> i?g.lineTo(x(i),y(val)):g.moveTo(x(i),y(val)));
  g.strokeStyle = color; g.lineWidth = 1.6; g.lineJoin="round"; g.stroke();
  g.lineTo(x(a.length-1),h); g.lineTo(0,h); g.closePath();
  g.fillStyle = color.replace("rgb","rgba").replace(")",",0.13)"); g.fill();
}

function card(id, k, v, u, s, color){
  return `<div class="card"><div class="k">${k}</div><div class="v">${v}<span class="u">${u||""}</span></div>
          <div class="s">${s||""}</div><canvas id="${id}"></canvas></div>`;
}
function bar(pct, cls, label){
  return `<div class="s" style="display:flex;justify-content:space-between"><span>${label}</span><span>${fmt(pct,1)}%</span></div>
          <div class="bar"><i class="${cls}" style="width:${Math.max(0,Math.min(100,pct))}%"></i></div>`;
}
const rows = pairs => pairs.map(([k,v]) => `<tr><td class="lbl">${k}</td><td class="n">${v}</td></tr>`).join("");

let built = false;
async function tick(){
  let d; try { d = await (await fetch("/airace/stats")).json(); } catch(e){ return; }
  const p = d.proxy || {}, e = d.engine || {}, r = d.rate || {}, c = d.config || {};

  $("#pills").innerHTML =
    `<code><span class="dot ${d.engine_up?"on":""}"></span>${d.engine_up?"engine up":"engine down"}</code>`
    + `<code>keep ${c.keep}</code><code>ASD B=${c.asd_b}</code><code>n-gram N=${c.ngram}</code>`
    + `<code>uptime ${Math.floor(d.uptime_s/3600)}h${String(Math.floor(d.uptime_s/60)%60).padStart(2,"0")}m</code>`;

  if (!built){
    $("#live").innerHTML =
      card("s1","Requests","0","","")+card("s2","Time to first token (avg)","0","ms","")+
      card("s3","Time per output token (avg)","0","ms","")+card("s4","Tokens / forward step","0","","")+
      card("s5","Prefix cache hit","0","%","")+card("s6","Prompt kept","0","%","");
    built = true;
  }
  const set = (i,v,u,s) => { const el=$("#"+i)?.closest(".card"); if(!el) return;
    el.querySelector(".v").innerHTML = v + (u?`<span class="u">${u}</span>`:""); el.querySelector(".s").textContent = s||""; };

  set("s1", compact(p.requests||0), "", `${fmt(r.requests_per_s,2)}/s in flight ${fmt(e.running||0,0)} queued ${fmt(e.waiting||0,0)}`);
  set("s2", fmt(e.ttft_ms,0), "ms", `since start &middot; proxy adds ${fmt(p.proxy_ms_per_req,0)} ms`);
  set("s3", fmt(e.tpot_ms,2), "ms", `since start &middot; ${compact(r.tokens_per_s)} tok/s now`);
  set("s4", fmt(e.tokens_per_step,2), "", `draft acceptance ${fmt(e.acceptance,1)}%`);
  set("s5", fmt(e.prefix_hit,1), "%", `${compact(e.kv_computed)} of ${compact(e.prompt_tokens)} tokens recomputed`);
  set("s6", fmt(p.keep_pct,1), "%", `${compact(p.tokens_in)} in, ${compact(p.tokens_kept)} kept`);

  spark("s1", r.requests_per_s||0, "rgb(77,163,255)");
  spark("s2", e.ttft_ms||0, "rgb(210,153,34)");
  spark("s3", e.tpot_ms||0, "rgb(63,185,80)");
  spark("s4", e.tokens_per_step||0, "rgb(63,185,80)");
  spark("s5", e.prefix_hit||0, "rgb(77,163,255)");
  spark("s6", p.keep_pct||0, "rgb(248,81,73)");

  $("#minTok").textContent = c.min_tokens;
  $("#keepBar").innerHTML =
      bar(p.keep_pct||0, "bad", "tokens kept after pruning")
    + bar(e.prefix_hit||0, "good", "prefix cache hit")
    + bar(e.kv_usage||0, (e.kv_usage||0)>90?"warn":"", "KV cache used");
  $("#pruneTbl").innerHTML = rows([
    ["messages pruned", compact(p.pruned_msgs||0)],
    ["frozen cuts reused", compact(p.cache_hits||0)],
    ["scorer time per pruned message", fmt(p.score_ms_per_msg,0)+" ms"],
    ["scorer fell back to the heuristic", fmt(p.scorer_fallback||0,0)],
    ["BM25 refills issued", compact(p.refill_msgs||0)],
  ]);
  $("#engTbl").innerHTML = rows([
    ["prefill per request", fmt(e.prefill_ms,0)+" ms"],
    ["queue per request", fmt(e.queue_ms,1)+" ms"],
    ["KV recomputed per request", compact(e.kv_computed)+" ("+fmt(e.kv_computed_pct,1)+"% of prompt)"],
    ["draft acceptance", fmt(e.acceptance,1)+"%"],
    ["preemptions", fmt(e.preemptions||0,0)],
    ["requests finished", compact(e.finished||0)],
  ]);
}

const log = $("#log");
function say(cls, text){ const s=document.createElement("span"); if(cls) s.className=cls; s.textContent=text; log.appendChild(s); log.scrollTop=log.scrollHeight; }
async function send(){
  const box = $("#msg"), text = box.value.trim(); if (!text) return;
  box.value = ""; $("#send").disabled = true;
  say("me", (log.textContent?"\n\n":"") + "you  " + text + "\n\n"); say(null, "model  ");
  try{
    const res = await fetch("/v1/chat/completions", {method:"POST", headers:{"content-type":"application/json"},
      body: JSON.stringify({model:"Qwen/Qwen3.8-27B-FP8", stream:true, max_tokens:512,
                            messages:[{role:"user", content:text}]})});
    if (!res.ok){ say("err", "\n[HTTP "+res.status+"] "+(await res.text()).slice(0,400)); return; }
    const rd = res.body.getReader(), dec = new TextDecoder(); let buf = "";
    for(;;){
      const {done, value} = await rd.read(); if (done) break;
      buf += dec.decode(value, {stream:true});
      const parts = buf.split("\n\n"); buf = parts.pop();
      for (const part of parts){
        for (const line of part.split("\n")){
          if (!line.startsWith("data:")) continue;
          const payload = line.slice(5).trim(); if (payload === "[DONE]") continue;
          try{ const j = JSON.parse(payload); const dl = j.choices?.[0]?.delta || {};
               if (dl.reasoning) say(null, dl.reasoning); if (dl.content) say(null, dl.content); }catch(_){}
        }
      }
    }
  }catch(err){ say("err", "\n["+err+"]"); }
  finally{ $("#send").disabled = false; box.focus(); }
}
$("#send").onclick = send;
$("#msg").addEventListener("keydown", ev => { if (ev.key === "Enter") send(); });

tick();
setInterval(() => { if (!document.hidden) tick(); }, 1000);   // a hidden tab costs the engine nothing
document.addEventListener("visibilitychange", () => { if (!document.hidden) tick(); });
</script></body></html>
"""
