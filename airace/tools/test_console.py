"""Smoke test for the serving console (airace/proxy/dashboard.py).

Registers the console on a bare aiohttp app and fetches both of its routes. No GPU, no engine and no
model weights, so it runs anywhere in about a second:

    python3 airace/tools/test_console.py

It checks what a reviewer would check by hand: the routes exist, the page renders, it carries the pieces
that make it live rather than static, and the stats endpoint returns parseable JSON with the proxy
counters in it.
"""
import asyncio
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "proxy"))
try:
    from aiohttp import web       # noqa: E402
except ImportError:               # the only dependency, and it is already in the serving image
    sys.exit("this test needs aiohttp: pip install aiohttp  "
             "(or run it inside the image: docker run --rm -v \"$PWD\":/w:ro -w /w "
             "--entrypoint python3 airace:0.28.0 airace/tools/test_console.py)")
import dashboard                  # noqa: E402

cfg = {"keep": 0.2, "scorer": "attn", "backend": "http://127.0.0.1:8001",
       "model": "Qwen/Qwen3.8-27B-FP8", "prune_min_tokens": 4096}
stats = {"tokens_in": 4204262, "tokens_kept": 842828, "scorer_fallback": 0, "p_n": 181}

app = web.Application()
dashboard.register(app, cfg, stats, {}, {}, "http://127.0.0.1:8001")
routes = sorted({r.resource.canonical for r in app.router.routes() if r.resource})
print("  routes:", routes)
assert "/" in routes and "/airace/stats" in routes, routes

failures = []


async def main():
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 8099).start()
    import aiohttp
    async with aiohttp.ClientSession() as s:
        async with s.get("http://127.0.0.1:8099/") as r:
            body = await r.text()
            print("  GET /             -> %s, %d bytes" % (r.status, len(body)))
            if r.status != 200:
                failures.append("index status %s" % r.status)
            for must in ("airace", "<canvas", "keep", "fetch(", "/airace/stats"):
                ok = must in body
                print("     contains %-9s %s" % (must, ok))
                if not ok:
                    failures.append("index missing %r" % must)
        async with s.get("http://127.0.0.1:8099/airace/stats") as r:
            txt = await r.text()
            print("  GET /airace/stats -> %s" % r.status)
            if r.status != 200:
                failures.append("stats status %s" % r.status)
            try:
                got = json.loads(txt)
            except ValueError as e:
                failures.append("stats is not JSON: %s" % e)
            else:
                for key in ("uptime_s", "config", "proxy"):
                    ok = key in got
                    print("     has %-9s %s" % (key, ok))
                    if not ok:
                        failures.append("stats missing %r" % key)
                if got.get("proxy", {}).get("tokens_in") != stats["tokens_in"]:
                    failures.append("stats did not pass the proxy counters through")
    await runner.cleanup()


asyncio.run(main())
print("  CONSOLE OK" if not failures else "  FAILURES: %s" % failures)
sys.exit(1 if failures else 0)
