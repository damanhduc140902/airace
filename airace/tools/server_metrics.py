#!/usr/bin/env python3
"""Summarize the vLLM Prometheus metrics of a finished run (prefix-cache hit, prefill, queue, acceptance).

    curl -s http://127.0.0.1:8001/metrics > m.txt && python3 airace/tools/server_metrics.py m.txt

These are the low-noise indicators: ERS moves by +/-0.003 between identical runs, while the prefix-cache
hit rate, the recomputed-KV count and the tokens-per-step do not.
"""
import re
import sys


def parse(path):
    out = {}
    for line in open(path, encoding="utf-8", errors="replace"):
        if line.startswith("#") or not line.strip():
            continue
        m = re.match(r"([a-zA-Z_:][\w:]*)(\{[^}]*\})?\s+([-\d.eE+naN]+)$", line.strip())
        if not m:
            continue
        try:
            out.setdefault(m.group(1), []).append(float(m.group(3)))
        except ValueError:
            pass
    return out


def main():
    m = parse(sys.argv[1] if len(sys.argv) > 1 else "/dev/stdin")

    def total(name):
        return sum(m.get(name + "_total", m.get(name, [0])))

    def avg(name):
        s, c = total(name + "_sum"), total(name + "_count")
        return s / c if c else 0.0

    hits, queries = total("vllm:prefix_cache_hits"), total("vllm:prefix_cache_queries")
    ext_h, ext_q = total("vllm:external_prefix_cache_hits"), total("vllm:external_prefix_cache_queries")
    prompt = avg("vllm:request_prompt_tokens")
    kv = avg("vllm:request_prefill_kv_computed_tokens")
    drafts, dtoks = total("vllm:spec_decode_num_drafts"), total("vllm:spec_decode_num_draft_tokens")
    acc, gen = total("vllm:spec_decode_num_accepted_tokens"), total("vllm:generation_tokens")

    print("  prefix cache hit (GPU)  : %.2f%%  (%.0f / %.0f tokens)" % (100 * hits / queries if queries else 0, hits, queries))
    if ext_q:
        print("  prefix cache hit (CPU)  : %.2f%%  (%.0f / %.0f tokens)" % (100 * ext_h / ext_q, ext_h, ext_q))
    print("  prompt tokens / request : %.0f" % prompt)
    print("  KV recomputed / request : %.0f  (%.1f%% of the prompt)" % (kv, 100 * kv / prompt if prompt else 0))
    print("  queue time / request    : %.1f ms" % (avg("vllm:request_queue_time_seconds") * 1000))
    print("  prefill time / request  : %.0f ms" % (avg("vllm:request_prefill_time_seconds") * 1000))
    print("  preemptions             : %.0f" % total("vllm:num_preemptions"))
    if drafts:
        print("  speculative decoding    : %.0f drafts, acceptance %.1f%%, %.2f tokens/step"
              % (drafts, 100 * acc / dtoks if dtoks else 0, gen / drafts if drafts else 0))
    else:
        print("  speculative decoding    : off")


if __name__ == "__main__":
    main()
