#!/usr/bin/env bash
# Run the organiser's benchmark against the server on :8000 and score it.
#
#   bash airace/scripts/bench.sh <TAG>
#
# The command below is the organiser's, unchanged. Changing any of these parameters makes the number
# incomparable: scenario, dataset, --max-context-length 500000, --concurrency 20,
# --benchmark-duration 900, --random-seed 20260707, --workers-max 4.
# Results land in airace/results/<TAG>/: ers.json, profile_export.jsonl, server_metrics_export.json.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/airace/scripts/config.sh"
TAG="${1:?usage: bench.sh <TAG>}"
OUT="$ROOT/airace/results/$TAG"
CONCURRENCY="${CONCURRENCY:-20}"; MAX_CONTEXT_LENGTH="${MAX_CONTEXT_LENGTH:-500000}"; SEED="${SEED:-20260707}"
DURATION="${DURATION:-900}"; AIPERF="${AIPERF:-/mnt/myvolumea/bench/venv/bin/aiperf}"

die() { echo "ERROR: $*" >&2; exit 1; }
[ "$(curl -s -o /dev/null -w "%{http_code}" --max-time 5 "http://127.0.0.1:$FRONT/health")" = 200 ] \
  || die "no server on port $FRONT (start it: bash airace/scripts/serve.sh)"

SRVLEN=$(curl -s --max-time 5 "http://127.0.0.1:$FRONT/v1/models" | python3 -c "
import json,sys
try: print(json.load(sys.stdin)['data'][0].get('max_model_len', 0))
except Exception: print(0)" 2>/dev/null)
echo "== server max_model_len=$SRVLEN | benchmark --max-context-length=$MAX_CONTEXT_LENGTH"
if [ "${SRVLEN:-0}" -lt "$MAX_CONTEXT_LENGTH" ] 2>/dev/null; then
  echo "!! WARNING: the server only accepts $SRVLEN tokens. Traces whose peak context exceeds that will"
  echo "!! fail mid-conversation and score zero (about 30 % of the pool). Serve with MML=500000."
fi

mkdir -p "$OUT" "$ROOT/airace/logs"
curl -s --max-time 5 "http://127.0.0.1:$FRONT/prune_stats" > "$OUT/prune_stats_before.json" 2>/dev/null

echo "== aiperf profile (concurrency $CONCURRENCY, ${DURATION}s, seed $SEED) -> $OUT"
"$AIPERF" profile \
  --scenario inferencex-agentx-mvp \
  --public-dataset semianalysis_cc_traces_weka_062126 \
  --max-context-length "$MAX_CONTEXT_LENGTH" \
  --url "http://127.0.0.1:$FRONT" \
  --model Qwen/Qwen3.8-27B-FP8 \
  --tokenizer "$MODEL" \
  --tokenizer-trust-remote-code \
  --endpoint-type chat \
  --concurrency "$CONCURRENCY" \
  --benchmark-duration "$DURATION" \
  --random-seed "$SEED" \
  --workers-max 4 \
  --artifact-dir "$OUT" 2>&1 | tee "$ROOT/airace/logs/bench_$TAG.log"

JSONL=$(find "$OUT" -name profile_export.jsonl -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2)
[ -n "$JSONL" ] || die "aiperf produced no profile_export.jsonl (see airace/logs/bench_$TAG.log)"

curl -s --max-time 5 "http://127.0.0.1:$FRONT/prune_stats" > "$OUT/prune_stats.json" 2>/dev/null
curl -s --max-time 10 "http://127.0.0.1:$BACKEND_PORT/metrics" > "$OUT/metrics_after_bench.txt" 2>/dev/null
docker logs "$NAME" 2>&1 | grep -aE "\[asd\]|\[ngram\]|\[gdncg\]|\[ptail\]|\[humming\]" | tail -40 > "$OUT/engine_log_tail.txt" 2>/dev/null

echo
python3 "$ROOT/airace/tools/ers.py" "$JSONL" --json "$OUT/ers.json"
echo
echo "== server-side metrics =="
python3 "$ROOT/airace/tools/server_metrics.py" "$OUT/metrics_after_bench.txt" 2>/dev/null
echo
echo "results: $OUT"
