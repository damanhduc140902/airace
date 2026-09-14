#!/usr/bin/env bash
# Speculative-prefill proxy: OpenAI-compatible front end on :8000 that prunes long user/tool messages
# with a 0.5B attention scorer and forwards to the vLLM engine on :8001.
# Started by serve.sh; can be restarted on its own (the engine keeps running):
#   bash airace/scripts/serve_proxy.sh
#   KEEP=1 bash airace/scripts/serve_proxy.sh          # pass-through (no pruning)
set -uo pipefail
ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
source "$ROOT/airace/scripts/config.sh"

[ -f "$MODEL/config.json" ] || { echo "ERROR: target tokenizer not found: $MODEL"; exit 1; }
if [ "$SCORER" = attn ] || [ "$SCORER" = lm ]; then
  [ -d "$HFC/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots" ] \
    || { echo "ERROR: scorer weights missing in $HFC (hf download Qwen/Qwen2.5-0.5B-Instruct)"; exit 1; }
fi

docker rm -f "$PNAME" >/dev/null 2>&1
docker run -d --name "$PNAME" --gpus all --network host --ipc=host \
  -v "$ROOT/airace":/airace:ro -v "$MODEL":/models/Qwen3.8-27B-FP8:ro -v "$HFC":/root/.cache/huggingface \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e BACKEND="http://127.0.0.1:${BACKEND_PORT}" -e PORT="$FRONT" \
  -e KEEP_RATIO="$KEEP" -e PRUNE_MIN_TOKENS="$PRUNE_MIN_TOKENS" -e HEAD_TOKENS="$HEAD_TOKENS" -e TAIL_TOKENS="$TAIL_TOKENS" \
  -e SCORER="$SCORER" -e SCORER_MODEL="$SCORER_MODEL" -e PRUNE_WORKERS="${PRUNE_WORKERS:-4}" \
  -e ATTN_LAYERS="${ATTN_LAYERS:-6,9}" -e ATTN_QTOK="${ATTN_QTOK:-256}" -e ATTN_WINDOW="${ATTN_WINDOW:-8192}" \
  -e ATTN_BATCH="${ATTN_BATCH:-4}" -e ATTN_POOL="${ATTN_POOL:-0}" \
  -e UNIT="${UNIT:-auto}" -e LOG="${LOG:-1}" -e PRUNE_ROLES="${PRUNE_ROLES:-user,tool}" \
  -e QUERY_SELF_HEAD="${QUERY_SELF_HEAD:-500}" -e QUERY_SELF_TAIL="${QUERY_SELF_TAIL:-300}" \
  -e REFILL_TOKENS="${REFILL_TOKENS:-768}" -e REFILL_ROLES="${REFILL_ROLES:-user}" -e REFILL_CTX="${REFILL_CTX:-1}" \
  -e REFILL_QUERY_CHARS="${REFILL_QUERY_CHARS:-2000}" -e REFILL_MAX_QUERY_CHARS="${REFILL_MAX_QUERY_CHARS:-600}" \
  -e REFILL_MAX_LINES="${REFILL_MAX_LINES:-2}" -e REFILL_ALPHA_MIN="${REFILL_ALPHA_MIN:-0.6}" \
  -e REFILL_REQUIRE_QMARK="${REFILL_REQUIRE_QMARK:-0}" -e REFILL_MIN_SCORE="${REFILL_MIN_SCORE:-2.0}" \
  -e REFILL_KEPT_RATIO="${REFILL_KEPT_RATIO:-0.5}" -e REFILL_CODE_PUNCT_MAX="${REFILL_CODE_PUNCT_MAX:-0.03}" \
  -e REFILL_MIN_WORDS="${REFILL_MIN_WORDS:-3}" -e REFILL_BLOCK_MAX="${REFILL_BLOCK_MAX:-12}" -e REFILL_MAX_ANCHORS="${REFILL_MAX_ANCHORS:-8}" \
  -e SC_ASYNC="${SC_ASYNC:-1}" -e SC_SPEC="${SC_SPEC:-1.25}" -e SC_TRIM="${SC_TRIM:-1}" -e SC_LAZY_TERMS="${SC_LAZY_TERMS:-1}" \
  -e SC_NOPACK="${SC_NOPACK:-1}" -e SC_THREADS="${SC_THREADS:-1}" -e SC_SCALE_TOK="${SC_SCALE_TOK:-1}" \
  -e SC_TERMS_ON_DEMAND="${SC_TERMS_ON_DEMAND:-1}" -e SC_GC="${SC_GC:-1}" -e SC_GRAPH="${SC_GRAPH:-1}" \
  -e SC_GRAPH_TAIL="${SC_GRAPH_TAIL:-}" -e SC_GRAPH_HCHUNK="${SC_GRAPH_HCHUNK:-2}" -e SC_SDPA="${SC_SDPA:-}" \
  --entrypoint python3 "$IMG" /airace/proxy/spec_prefill_proxy.py >/dev/null || { echo "ERROR: docker run (proxy) failed"; exit 1; }

for _ in $(seq 1 90); do
  if [ "$(curl -s -o /dev/null -w %{http_code} --max-time 3 "http://127.0.0.1:$FRONT/prune_stats")" = 200 ]; then
    echo "proxy up ($PNAME :$FRONT, scorer=$SCORER keep=$KEEP refill=${REFILL_TOKENS:-768} layers=${ATTN_LAYERS:-6,9} cuda_graph=${SC_GRAPH:-1})"
    exit 0
  fi
  docker ps --format '{{.Names}}' | grep -qx "$PNAME" || { echo "ERROR: the proxy container died:"; docker logs --tail 30 "$PNAME" 2>&1; exit 1; }
  sleep 2
done
echo "ERROR: the proxy did not come up within 180 s"; docker logs "$PNAME" 2>&1 | tail -20; exit 1
