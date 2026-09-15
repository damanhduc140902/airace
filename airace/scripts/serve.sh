#!/usr/bin/env bash
# Serve Qwen3.8-27B-FP8 the way it is benchmarked: vLLM engine on :8001 behind the speculative-prefill
# proxy on :8000. The client (aiperf, lm_eval, curl) always talks to :8000.
#
#   bash airace/scripts/serve.sh                 # the submitted configuration
#   PROXY=0 bash airace/scripts/serve.sh         # engine only, served directly on :8000
#   KEEP=1 bash airace/scripts/serve.sh          # proxy in pass-through mode (no pruning)
#   VLLM_ASD_B=0 bash airace/scripts/serve.sh    # exact rejection sampling (ablation)
#   DEC=0 bash airace/scripts/serve.sh           # no decode quantization (Humming/W4/int8 off)
#
# Stop:  bash airace/scripts/stop.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/airace/scripts/config.sh"

die() { echo "ERROR: $*" >&2; exit 1; }

[ -f "$MODEL/config.json" ]  || die "target checkpoint not found: $MODEL (set MODEL=...)"
[ -f "$DRAFT/config.json" ]  || die "DFlash2 drafter not found: $DRAFT (set DRAFT=...; hf download z-lab/Qwen3.8-27B-DFlash2)"
docker info >/dev/null 2>&1 || die "cannot reach the Docker daemon. If that is a permission error, put yourself in the docker group (sudo usermod -aG docker \$USER) and log in again. Do not use sudo for these scripts: it moves MODEL, DRAFT and HFC to root's home and the weights you downloaded will not be found."
docker image inspect "$IMG" >/dev/null 2>&1 || die "image $IMG not found (build it: bash airace/scripts/build_image.sh)"

echo "== airace serve: image=$IMG  proxy=$PROXY keep=$KEEP  asd_b=${VLLM_ASD_B:-16} ngram=${VLLM_NGRAM_N:-6} dec=$DEC  ($(date -u +%H:%M:%S) UTC)"
docker rm -f "$NAME" "$PNAME" >/dev/null 2>&1
sleep 2
USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
[ "${USED:-0}" -gt 2000 ] && die "another process is holding ${USED} MiB on the GPU"

# CPU KV offload: leave 45 GiB of host RAM for the rest of the system.
AVAIL_MB=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
MAX_GB=$(( (AVAIL_MB / 1024 - 45) * 100 / 103 ))
[ "$OFFLOAD_GB" -gt "$MAX_GB" ] && { echo "-- host RAM ${AVAIL_MB} MiB -> kv-offloading-size $OFFLOAD_GB -> $MAX_GB GiB"; OFFLOAD_GB=$MAX_GB; }
SHM_GB=$(( OFFLOAD_GB * 103 / 100 + 6 ))

# The Humming and Triton caches hold kernels compiled from source baked into the image: the patched
# humming-kernels headers, and our Triton kernels. A single shared directory lets one image reuse
# kernels another image compiled, which silently hides a change to either - so key them by image id.
IMG_ID="$(docker image inspect -f '{{.Id}}' "$IMG" 2>/dev/null | cut -d: -f2 | cut -c1-12)"
KCACHE="$HOME/cache/img-${IMG_ID:-unknown}"
# The engine runs as root in the container and leaves root-owned files in $CACHE, which a plain rm
# cannot remove: it would print permission errors and then serve on a cache another image compiled.
# Delete it the way it was created, from inside a container, and only then rebuild the directories.
if [ -d "$CACHE" ]; then
  docker run --rm -v "$(dirname "$CACHE")":/parent --entrypoint sh "$IMG" \
    -c "rm -rf '/parent/$(basename "$CACHE")'" >/dev/null 2>&1 || true
fi
rm -rf "$CACHE" 2>/dev/null || true
[ -e "$CACHE" ] && die "could not clear $CACHE; remove it by hand (sudo rm -rf '$CACHE') and retry"
mkdir -p "$CACHE" "$KCACHE/triton" "$KCACHE/humming-jit"

VPORT="$FRONT"; [ "$PROXY" = 1 ] && VPORT="$BACKEND_PORT"

ARGS=(--host 0.0.0.0 --port "$VPORT"
      --served-model-name Qwen/Qwen3.8-27B-FP8 Qwen3.8-27B-FP8   # the organiser sends the long name
      --language-model-only --reasoning-parser qwen3
      --enable-prefix-caching --kv-cache-dtype fp8
      --max-model-len "$MML"                                     # 500000: the trace pool is filtered by peak context
      --gpu-memory-utilization "$GPU_UTIL"
      --block-size 128                                           # attention block 1664 = 13 x 128, required by the D9 kernel
      --long-prefill-token-threshold 16384
      --max-num-batched-tokens 16384
      --performance-mode interactivity
      --mamba-cache-mode all
      --kv-offloading-size "$OFFLOAD_GB"
      --speculative-config "{\"method\":\"dflash\",\"model\":\"/models/Qwen3.8-27B-DFlash2\",\"num_speculative_tokens\":${NUM_SPEC}}"
      --compilation-config "$(cat "$ROOT/airace/configs/cudagraph_sizes.json")")
[ -n "${XARGS:-}" ] && ARGS+=($XARGS)

ENVS=(-e VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 -e VLLM_USE_RUST_FRONTEND=1 -e VLLM_RUST_FRONTEND_PATH=auto
      -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1)
# decode quantization (DEC=0 turns the whole "decode diet" off)
if [ "$DEC" = 1 ]; then
  ENVS+=(-e VLLM_HUMMING_SHAPES=34816x5120,5120x17408,16384x5120,5120x6144,14336x5120)
else
  ENVS+=(-e VLLM_FP8_TO_HUMMING=0 -e VLLM_FIX_DRAFT_W4=0 -e VLLM_FIX_LMH_TARGET=0 -e VLLM_FIX_LMHEAD_W4=0)
fi
# pass through every VLLM_* / airace switch set in the environment (ablations)
for v in $(compgen -e | grep -E '^(VLLM_|DG_X_)' || true); do ENVS+=(-e "$v=${!v}"); done

MOUNTS=(-v "$MODEL":/models/Qwen3.8-27B-FP8:ro
        -v "$DRAFT":/models/Qwen3.8-27B-DFlash2:ro
        -v "$CACHE":/root/.cache/vllm
        -v "$KCACHE/triton":/root/.triton
        -v "$KCACHE/humming-jit":/root/.humming
        )
# The FA3 kernel: mounted when a build of it is on disk (the overlay image ships the stock one), and
# simply left alone for a FULL=1 source build, where the image already contains ours.
if [ -n "${FA_SO:-}" ] && [ -f "$FA_SO" ]; then
  MOUNTS+=(-v "$FA_SO":/usr/local/lib/python3.12/dist-packages/vllm/vllm_flash_attn/_vllm_fa3_C.abi3.so:ro)
  FA_DESC="$(basename "$FA_SO")"
else
  # Whatever is in the image is what we serve. A FULL=1 build has ours; the overlay image has the
  # stock kernel, which cannot read the D9 column-major V cache - with VLLM_FA_D9 left at its default
  # of 1 the engine aborts rather than merely running slower. So probe the image and turn D9 off.
  # The marker is the D9 runtime guard's text; upstream FA3 exports the Vcolmajor symbols too, so a
  # symbol check would call a stock kernel ours (see airace/scripts/build_image.sh).
  if docker run --rm --entrypoint bash "$IMG" -c 'so=$(ls /usr/local/lib/python3.12/dist-packages/vllm/vllm_flash_attn/_vllm_fa3_C*.so 2>/dev/null | head -1); [ -n "$so" ] && strings -a "$so" | grep -qF "page_size % kBlockN == 0"' 2>/dev/null; then
    FA_DESC="D9, compiled into $IMG"
  else
    FA_DESC="stock kernel in $IMG, D9 off"
    ENVS+=(-e VLLM_FA_D9=0)
    echo "-- no kernel file at ${FA_SO:-<unset>}, and $IMG carries the STOCK FA3 kernel."
    echo "   Starting with VLLM_FA_D9=0. The stock kernel cannot read our column-major V cache, so"
    echo "   leaving D9 on would kill the engine, not just slow it down. Attention is 2-3x slower"
    echo "   and the score will be well below the one in the README."
    echo "   For the real kernel: bash airace/scripts/build_kernel.sh   (or FULL=1 build_image.sh)"
  fi
fi
if [ "${VLLM_FIX_K2:-0}" = 1 ]; then
  [ -f "$DGX_SO" ] || die "VLLM_FIX_K2=1 needs the patched DeepGEMM build at $DGX_SO (see third_party/deepgemm-k2/README.md)"
  MOUNTS+=(-v "$DGX_SO":/usr/local/lib/python3.12/dist-packages/vllm/third_party/deep_gemm/_C.cpython-312-x86_64-linux-gnu.so:ro
           -v "$ROOT/third_party/deepgemm-k2/sm90_fp8_gemm_1d2d.cuh":/usr/local/lib/python3.12/dist-packages/vllm/third_party/deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh:ro)
  ENVS+=(-e DG_X_K2=1 -e DG_X_K2_MAX_K="${K2_MAX_K:-8192}")
fi

echo "-- engine: name=$NAME port=$VPORT gpu_util=$GPU_UTIL kv_offload=${OFFLOAD_GB}GiB shm=${SHM_GB}g fa=$FA_DESC"
docker run -d --name "$NAME" --gpus all --network host --shm-size="${SHM_GB}g" --ulimit memlock=-1 \
  "${MOUNTS[@]}" "${ENVS[@]}" "$IMG" /models/Qwen3.8-27B-FP8 "${ARGS[@]}" >/dev/null \
  || die "docker run failed"

echo "-- waiting for the engine (up to 20 minutes: weight load, torch.compile, CUDA-graph capture, warm-up)"
for _ in $(seq 1 240); do
  [ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 5 "http://127.0.0.1:$VPORT/health")" = 200 ] && break
  docker ps --format '{{.Names}}' | grep -qx "$NAME" || { docker logs --tail 80 "$NAME"; die "the engine container died"; }
  sleep 5
done
[ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 5 "http://127.0.0.1:$VPORT/health")" = 200 ] || die "the engine did not come up within 20 minutes"

echo
echo "===== airace switches confirmed in the engine log ====="
docker logs "$NAME" 2>&1 | grep -aE "\[airace\]|\[ptail\]|\[gdnmemo2\]|GPU KV cache size|Maximum concurrency|speculative_config=Spec" \
  | sed 's/\x1b\[[0-9;]*m//g' | cut -c1-170 | sort -u | head -30

if [ "$PROXY" != 1 ]; then
  echo "server READY on port $FRONT (engine only, no proxy) ($(date -u +%H:%M:%S) UTC)"
  exit 0
fi
bash "$ROOT/airace/scripts/serve_proxy.sh" || die "the proxy did not come up"
echo "gpu       : used $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) MiB, free $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) MiB"
echo "server READY on port $FRONT (engine $NAME:$BACKEND_PORT + proxy $PNAME:$FRONT) ($(date -u +%H:%M:%S) UTC)"
