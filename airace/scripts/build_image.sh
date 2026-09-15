#!/usr/bin/env bash
# Build the serving image.
#
#   bash airace/scripts/build_image.sh            # overlay (2 minutes): official vLLM v0.28.0 image
#                                                 # + our Python tree + the patched Humming headers
#   FULL=1 bash airace/scripts/build_image.sh      # from source (43 min on 16 cores): also builds every CUDA
#                                                 # extension, including the FA3 kernel of third_party/
#
# The overlay is the fast path: the C++/CUDA extensions of the official image are untouched, so the only
# compiled artifact we supply is the FA3 kernel, which serve.sh mounts (build_kernel.sh builds it).
# The full build needs no mount - the kernel is compiled into the image.
#
# Either way the image is verified before this script returns: our Python package must import, and the
# FA3 extension must export the D9 column-major-V entry point. A build that produced a stock kernel is
# reported as such rather than silently serving 2.5x slower attention.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
IMG="${IMG:-airace:0.28.0}"
BASE="${BASE:-vllm/vllm-openai:v0.28.0}"

# Text of the D9 runtime guard in third_party/vllm-flash-attn/hopper/flash_api.cpp, which exists only in
# our fork. Do not use the Vcolmajor symbol names for this: upstream FA3 already carries those (it
# supports a column-major V for non-paged attention), so they match the stock kernel too. The parenthetical
# is stable across edits to the surrounding message, which the whole message is not.
D9_MARKER="page_size % kBlockN == 0"

if [ "${FULL:-0}" = 1 ]; then
  # vLLM's setup.py computes ninja's job count as MAX_JOBS // NVCC_THREADS, so raising nvcc_threads
  # *divides* the parallelism. nvcc --threads only splits work across CUDA architectures and we build
  # exactly one (9.0a), so anything above 1 buys nothing and costs a factor of itself: the old 12 over 4
  # gave ninja -j 3 and left 13 of 16 cores idle on the machine we tested this on.
  JOBS="${MAX_JOBS:-$(nproc)}"
  NVCC_T="${NVCC_THREADS:-1}"
  echo "== full source build -> $IMG"
  echo "   ninja -j $((JOBS / NVCC_T)) on $(nproc) cores. Lower MAX_JOBS if the machine runs out of RAM;"
  echo "   each concurrent nvcc wants a couple of GB."
  docker build -f docker/Dockerfile --target vllm-openai \
    --build-arg max_jobs="$JOBS" --build-arg nvcc_threads="$NVCC_T" \
    --build-arg torch_cuda_arch_list="9.0a" -t "$IMG" . || { echo "!! source build failed"; exit 1; }
else
  docker image inspect "$BASE" >/dev/null 2>&1 || docker pull "$BASE"
  echo "== overlay build $BASE -> $IMG"
  docker build -f docker/Dockerfile.airace --build-arg BASE="$BASE" -t "$IMG" . \
    || { echo "!! overlay build failed"; exit 1; }
fi

echo "== built: $IMG. verifying"
docker run --rm --entrypoint python3 "$IMG" -c "
import vllm, vllm.airace as A
print('   vllm', vllm.__version__, '| switches: fastquant', A.FASTQUANT, 'humming', A.HUMMING,
      'gdncg', A.GDNCG, 'ptail', A.PTAIL, 'd9', A.FA_D9, 'k2', A.K2)
" || { echo "!! the image does not import vllm.airace"; exit 1; }

# Is the attention kernel inside the image ours, or the stock one from the base image?
docker run --rm --entrypoint bash "$IMG" -c "
so=\$(ls /usr/local/lib/python3.12/dist-packages/vllm/vllm_flash_attn/_vllm_fa3_C*.so 2>/dev/null | head -1)
[ -n \"\$so\" ] || { echo '   no FA3 extension in the image'; exit 3; }
if strings -a \"\$so\" | grep -qF '$D9_MARKER'; then echo \"   FA3 kernel: D9 (ours), \$(basename \$so)\"; exit 0
else echo \"   FA3 kernel: stock upstream, \$(basename \$so)\"; exit 4; fi
"
case $? in
  0) echo "== done: $IMG is ready. serve it with  bash airace/scripts/serve.sh" ;;
  4) echo "== done: $IMG works, but its attention kernel is the stock one."
     echo "   Build ours with  bash airace/scripts/build_kernel.sh  (serve.sh then mounts it via FA_SO),"
     echo "   or rebuild with  FULL=1 bash airace/scripts/build_image.sh  to compile it in." ;;
  *) echo "!! could not inspect the FA3 extension in $IMG"; exit 1 ;;
esac
