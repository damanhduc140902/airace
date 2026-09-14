#!/usr/bin/env bash
# Build the serving image.
#
#   bash airace/scripts/build_image.sh            # overlay (2 minutes): official vLLM v0.28.0 image
#                                                 # + our Python tree + the patched Humming headers
#   FULL=1 bash airace/scripts/build_image.sh      # from source (1-2 hours): also builds every CUDA
#                                                 # extension, including the FA3 kernel of third_party/
#
# The overlay is what we benchmark: the C++/CUDA extensions of the official image are untouched, so the
# only compiled artefact we supply is the FA3 kernel (mounted by serve.sh, built by build_kernel.sh).
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
IMG="${IMG:-airace:0.28.0}"
BASE="${BASE:-vllm/vllm-openai:v0.28.0}"

if [ "${FULL:-0}" = 1 ]; then
  echo "== full source build -> $IMG (this takes 1-2 hours)"
  exec docker build -f docker/Dockerfile --target vllm-openai \
    --build-arg max_jobs="${MAX_JOBS:-12}" --build-arg nvcc_threads="${NVCC_THREADS:-4}" \
    --build-arg torch_cuda_arch_list="9.0a" -t "$IMG" .
fi

docker image inspect "$BASE" >/dev/null 2>&1 || docker pull "$BASE"
echo "== overlay build $BASE -> $IMG"
docker build -f docker/Dockerfile.airace --build-arg BASE="$BASE" -t "$IMG" .
echo "== done: $IMG"
docker run --rm --entrypoint python3 "$IMG" -c "
import vllm, vllm.airace as A
print('vllm', vllm.__version__, '| airace switches: fastquant', A.FASTQUANT, 'humming', A.HUMMING,
      'gdncg', A.GDNCG, 'ptail', A.PTAIL, 'd9', A.FA_D9, 'k2', A.K2)
" 2>&1 | tail -2
