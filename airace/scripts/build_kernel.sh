#!/usr/bin/env bash
# Build the FA3 attention kernel from third_party/vllm-flash-attn (~40 minutes on 16 cores).
#
#   bash airace/scripts/build_kernel.sh            # the kernel we serve (hd256 only, two-level accum off)
#   FLUSH=16 bash airace/scripts/build_kernel.sh   # the periodic-flush variant (see airace/docs/KERNELS.md)
#   STOCK=1  bash airace/scripts/build_kernel.sh   # the same source with the stock flags, for a control
#
# The result lands in third_party/prebuilt/_vllm_fa3_C.<variant>.so and is mounted by serve.sh
# (FA_SO=...). A full `FULL=1 build_image.sh` does this as part of the image build instead.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
SRC="$ROOT/third_party/vllm-flash-attn"
JOBS="${JOBS:-$(nproc)}"
IMG="${BUILDER_IMG:-airace-fa-builder:0.28.0}"
VARIANT="${VARIANT:-d9}"

[ -f "$SRC/CMakeLists.txt" ] || { echo "ERROR: $SRC is missing. It is vendored in this repo, so a partial checkout is the usual cause."; exit 1; }
[ -d "$SRC/csrc/cutlass/include" ] || { echo "ERROR: CUTLASS submodule missing (git submodule update --init --recursive)"; exit 1; }

FLAGS="-DFLASHATTENTION_DISABLE_HDIM64 -DFLASHATTENTION_DISABLE_HDIM96 -DFLASHATTENTION_DISABLE_HDIM128 -DFLASHATTENTION_DISABLE_HDIM192 -DFLASHATTENTION_DISABLE_FP16"
if [ "${STOCK:-0}" = 1 ]; then
  VARIANT="stock"; echo "== stock flags: FP8 two-level accumulation stays ON (the correct, slow kernel)"
else
  FLAGS="$FLAGS -DFLASHATTENTION_DISABLE_FP8_TWO_LEVEL_ACCUMULATION"
fi
[ -n "${FLUSH:-}" ] && { FLAGS="$FLAGS -DFA3_TL_FLUSH=$FLUSH"; VARIANT="d9g_flush$FLUSH"; }

# A builder image is needed only because the runtime image has no cmake.
docker image inspect "$IMG" >/dev/null 2>&1 || docker build -t "$IMG" - <<EOF
FROM vllm/vllm-openai:v0.28.0
USER root
RUN pip install --no-cache-dir cmake==3.31.6 ninja
ENTRYPOINT ["/bin/bash"]
EOF

mkdir -p third_party/prebuilt third_party/build
echo "== building _vllm_fa3_C.$VARIANT.so  (jobs=$JOBS)"
echo "   flags: $FLAGS"
docker run --rm -v "$ROOT":/w "$IMG" -c "
set -e
cd /w
TORCH_CUDA_ARCH_LIST=9.0a cmake -S third_party/vllm-flash-attn -B third_party/build/$VARIANT -G Ninja \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCUDA_ARCHS=9.0 \
  -DCMAKE_CUDA_FLAGS='$FLAGS' -DCMAKE_CXX_FLAGS='$FLAGS' > third_party/build/cfg-$VARIANT.log 2>&1
nice -n 10 cmake --build third_party/build/$VARIANT --target _vllm_fa3_C -j $JOBS 2>&1 | grep -vE '^\[[0-9]+/[0-9]+\] Building'
SO=\$(find third_party/build/$VARIANT -name '_vllm_fa3_C*.so' | head -1)
# --remove-destination: the destination may be a symlink to a kernel kept elsewhere, and a plain cp
# would follow it and overwrite that file instead of replacing the link.
cp --remove-destination \"\$SO\" third_party/prebuilt/_vllm_fa3_C.$VARIANT.so
ls -la third_party/prebuilt/_vllm_fa3_C.$VARIANT.so
md5sum third_party/prebuilt/_vllm_fa3_C.$VARIANT.so
" || { echo "ERROR: build failed, see third_party/build/cfg-$VARIANT.log"; exit 1; }

echo "== done. Serve it with:  FA_SO=$ROOT/third_party/prebuilt/_vllm_fa3_C.$VARIANT.so bash airace/scripts/serve.sh"
