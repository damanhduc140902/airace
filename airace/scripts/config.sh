#!/usr/bin/env bash
# Shared configuration of the serve / bench / verify scripts. Every value can be overridden from the
# environment, e.g.  MODEL=/data/Qwen3.8-27B-FP8 bash airace/scripts/serve.sh
# shellcheck disable=SC2034

IMG="${IMG:-airace:0.28.0}"                       # built by airace/scripts/build_image.sh
MODEL="${MODEL:-$HOME/models/Qwen3.8-27B-FP8}"    # target checkpoint (read-only, unmodified)
DRAFT="${DRAFT:-$HOME/models/Qwen3.8-27B-DFlash2}"  # DFlash2 drafter (hf download z-lab/Qwen3.8-27B-DFlash2)
FA_SO="${FA_SO:-$ROOT/third_party/prebuilt/_vllm_fa3_C.d9.so}"   # FA3 kernel built from third_party/vllm-flash-attn
DGX_SO="${DGX_SO:-$ROOT/third_party/prebuilt/deepgemm_k2_C.so}"  # optional: patched DeepGEMM (VLLM_FIX_K2=1)

NAME="${NAME:-airace-vllm}"                       # engine container
PNAME="${PNAME:-airace-proxy}"                    # proxy container
FRONT="${PORT:-8000}"                             # what the client talks to
BACKEND_PORT="${BACKEND_PORT:-8001}"              # engine port when the proxy is in front
CACHE="${CACHE:-$HOME/cache-airace}"              # torch.compile / CUDA-graph cache (wiped on every serve)

MML="${MML:-500000}"                              # --max-model-len; see airace/docs/BENCHMARK.md
GPU_UTIL="${GPU_UTIL:-0.87}"                      # 0.90 leaves no room for the proxy scorer -> CUDA OOM
OFFLOAD_GB="${OFFLOAD_GB:-150}"                   # CPU KV offload, auto-reduced to the free host RAM
NUM_SPEC="${NUM_SPEC:-7}"                         # DFlash2 block size is 8; K > 7 needs a second drafter pass
PROXY="${PROXY:-1}"                               # 1 = speculative-prefill proxy in front of the engine
DEC="${DEC:-1}"                                   # 1 = decode quantization (Humming W4A16 / int8 head / W4 drafter)

# ---- speculative-prefill proxy (airace/proxy/spec_prefill_proxy.py) -------------------------------
KEEP="${KEEP:-0.2}"                               # fraction of a long message that survives pruning (1 = off)
SCORER="${SCORER:-attn}"                          # attn = Qwen2.5-0.5B attention scorer; lm / zlib for ablations
SCORER_MODEL="${SCORER_MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"
PRUNE_MIN_TOKENS="${PRUNE_MIN_TOKENS:-4096}"      # messages shorter than this are never touched
HEAD_TOKENS="${HEAD_TOKENS:-256}"
TAIL_TOKENS="${TAIL_TOKENS:-512}"
HFC="${HFC:-$HOME/.cache/huggingface}"            # where the scorer weights live
