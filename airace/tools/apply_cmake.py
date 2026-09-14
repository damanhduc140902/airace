#!/usr/bin/env python3
"""CMake edits: build vllm-flash-attn from the vendored fork and give FA3 the AI Race build flags."""
import os
import sys

ROOT = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else ".")
MARK = "[airace]"


def edit(path, pairs):
    p = os.path.join(ROOT, path)
    s = open(p, encoding="utf-8").read()
    if MARK in s:
        print("skip (already applied):", path)
        return
    for old, new, what in pairs:
        if s.count(old) != 1:
            raise SystemExit("ANCHOR FAIL %s [%s]: found %d" % (path, what, s.count(old)))
        s = s.replace(old, new)
    open(p, "w", encoding="utf-8").write(s)
    print("edited:", path)


edit("cmake/external_projects/vllm_flash_attn.cmake", [(
    """if (DEFINED ENV{VLLM_FLASH_ATTN_SRC_DIR})
  set(VLLM_FLASH_ATTN_SRC_DIR $ENV{VLLM_FLASH_ATTN_SRC_DIR})
endif()
""",
    """if (DEFINED ENV{VLLM_FLASH_ATTN_SRC_DIR})
  set(VLLM_FLASH_ATTN_SRC_DIR $ENV{VLLM_FLASH_ATTN_SRC_DIR})
endif()

# [airace] Default to the vendored fork: the FA3 fp8 head_dim-256 kernel with the D9 column-major V
# path and the repaired V_colmajor dispatch (third_party/vllm-flash-attn, see AIRACE_d9.diff).
# Set VLLM_FLASH_ATTN_SRC_DIR or delete the directory to build upstream flash-attention instead.
if(NOT VLLM_FLASH_ATTN_SRC_DIR AND EXISTS "${CMAKE_SOURCE_DIR}/third_party/vllm-flash-attn/CMakeLists.txt")
  set(VLLM_FLASH_ATTN_SRC_DIR "${CMAKE_SOURCE_DIR}/third_party/vllm-flash-attn")
  message(STATUS "[airace] vllm-flash-attn from the vendored source ${VLLM_FLASH_ATTN_SRC_DIR}")
endif()
""", "vendored src")])

edit("third_party/vllm-flash-attn/CMakeLists.txt", [
    ("set(FA3_ENABLED ON)\n",
     """set(FA3_ENABLED ON)

# [airace] Build for Qwen3.8-27B-FP8 on H200: head_dim 256 only, and FP8 two-level accumulation OFF
# (2.0-2.5x faster fp8 attention at hd256 - see airace/docs/KERNELS.md for the accuracy trade-off).
# Turn this OFF to get a stock vllm-flash-attention build from the same source tree.
option(FA3_AIRACE_QWEN38_ONLY "FA3: head_dim 256 only, fp8 two-level accumulation off, fp16 off" ON)
""", "option"),
    ("""        TORCH_TARGET_VERSION=0x020A000000000000ULL
        USE_CUDA
    )
""",
     """        TORCH_TARGET_VERSION=0x020A000000000000ULL
        USE_CUDA
    )

    if(FA3_AIRACE_QWEN38_ONLY)
        target_compile_definitions(_vllm_fa3_C PRIVATE
            FLASHATTENTION_DISABLE_HDIM64
            FLASHATTENTION_DISABLE_HDIM96
            FLASHATTENTION_DISABLE_HDIM128
            FLASHATTENTION_DISABLE_HDIM192
            FLASHATTENTION_DISABLE_FP8_TWO_LEVEL_ACCUMULATION
            FLASHATTENTION_DISABLE_FP16)
        message(STATUS "[airace] FA3: head_dim 256 only, fp8 two-level accumulation OFF, fp16 OFF")
    endif()
""", "fa3 defs"),
])

print("CMAKE EDITS APPLIED")
