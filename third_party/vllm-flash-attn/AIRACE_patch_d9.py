"""patch_d9.py [src=vllm-fa-evo8] [dst=vllm-fa-d9] - D9: V^T pre-transposed in gmem (colmajor) + PACKED consumer path.

Idea: abl_notrans (-20 %) showed that the producer's V transpose is the bottleneck. If gmem stores V^T[f(d)][g(n)] exactly the
way the producer's STSM lays it out in smem (f, g derived in tv_dump/tv_perm.py), then TMA loads straight into smem (no
transpose) and the consumer keeps the packed path as is (permute_Cregs = a free register swap, permute_output_fp8 + epilogue
permute unchanged). Expected result: speed = abl_notrans, numerics = packed.

Changes (only for V_colmajor && Is_FP8):
  mainloop: permute_Cregs_fp8 and permute_output_fp8 now apply to V_colmajor as well; drop permute_Aregs_fp8;
            RescaleOBeforeGemm same as packed (!Is_FP8).
  launch template: FP8_TransposeV (which also sets the epilogue's FP8PermuteCol) = Is_FP8 (colmajor included); V_colmajor only under TMA (!PagedKVNonTMA).
  flash_api: get_pagedkv_tma -> always TMA when V is colmajor; loosen STD_TORCH_CHECK(v.stride(-1) == 1) (2 places) -> allow token stride = 1;
             runtime guard: colmajor + paged KV must go through TMA.
  static_switch.h: the vLLM fork disables V_colmajor with a macro (#ifndef FLASHATTENTION_ENABLE_VCOLMAJOR -> constant false) -> turn it back on.
Outside the kernel: the Python wrapper's maybe_contiguous forces V contiguous when stride(-1) != 1 -> has to be replaced (microbench2.py, d9_kvcache.install()).
The packed layout (v.stride(-1) == 1) is UNCHANGED -> the .so still works with the old cache.
"""
import os, shutil, sys

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, sys.argv[1] if len(sys.argv) > 1 else "vllm-fa-evo8")
DST = os.path.join(ROOT, sys.argv[2] if len(sys.argv) > 2 else "vllm-fa-d9")
if os.path.exists(DST):
    shutil.rmtree(DST)
shutil.copytree(SRC, DST, symlinks=True)


def sub(path, pairs):
    p = os.path.join(DST, "hopper", path)
    s = open(p, encoding="utf-8").read()
    for old, new, cnt in pairs:
        assert s.count(old) == cnt, (path, old, s.count(old))
        s = s.replace(old, new)
    open(p, "w", encoding="utf-8").write(s)
    print("OK", path)


sub("mainloop_fwd_sm90_tma_gmma_ws.hpp", [
    ("if constexpr (Is_FP8 && !V_colmajor) { flash::permute_Cregs_fp8(tSrS); }",
     "if constexpr (Is_FP8) { flash::permute_Cregs_fp8(tSrS); }  // D9", 3),
    ("if constexpr (Is_FP8 && V_colmajor) { flash::permute_Aregs_fp8(tOrP); }",
     "if constexpr (false) { flash::permute_Aregs_fp8(tOrP); }  // D9: gmem is already permuted", 3),
    ("if constexpr (Is_FP8 && !V_colmajor) { flash::permute_output_fp8(tOrO); }",
     "if constexpr (Is_FP8) { flash::permute_output_fp8(tOrO); }  // D9", 3),
    ("static constexpr bool RescaleOBeforeGemm = kHeadDim > 128 && (!Is_FP8 || V_colmajor) && IntraWGOverlap;",
     "static constexpr bool RescaleOBeforeGemm = kHeadDim > 128 && !Is_FP8 && IntraWGOverlap;  // D9: same as the packed path", 1),
    # the fork's V_colmajor path had bit-rotted (never compiled): 3 type mismatches when StrideV = Stride<_1, i64, i64, i64>
    ("        StrideV const stride_V_new;\n",
     "        StrideQK const stride_V_new;  // D9: V_new is always row-major (AppendKV off); a colmajor StrideV would be a type mismatch\n", 2),
    ("        StrideV const stride_Qv;\n", "        StrideQK const stride_Qv;  // D9: Qv row-major, as in Arguments\n", 1),
    ("params.ptr_V, params.headdim_v, params.stride_V,\n",
     "params.ptr_V, params.headdim_v, cute::conditional_return<!V_colmajor>(params.stride_V, StrideQK{}),  // D9: PagedKVManager only uses stride_V on the non-TMA path\n", 2),
])
sub("flash_fwd_launch_template.h", [
    ("static constexpr bool FP8_TransposeV = Is_FP8 && !V_colmajor;",
     "static constexpr bool FP8_TransposeV = Is_FP8;  // D9: the epilogue un-permutes O's columns for colmajor too (gmem is already permuted)", 1),
    # with VCOLMAJOR enabled, the PagedKVNonTMA x V_colmajor combination trips a static_assert (mainloop:61) -> only allow colmajor via TMA
    ("            static constexpr bool V_colmajor = V_colmajor_ && sizeof(T) == 1;\n",
     "            static constexpr bool V_colmajor = V_colmajor_ && sizeof(T) == 1 && !PagedKVNonTMA;  // D9: colmajor only goes through TMA (mainloop static_assert)\n", 1),
])
sub("flash_api.cpp", [
    ("return params.page_size % kBlockN == 0 && params.seqlen_q * (params.h / params.h_k) > kBlockM;",
     "return params.page_size % kBlockN == 0 && (params.v_dim_stride != 1 || params.seqlen_q * (params.h / params.h_k) > kBlockM);  // D9: a colmajor V always takes the TMA path", 1),
    # the vLLM fork forces v.stride(-1) == 1 (2 places) -> the V_colmajor path was never usable; allow token stride = 1 like the original FA3
    ("STD_TORCH_CHECK(v.stride(-1) == 1, \"Input tensor must have contiguous last dimension\");",
     "STD_TORCH_CHECK(v.stride(-1) == 1 || v.stride(-3) == 1, \"Input tensor V must have contiguous last dimension or contiguous seqlen dimension\");  // D9: allow a colmajor V", 2),
])
# runtime guard: colmajor + paged KV without TMA (page_size % kBlockN != 0) -> error out instead of producing wrong results (V_colmajor gets forced to false)
_p = os.path.join(DST, "hopper", "flash_api.cpp")
_s = open(_p, encoding="utf-8").read()
_anchor = "    params.pagedkv_tma = get_pagedkv_tma(params);" + chr(10)
assert _s.count(_anchor) == 2, _s.count(_anchor)
_i = _s.rfind(_anchor) + len(_anchor)   # last occurrence = mha_fwd
_chk = "    STD_TORCH_CHECK(params.v_dim_stride == 1 || !params.page_table || params.pagedkv_tma, " + chr(34) + "D9: a colmajor V with a paged KV cache needs the TMA path (page_size % kBlockN == 0)" + chr(34) + ");" + chr(10)
open(_p, "w", encoding="utf-8").write(_s[:_i] + _chk + _s[_i:])
print("OK flash_api.cpp (runtime guard)")
sub("static_switch.h", [
    # the vLLM fork disables V_colmajor with a macro (#ifndef FLASHATTENTION_ENABLE_VCOLMAJOR -> VCOLMAJOR_SWITCH = constant false):
    # the kernel stays row-major while the host builds the TMA descriptor for a colmajor V on the row-major branch -> "Failed to initialize the TMA descriptor".
    ("  #define VCOLMAJOR_SWITCH BOOL_SWITCH\n#endif\n",
     "  #define VCOLMAJOR_SWITCH BOOL_SWITCH\n#endif\n// D9: always enable V_colmajor (the vLLM fork disables it with a macro -> the TMA descriptor is built on the row-major branch, which is wrong)\n#undef VCOLMAJOR_SWITCH\n#define VCOLMAJOR_SWITCH BOOL_SWITCH\n", 1),
])
print("OK", DST)
