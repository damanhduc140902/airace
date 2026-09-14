"""patch_d9.py [src=vllm-fa-evo8] [dst=vllm-fa-d9] - D9: V^T tien-hoan-vi trong gmem (colmajor) + duong consumer PACKED.

Y tuong: abl_notrans (-20 %) cho thay transpose V cua producer la nut co chai. Neu gmem luu V^T[f(d)][g(n)] dung nhu STSM
cua producer tao ra trong smem (f, g suy tu tv_dump/tv_perm.py), thi TMA nap thang vao smem (khong transpose) va consumer
dung y nguyen duong packed (permute_Cregs = swap thanh ghi mien phi, permute_output_fp8 + epilogue permute nhu cu).
Ket qua mong doi: toc do = abl_notrans, so hoc = packed.

Thay doi (chi cho V_colmajor && Is_FP8):
  mainloop: permute_Cregs_fp8 va permute_output_fp8 ap dung cho ca V_colmajor; bo permute_Aregs_fp8;
            RescaleOBeforeGemm giong packed (!Is_FP8).
  launch template: FP8_TransposeV (co FP8PermuteCol cua epilogue) = Is_FP8 (ca colmajor); V_colmajor chi khi TMA (!PagedKVNonTMA).
  flash_api: get_pagedkv_tma -> luon TMA khi V colmajor; noi STD_TORCH_CHECK(v.stride(-1) == 1) (2 cho) -> cho phep stride token = 1;
             rao chan runtime: colmajor + paged KV phai qua TMA.
  static_switch.h: fork vLLM tat V_colmajor bang macro (#ifndef FLASHATTENTION_ENABLE_VCOLMAJOR -> hang false) -> bat lai.
Ngoai kernel: wrapper Python maybe_contiguous ep V contiguous khi stride(-1) != 1 -> phai thay (microbench2.py, d9_kvcache.install()).
Layout packed (v.stride(-1) == 1) KHONG doi -> .so van dung duoc voi cache cu.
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
     "if constexpr (false) { flash::permute_Aregs_fp8(tOrP); }  // D9: gmem da hoan vi", 3),
    ("if constexpr (Is_FP8 && !V_colmajor) { flash::permute_output_fp8(tOrO); }",
     "if constexpr (Is_FP8) { flash::permute_output_fp8(tOrO); }  // D9", 3),
    ("static constexpr bool RescaleOBeforeGemm = kHeadDim > 128 && (!Is_FP8 || V_colmajor) && IntraWGOverlap;",
     "static constexpr bool RescaleOBeforeGemm = kHeadDim > 128 && !Is_FP8 && IntraWGOverlap;  // D9: giong packed", 1),
    # duong V_colmajor trong fork bi "muc" (chua tung bien dich): 3 lech kieu khi StrideV = Stride<_1, i64, i64, i64>
    ("        StrideV const stride_V_new;\n",
     "        StrideQK const stride_V_new;  // D9: V_new luon row-major (AppendKV tat); StrideV colmajor lam lech kieu\n", 2),
    ("        StrideV const stride_Qv;\n", "        StrideQK const stride_Qv;  // D9: Qv row-major nhu Arguments\n", 1),
    ("params.ptr_V, params.headdim_v, params.stride_V,\n",
     "params.ptr_V, params.headdim_v, cute::conditional_return<!V_colmajor>(params.stride_V, StrideQK{}),  // D9: PagedKVManager chi dung stride V o duong non-TMA\n", 2),
])
sub("flash_fwd_launch_template.h", [
    ("static constexpr bool FP8_TransposeV = Is_FP8 && !V_colmajor;",
     "static constexpr bool FP8_TransposeV = Is_FP8;  // D9: epilogue un-permute cot O cho ca colmajor (gmem da hoan vi)", 1),
    # khi bat VCOLMAJOR, to hop PagedKVNonTMA x V_colmajor bi static_assert (mainloop:61) -> chi cho colmajor qua TMA
    ("            static constexpr bool V_colmajor = V_colmajor_ && sizeof(T) == 1;\n",
     "            static constexpr bool V_colmajor = V_colmajor_ && sizeof(T) == 1 && !PagedKVNonTMA;  // D9: colmajor chi qua TMA (static_assert mainloop)\n", 1),
])
sub("flash_api.cpp", [
    ("return params.page_size % kBlockN == 0 && params.seqlen_q * (params.h / params.h_k) > kBlockM;",
     "return params.page_size % kBlockN == 0 && (params.v_dim_stride != 1 || params.seqlen_q * (params.h / params.h_k) > kBlockM);  // D9: colmajor luon TMA", 1),
    # fork cua vLLM ep v.stride(-1) == 1 (2 cho) -> duong V_colmajor chua bao gio dung duoc; cho phep stride token = 1 nhu FA3 goc
    ("STD_TORCH_CHECK(v.stride(-1) == 1, \"Input tensor must have contiguous last dimension\");",
     "STD_TORCH_CHECK(v.stride(-1) == 1 || v.stride(-3) == 1, \"Input tensor V must have contiguous last dimension or contiguous seqlen dimension\");  // D9: cho phep V colmajor", 2),
])
# rao chan runtime: colmajor + paged KV ma khong TMA (page_size % kBlockN != 0) -> bao loi thay vi chay sai (V_colmajor bi ep false)
_p = os.path.join(DST, "hopper", "flash_api.cpp")
_s = open(_p, encoding="utf-8").read()
_anchor = "    params.pagedkv_tma = get_pagedkv_tma(params);" + chr(10)
assert _s.count(_anchor) == 2, _s.count(_anchor)
_i = _s.rfind(_anchor) + len(_anchor)   # lan cuoi = mha_fwd
_chk = "    STD_TORCH_CHECK(params.v_dim_stride == 1 || !params.page_table || params.pagedkv_tma, " + chr(34) + "D9: V colmajor voi paged KV can duong TMA (page_size % kBlockN == 0)" + chr(34) + ");" + chr(10)
open(_p, "w", encoding="utf-8").write(_s[:_i] + _chk + _s[_i:])
print("OK flash_api.cpp (rao chan runtime)")
sub("static_switch.h", [
    # fork vLLM tat V_colmajor bang macro (#ifndef FLASHATTENTION_ENABLE_VCOLMAJOR -> VCOLMAJOR_SWITCH = hang false):
    # kernel luon row-major, host dung TMA descriptor cho V colmajor theo nhanh row-major -> "Failed to initialize the TMA descriptor".
    ("  #define VCOLMAJOR_SWITCH BOOL_SWITCH\n#endif\n",
     "  #define VCOLMAJOR_SWITCH BOOL_SWITCH\n#endif\n// D9: luon bat V_colmajor (fork vLLM tat bang macro -> descriptor TMA dung nhanh row-major, sai)\n#undef VCOLMAJOR_SWITCH\n#define VCOLMAJOR_SWITCH BOOL_SWITCH\n", 1),
])
print("OK", DST)
