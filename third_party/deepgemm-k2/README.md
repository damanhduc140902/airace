# K2: DeepGEMM promotion every 2 K-blocks

**Off by default** (`VLLM_FIX_K2=1` enables it). Measured gain: GEMM per step 595.2 → 589.7 ms (+0.9 %),
end to end inside the run-to-run noise. It is kept because it is a real kernel-level result and because
the data-side half of it is a good illustration of what a fused quantiser buys you.

## What it does

DeepGEMM's SM90 FP8 kernel promotes the tensor-core accumulator to FP32 once per 128-element K-block.
Promoting once per **two** K-blocks halves that traffic, but is only valid when the two blocks share a
scale. `sm90_fp8_gemm_1d2d.cuh` here adds that path (`kK2`, enabled by `DG_X_K2=1`, tile 128×192,
`DG_X_K2_MAX_K` caps it to K ≤ 8192 so the `down` shape with K = 17408 keeps the stock kernel).

The two data-side invariants are in `vllm/airace/deepgemm_k2.py`:

* **activations** — the quantiser takes the amax over pairs of 128-groups (1×256) and writes the same
  scale into both slots. This is the `PAIR` flag of `vllm/airace/fastquant.py` and of the fused MLP
  kernel, so there is one quantiser, not two.
* **weights** — after `process_weights_after_loading`, every fp8 block-scaled linear gets its
  `(N/128, K/128)` scales paired: `s' = max(s[2j], s[2j+1])`, and the fp8 values of the block with the
  smaller scale are multiplied by the (power-of-two) ratio. Exact except for sub-normal underflow, which
  zeroes about 1e-5 of the weights.

Quantisation quality against the unquantised bf16 GEMM is unchanged (error 0.03765 either way).

## Building it

vLLM builds DeepGEMM from source when `DEEPGEMM_SRC_DIR` is set
(`cmake/external_projects/deepgemm.cmake`), so:

```bash
git clone https://github.com/deepseek-ai/DeepGEMM /tmp/deepgemm
cp sm90_fp8_gemm_1d2d.cuh /tmp/deepgemm/deep_gemm/include/deep_gemm/impls/
DEEPGEMM_SRC_DIR=/tmp/deepgemm FULL=1 bash airace/scripts/build_image.sh
```

With the overlay image instead, put the resulting `_C.cpython-312-x86_64-linux-gnu.so` at
`third_party/prebuilt/deepgemm_k2_C.so`; `serve.sh` mounts it together with this header when
`VLLM_FIX_K2=1`.

Running with `VLLM_FIX_K2=1` but a stock DeepGEMM is **wrong**, not merely slow: the scales would be
paired while the kernel still promotes every block. `serve.sh` refuses to start in that case.
