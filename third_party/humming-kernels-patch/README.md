# Humming header patches

`humming-kernels` is a W4/W8 GEMM package that ships inside the vLLM v0.28.0 image
(`humming-kernels[cu13]==0.1.12`, installed at `.../dist-packages/humming/`). Its kernels are header-only
CUDA, JIT-compiled at run time, so a change is a header replacement — no rebuild of the package.

Four of the 56 headers are modified here. `docker/Dockerfile.airace` copies them over the installed ones;
nothing else of the package is redistributed. Each change is annotated in place.

| Header | Change | Why |
|---|---|---|
| `memory/g2s_pipeline.cuh` | only the first warp of the producer spins on the mbarrier; the other three block at `bar.sync` | a blocked warp at `bar.sync` issues no instructions, unlike a spin loop, so it stops competing with the consumers for issue slots. The barrier only opens once warp 0 has passed the mbarrier, so ordering is unchanged |
| `memory/s2r_pipeline.cuh` | drop the weight-scale loads of iterations 2 and 3 of a stage | with group 128 and `kPartMmaShapeK` 16 the address is invariant inside a stage — SASS showed four identical `LDS.64` per stage. Iterations 0 and 1 already fill both slots of the double buffer |
| `mma/wgmma.cuh` | `wgmma_wait<1>` instead of `<0>` except on the last iteration of a stage | `run(i)` reads `regs_b[i%2]` and the following `transform_b` writes `regs_b[(i+1)%2]`, the buffer group *i-1* reads, so only group *i-1* has to be finished; group *i* may still be in flight. The last iteration still drains to 0 so anything leaving the loop is safe |
| `scheduler.cuh` | do not round the stream-K quota up to a multiple of `kNumStages` when one scale group fits inside a single K-block | with `bpg == 1` the loader carries no state across a block boundary, so the alignment protects nothing and only rounds the quota up (gate_up 42 → 44, down 21 → 24), leaving 8–18 SMs idle |

All four are performance-only: they do not change the arithmetic, and the tuned tile tables in
`vllm/airace/configs/humming_tuned_h200.json` were measured with them applied.
