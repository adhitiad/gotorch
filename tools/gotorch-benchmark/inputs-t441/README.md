# GoTorch TASK_44 T44.1 same-host backend comparison artifacts

Raw evidence for the interim T44.1 series (2026-12-14, one session, one host;
tree recorded `git_dirty=true` because the T44.0 docs/artifacts were left
uncommitted by owner decision — no `src/`/`cmd/` changes are in this series).
Full methodology, tables and caveats are in
`docs/internal/audit/TASK_44_PERFORMANCE_T44.1.md`. Environment and exact
commands are in `environment.txt`.

| Path | Meaning |
|---|---|
| `purego/` | TASK_12 collector output, default build (Pure Go reference rows) |
| `simd/` | Same collector filter with `GOEXPERIMENT=simd` (archsimd-cpu rows + registry-threshold diagnostic) |
| `openblas/` | Collector with `-tags=gotorch_blas` + verified OpenBLAS 0.3.34 DLL (see `environment.txt` provenance) |
| `dispatch-default.json` / `dispatch-simd.json` / `dispatch-blas.json` | `gotorch dispatch` selector snapshots per build variant (selected backend + fallback per op) |
| `env-default.json` / `env-simd.json` / `env-blas.json` | `gotorch env` registered-backend snapshots per build variant |
| `kernelonly-simd.txt` | `BenchmarkCPUSIMDKernelOnly` diagnostic (raw kernel, no staging/dispatch) — separate from end-to-end rows |
| `pytorch-t441-{1t,4t,12t}.json` | PyTorch 2.15.0+cpu eager, W1 workloads |
| `pytorch-t441-compile-1t.json` | PyTorch torch.compile stratum, matmul rows only |
| `tensorflow-t441-1t.json` | TensorFlow 2.22.0 eager + graph at 1 thread |
| `tensorflow-t441-{4t,12t}.json` | TensorFlow eager only |
| `candle-t441-{1t,4t,12t}.json` | Candle 0.11.1, `RAYON_NUM_THREADS` per stratum |
| `burn-t441-{1t,4t,12t}.json` | Burn 0.19.0 NdArray/Cpu, `RAYON_NUM_THREADS` per stratum |

The first Candle invocation in this session wrote zero-byte files because the
output path contained a `:` (interpreted as an NTFS alternate-data-stream
separator); those files were deleted and the stratum was rerun cleanly. The
retained `candle-t441-*.json` files are the clean rerun.

Historical TASK_37/TASK_43 artifacts were not modified.
