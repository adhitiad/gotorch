# TASK 48 — Matmul Lane T48.3: n=64 Benchmark + Clean Verification

> **Status:** T48.3 n=64 size implemented; clean-tree sessions executed
> 2026-12-14 from a clean worktree. **Verdicts are Blocked, not
> Pass/Partial**: the host remained saturated at 100% CPU by an
> unrelated process ("Internet Speed Monitor Lite", ~965–1081%
> process CPU sampled per-process; owner chose not to stop it), so Go
> rows fail the TASK_12 CV ≤20% gate in most sessions. No
> verdict-bearing claim is made from these sessions. A rerun on an
> idle host with the recorded commands is the remaining step.
> **Measured commit:** `ff46c46` (clean worktree, collector
> `git_dirty=false` in every artifact). Subsequent local commits
> `b776a14` (fused bias epilogue, 3-input only) and `01b6aa0`
> (compiler transpose-as-view) do not change the arithmetic of the
> measured 2-input OpenBLAS/PureGo kernels; focused tests pass on
> final HEAD. No push was made; native CI remains pending owner
> push authorization.

## Changes for this lane

- `src/compute/compute_benchmark_test.go`: `BenchmarkCPUOpenBLASMatMul`
  sizes `{32,128,256}` → `{32,64,128,256}`. The `openblas-bench` CI
  job runs this benchmark by name, so Linux CI gains the n=64 rows
  automatically on next push.
- `src/compute/compute_benchmark_test_part2_test.go`:
  `BenchmarkCPUComparativeMatMul` sizes likewise, giving Pure Go /
  (SIMD-present) / OpenBLAS-present comparison rows at n=64.
- `docs/public/guides/CPU_COMPUTE.md`: OpenBLAS suite size list updated.

## Methodology (TASK_12 policy, unchanged)

- Same workloads as T44.1 W1: `matmul-n64`, `matmul-n256`, float32,
  contiguous. Go rows: collector 5 samples × 200 ms benchtime,
  median + CV reported; PyTorch pinned harness (torch 2.15.0+cpu,
  venv in `tools/pytorch-benchmark`) 5 samples, target 0.2 s.
- 1T stratum: Go `GOMAXPROCS=1`, OpenBLAS `go-workers=1/blas-threads=1`
  (effective threads recorded per row in `benchmark.txt`:
  configured 1.000 / effective 1.000). PyTorch `--threads 1`.
- Backend proof: `inputs-t48/dispatch-blas.json` (matmul → selected
  `openblas-cpu`, `fallback=false`) and `dispatch-default.json`
  (Pure Go build) generated with `cmd/gotorch dispatch --op=matmul`
  from the clean worktree. OpenBLAS DLL pinned by SHA-256
  `0486735c359a67419d8832e3c40e2837f8762baebcdf4b62d3b18c91f9ece12e`
  (same pin as T44.1; verified by hash before use).
- Quality gate on every row: Go benchmarks differential-check against
  the Pure Go reference before timing (`benchmarkCheckDifferential`);
  PyTorch harness verifies against its float64 reference before
  timing (`"equivalence": "exact"` in every JSON artifact). Rows
  failing CV ≤20% on either side are used for no verdict.

## Results (median ns/op, CV%)

### 1T — OpenBLAS Go vs PyTorch eager

| Workload | Session | Go OpenBLAS 1/1 | PyTorch 1T | Factor (indicative) | CV gate |
|---|---|---:|---:|---:|---|
| matmul-256 | clean1 | 1.628.966 (33,33%) | 438.735 (5,08%) | 3,71× behind | FAIL (Go) |
| matmul-256 | clean2 | 989.678 (26,20%) | 373.057 (3,72%) | 2,65× behind | FAIL (Go) |
| matmul-64 | clean1 | 51.316 (13,13%) | 11.006 (5,18%) | 4,66× behind | pass both |
| matmul-64 | clean2 | 32.871 (31,81%) | 11.324 (5,79%) | 2,90× behind | FAIL (Go) |

Pure Go context (same clean sessions, diagnostic only):
matmul-64 1.546.212 (CV 22,7%, clean1); matmul-256 58.858.775
(CV 38,26%, clean1).

The earlier contaminated session (`session1-*`, GOMAXPROCS unset=12)
is retained in `inputs-t48/session1-openblas` labelled non-evidence:
medians were 10–60× worse with CVs to 164%, demonstrating that the
12-runtime-thread configuration under a saturated host destroys the
measurement. It is not used for any verdict.

**Verdict: Blocked for both workloads.** Only clean1 matmul-64 passes
the CV gate on both sides (indicative 4,66× behind PyTorch), but the
second clean session fails CV on the Go side, so the two-session
reproducibility requirement for a Partial verdict is not met under
the TASK_12 gate. No Pass is claimed anywhere in this lane; the
pre-existing local T48.2 indication for matmul-256 (198 µs) was
measured on an uncontended tree at that time and is **not** promoted
by these sessions.

### 4T — Blocked (host saturation breaks the pinned protocol)

PyTorch `--threads 4` produced median 20.468.708 ns (n=64) and
22.938.082 ns (n=256) in session1 — a spin-starvation pathology of
the pinned harness on the saturated host (diagnosed: the same probe
with `OMP_WAIT_POLICY=PASSIVE` reads 60.619 ns for n=64, still slower
than 1T; that variant deviates from the pinned protocol and was not
used for any row). Go 4-worker rows exist only in the contaminated
session1. **4T stratum: Blocked for both workloads** until measured
on an idle host. Thread-policy "tuning" conclusions are therefore
not drawn; the benchmark grid (workers × threads {1,2,4}) and
effective-thread recording are in place for that rerun.

## Reference matmul blocking re-evaluation (T48.3 bullet 3)

CPU profile of Pure Go reference matmul-64 (GOMAXPROCS=1,
`BenchmarkCPUComparativeMatMul/purego-reference/float32/n=64`):
96,18% cum in `executeMatMulContiguousTyped.func1` (the MAC loop;
the kernel already accumulates in 32-row blocks). The profile indicts
scalar arithmetic throughput, not packing/blocking layout — at n=64
both operands are 16 KiB and cache-resident. Consistent with TASK_28,
blocking was **not** changed. Recorded here so the bullet closes on
evidence rather than speculation.

## Reproduction commands (idle host rerun)

From a clean worktree at the measured commit, with the pinned DLL:

```powershell
$env:CGO_ENABLED='0'; $env:GOMAXPROCS='1'
$env:GOTORCH_OPENBLAS_LIBRARY='<temp>\openblas-t441\extracted\bin\libopenblas.dll'
powershell -NoProfile -ExecutionPolicy Bypass -File .github\scripts\collect-benchmarks.ps1 `
  -OutputDir tools\gotorch-benchmark\inputs-t48\<session>-openblas `
  -Filter 'BenchmarkCPUOpenBLASMatMul' `
  -NameFilter '^BenchmarkCPUOpenBLASMatMul/float32/n=(64|256)/go-workers=1/blas-threads=1$' `
  -Benchtime 200ms -Count 5 -BuildTags gotorch_blas
# Pure Go rows: same collector without BuildTags/DLL,
# -Filter 'BenchmarkCPUComparativeMatMul',
# -NameFilter '^BenchmarkCPUComparativeMatMul/purego-reference/float32/n=(64|256)$'
# PyTorch (tools/pytorch-benchmark):
.venv\Scripts\python.exe pytorch_benchmark.py --workloads matmul-n64,matmul-n256 `
  --modes eager --threads 1 --samples 5 --target-seconds 0.2 --output <...>
```

## Verification for this lane

- Focused tests PASS: `TestTransposedBMatMul*`, `TestMatMulBiasBitIdenticalT48`
  (default, `GOEXPERIMENT=simd`, `-tags=gotorch_blas`).
- Full suites PASS: compute, nn, transformer, inference, compiler,
  nncompile (last two after the transpose-view change; decoder parity
  tests unchanged).
- Cross-builds CGO_ENABLED=0: linux/amd64, linux/arm64, windows/amd64 PASS.
- Docs validation PASS (`validate-docs.ps1`).
