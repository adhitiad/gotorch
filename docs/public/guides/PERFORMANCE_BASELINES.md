# Performance baselines

This page records the benchmark method and a baseline measured on one supported host. The same collector runs on every supported target through the scheduled workflow, which publishes `baseline-<os>-<arch>` artifacts containing raw output, host metadata, a machine snapshot, machine-readable results and a Markdown summary.

## Method

The collector is `.github/scripts/collect-benchmarks.ps1`. It records host metadata, runs the selected Go benchmarks with `-benchmem`, collects a CPU profile via `-cpuprofile` and a heap in-use profile via `-memprofile`, and reports the median of repeated samples.

```bash
pwsh -NoProfile -File .github/scripts/collect-benchmarks.ps1 \
  -OutputDir benchmarks/local \
  -Benchtime 200ms \
  -Count 5
```

The `Makefile` wrapper is `make bench-baseline`. The default benchmark selection covers CPU kernels, memory pools, scheduling, tensor copy, compilation, data batching and quantization. The summary keeps a smaller stable subset; raw output retains every executed case. The collector records `build_tags`, `GOFLAGS`, `GOTORCH_OPENBLAS_LIBRARY`, the package list, the measured git head and whether the tree was dirty; pass `-BuildTags gotorch_blas` for the OpenBLAS path and set `GOEXPERIMENT=simd` in the environment for the SIMD path. Every run also writes `machine.json` (the `gotorch env` snapshot: detected CPU features, effective `GOMAXPROCS`, registered backends) and `results.json`, the machine-readable record with schema `gotorch-benchmark/1` containing every raw sample (iterations, ns/op, B/op, allocs/op and all custom metrics) plus per-benchmark medians and CV%. A publishable baseline must come from a clean tree (`git_dirty=false`) on a native runner for the target; a cross-compiled build is never a baseline.

Each recorded value is the median of repeated samples (default `-count>=5` for baseline collection). Timers are reset after fixture construction, so setup cost is not included. The recorded reference baseline uses optimization-off settings (`GOAMD64=v1`, no `GOEXPERIMENT`, `CGO_ENABLED=0`); SIMD/OpenBLAS runs must record their own build settings and are not comparable to the reference baseline unless captured in the same environment. Latency is reported as `ns/op`; allocations as `B/op` and `allocs/op`; variance as `ns/op CV%` in collector summaries. Throughput should be reported with `SetBytes` and/or `ReportMetric` (`MB/s`, `elem/s`, `FLOP/s`) when meaningful. Peak runtime heap in-use is reported uniformly as `peak-heap-bytes` via `runtime.ReadMemStats` sampling in benchmarks; this is process-global heap in-use with sampling noise and overhead, comparable only within the same run and environment, and not a substitute for per-operation heap profiling. Collector summaries include `peak-heap-bytes (median)` when present. Heap profile (`go tool pprof -top -sample_index=inuse_space mem.prof`) and CPU profile (`go tool pprof -top cpu.prof`) remain available for deeper analysis; other packages write `cpu-<package>.prof` and `mem-<package>.prof`. Cold-start first execution is measured by `BenchmarkExecutionEngineColdStart`; steady-state execution by `BenchmarkExecutionEngineRun`; compile-only cost by `BenchmarkNewExecutionPlan` and `BenchmarkFullCompilePipeline`. Use `.github/scripts/compare-benchmarks.ps1` for regression/optional CV gate. These are implementation baselines, not claims about other frameworks or release speedups.

## Backend benchmark coverage

| Backend | Reproducible benchmark | Gate |
|---|---|---|
| Pure Go reference | `BenchmarkCPUElementwise`, `BenchmarkCPUMatMulReference`, `BenchmarkCPUModelLevel`, `BenchmarkCPUWorkerScaling` | always available |
| SIMD | `BenchmarkCPUElementwise`, `BenchmarkCPUSIMDThreshold`, `BenchmarkCPUComparativeMatMul`, `BenchmarkCPUWorkerScaling` | `GOEXPERIMENT=simd` plus AVX2/ASIMD |
| OpenBLAS | `BenchmarkCPUOpenBLASMatMul`, `BenchmarkCPUComparativeMatMul` | `-tags=gotorch_blas` plus `GOTORCH_OPENBLAS_LIBRARY` |

`BenchmarkCPUComparativeMatMul` runs reference, SIMD and OpenBLAS on identical shapes/inputs with a differential check when all are available; use that single-run comparison for speed statements. Per-backend commands are in `CPU_COMPUTE.md` under "Benchmark protocol".

## Supported targets

| Target | Native runner | Baseline source |
|---|---|---|
| Windows AMD64 | `windows-latest` | Recorded below from the local host; refreshed by `baseline-windows-latest-amd64` |
| Linux AMD64 | `ubuntu-latest` | Scheduled workflow artifact `baseline-ubuntu-latest-amd64` |
| Linux ARM64 | `ubuntu-24.04-arm` | Scheduled workflow artifact `baseline-ubuntu-24.04-arm-arm64` |

Run the workflow manually with the dispatch inputs to refresh a target. Compare results only within the same target, Go version, CPU features and thread configuration.

## Recorded host

| Field | Value |
|---|---|
| Collected UTC | 2026-12-09T23:56:43Z (after-optimization clean run, TASK_28; baseline run 2026-12-09T15:21:14Z at `e6cf7e0`) |
| Go | go1.27.4 windows/amd64 |
| OS | Microsoft Windows 10.0.28000 |
| CPU | AMD Ryzen 5 5600G with Radeon Graphics |
| Logical processors | 12 |
| GOOS / GOARCH | windows / amd64 |
| GOAMD64 | v1 |
| GOEXPERIMENT | unset |
| CGO_ENABLED | 0 |
| Collector settings | `200ms` per case, 5 samples |

## Windows AMD64 results (TASK_28 clean before/after)

Clean-tree collector runs on this host, reference settings (`GOAMD64=v1`, `CGO_ENABLED=0`, no `GOEXPERIMENT`, no build tags): **before** at `e6cf7e0` (2026-12-09T15:21:14Z, `git_dirty=false`) and **after** at `21a1ed2` (2026-12-09T23:56:43Z, `git_dirty=false`). Windows power scheme during both runs: `Performa tinggi` (High performance). Medians of 5 samples (`200ms` benchtime); CV% is `ns/op` dispersion of the after run.

| Benchmark | Before ns/op | After ns/op | Δ median | After CV% | After B/op | After allocs/op |
|---|---:|---:|---:|---:|---:|---:|
| `BenchmarkArenaAllocateRelease` | 12039 | 12401 | +3.0% | 3.49 | 112 | 2 |
| `BenchmarkBatchConstruction` | 12445 | 12672 | +1.8% | 14.46 | 560 | 3 |
| `BenchmarkCPUElementwise/purego-reference/add/float32/contiguous/n=65536` | 1769444 | 1137236 | **−35.7%** | 5.17 | 786976 | 27 |
| `BenchmarkCPUElementwisePeakMemory` | 1338333 | 1042209 | −22.1% | 3.56 | 786977 | 27 |
| `BenchmarkCPUMatMulReference/float32/contiguous/n=8` | 14755 | 14008 | −5.1% | 4.6 | 4752 | 25 |
| `BenchmarkCPUMatMulReference/float32/contiguous/n=64` | 245029 | 261701 | +6.8% | 6.91 | 164240 | 25 |
| `BenchmarkCPUModelLevel/mlp-small/batch=1/mixed` | 53682 | 53013 | −1.2% | 5.48 | 83376 | 132 |
| `BenchmarkCPUWorkerScaling/elementwise-add/float32/purego-reference/workers=1` | 1317249 | 1033195 | −21.6% | 2.55 | 786979 | 27 |
| `BenchmarkCPUWorkerScaling/elementwise-add/float32/purego-reference/workers=4` | 962797 | 491378 | −49.0% | 20.04 | 787336 | 35 |
| `BenchmarkCPUWorkerScaling/matmul/float32/purego-reference/workers=1` | 1325016 | 1388999 | +4.8% | 1.56 | 622992 | 25 |
| `BenchmarkCPUWorkerScaling/matmul/float32/purego-reference/workers=4` | 595421 | 643705 | +8.1% | 7.94 | 721625 | 36 |
| `BenchmarkExecutionEngineColdStart` | 17881 | 16768 | −6.2% | 7.05 | 6528 | 45 |
| `BenchmarkFullCompilePipeline` | 105130 | 97336 | −7.4% | 2.73 | 52636 | 739 |
| `BenchmarkNewExecutionPlan` | 26419 | 25511 | −3.4% | 7.89 | 7632 | 94 |
| `BenchmarkParallelFor/chunk=256` | 26585 | 28863 | +8.6% | 3.74 | 7680 | 145 |
| `BenchmarkPoolAllocateRelease/size=4096` | 11849 | 13055 | +10.2% | **75.42** | 56 | 2 |
| `BenchmarkQuantizedMatMul` | 487502 | 536200 | +10.0% | 6.71 | 92968 | 43 |
| `BenchmarkQuantizeInt8PerTensor` | 165143 | 198591 | +20.3% | 13.8 | 164344 | 29 |
| `BenchmarkSubmitWait/workers=4` | 12147 | 13462 | +10.8% | 4.12 | 440 | 8 |
| `BenchmarkTensorCopy` | 45714 | 40917 | −10.5% | 8.9 | 131673 | 24 |

Targeted same-session measurements for workloads outside the collector subset (medians; see TASK_28 §6 for the full evidence): contiguous reductions improved by 85–88% (mean f32 n=65536: 2,439,889 → 283,332 ns/op); the new `BenchmarkCPUConv2DReference` improved 31,583,286 → 1,579,761 ns/op (−95.0%, B/op 1,440 → 231,778 from staging slices); decoder prefill Seq256 (attention-dominated) 3,118,356,000 → 1,168,542,400 ns/op (−62.5%, allocations unchanged). The unchanged reference MatMul control stayed within noise in paired same-session runs, confirming the gains are from the optimizations, not session drift — collector-to-collector drift on this host is itself ~±10% on untouched rows (see the regression-gate note below).

**Superseded interim recording.** The previous Windows table in this document was an interim dirty-tree snapshot at `7bff2dc` (2026-12-07, `git_dirty=true`, explicitly marked non-publishable) and is replaced by the clean runs above. The drift against older recordings remains large in both directions (e.g. elementwise reference allocs/op fell from ~2.36 MB/op before TASK_28 to 786,976 B/op after), which is exactly why each recording must carry its code identity and date.

## Regression-gate outcome for this change (TASK_28)

`compare-benchmarks.ps1` (baseline `e6cf7e0` → after `21a1ed2`, both clean, same settings) returned exit **2 (hard regression)** on exactly one row: `BenchmarkSubmitWait/workers=4` +10.83% median at low CV. Diagnosis, recorded rather than suppressed: the row measures scheduler submit/wait latency; no TASK_28 diff touches the scheduler or its allocation profile (440 B/op, 8 allocs/op unchanged in both runs), its CPU profile is dominated by runtime synchronization/parking, and untouched control rows drift by the same ±10% between collector sessions on this host. Per the gate's own contract the baseline does **not** advance on a hard failure; the row is therefore published here as a known, diagnosed non-code regression to be re-checked on the next scheduled baseline refresh, and no threshold was loosened to make it pass. Two further rows are documented as inconclusive/warnings by the gate: `QuantizeInt8PerTensor` +20.25% (warning band; its baseline CV was already 20.91%, and the workload is untouched by TASK_28) and `PoolAllocateRelease/size=4096` +10.18% at 75.42% CV (noisy/inconclusive by rule).

## SIMD results (separate configuration, not merged with Pure Go)

Clean collector run at `21a1ed2` with `GOEXPERIMENT=simd` (otherwise identical settings, 2026-12-10T00:00:18Z, `git_dirty=false`; host detects AVX2+AES). SIMD rows are reported separately and must not be compared against the Pure Go reference rows above as if they were the same configuration:

| Benchmark (SIMD run) | ns/op (median) | CV% | B/op | allocs/op |
|---|---:|---:|---:|---:|
| `BenchmarkCPUElementwise/archsimd-cpu/add/float32/contiguous/n=65536` | 574898 | 20.84 | 1573200 | 17 |
| `BenchmarkCPUWorkerScaling/elementwise-add/float32/archsimd-cpu/workers=1` | 586785 | 15.14 | 1573201 | 17 |
| `BenchmarkCPUWorkerScaling/elementwise-add/float32/archsimd-cpu/workers=4` | 397089 | 22.08 | 1573528 | 25 |
| `BenchmarkCPUWorkerScaling/matmul/float32/archsimd-cpu/workers=1` | 1606791 | 1.18 | 393776 | 26 |
| `BenchmarkCPUWorkerScaling/matmul/float32/archsimd-cpu/workers=4` | 555059 | 7.47 | 394108 | 34 |

Within the SIMD run itself, the SIMD elementwise path (574,898 ns/op) is faster than its own Pure Go row (1,200,676 ns/op) on the identical workload — the supported same-configuration comparison. OpenBLAS numbers are **not** published here: this host has no OpenBLAS library configured (`GOTORCH_OPENBLAS_LIBRARY` unset in every run above), so OpenBLAS remains measured only by the CI OpenBLAS job and `BenchmarkCPUComparativeMatMul` when configured, per the backend coverage table below.

## Comparative methodology and interpretation limits

Comparative benchmarks (Pure Go vs SIMD vs OpenBLAS, micro-kernel vs model-level) must follow the same rules:

- **Same workload**: identical operation, dtype, layout, shape, seed/inputs, and output verification before timing. Use `benchmarkCheckDifferential`/reference parity before reporting speedup.
- **Same environment**: report Go version, OS/arch, CPU model, GOMAXPROCS, `GOAMD64`, `GOEXPERIMENT`, `CGO_ENABLED`, build tags, library path/version for OpenBLAS, and power/thermal policy when relevant. Do not compare numbers across different machines without this metadata.
- **Metrics**: report at minimum `ns/op`, `B/op`, `allocs/op`; include throughput (`MB/s`, `elem/s`, `FLOP/s`) and `peak-heap-bytes` when available. `peak-heap-bytes` is sampled with `runtime.ReadMemStats`; it measures process-global heap in-use, includes sampling noise/overhead, is comparable only within the same run/environment, and is not a substitute for per-operation heap profiling. For thread scaling, report configured vs effective BLAS threads and Go workers (`BenchmarkCPUWorkerScaling` covers reference/SIMD, `BenchmarkCPUOpenBLASMatMul` covers OpenBLAS). For variance, use repeated runs (`-count>=5`) and report median/CV% or `benchstat` where possible.
- **Interpretation limits**: end-to-end backend cost may include staging/copy overhead (especially SIMD/OpenBLAS current storage contract), so results are not isolated ISA/vendor-kernel peak throughput. A faster result on one size/workload does not generalize to all sizes. Small workloads may regress due to dispatch/staging overhead.
- **No unsupported claims**: do not claim “lebih cepat” without equivalent data from the same workload and environment. Cite the benchmark name, command, host metadata and compared backends; a faster result for one size does not generalize. SIMD/OpenBLAS are opt-in and supported only for declared combinations; fallback/reference correctness takes precedence.

See [CPU compute](CPU_COMPUTE.md), [Testing and benchmarks](TESTING_BENCHMARKS.md), and [Stress and resource leak testing](STRESS_TESTING.md).

## External comparison (PyTorch, CPU)

An isolated PyTorch harness (PyTorch 2.12.0+cpu, Python 3.14.5, CPU only, one thread) was measured on the same host against the Go collector series. The full paired table, support matrix, and per-workload compile status are regenerated by `.github/scripts/generate-performance-report.ps1` into `tools/pytorch-benchmark/performance-report.json` and `performance-report.md` from the retained raw artifacts (`results.json` files under `tools/pytorch-benchmark/inputs/` and the harness output). Key medians (ns/op):

| Workload | Go Pure Go | Go SIMD | PyTorch eager | PyTorch compile |
|---|---:|---:|---:|---:|
| elementwise-add f32 n=65536 | 2,026,126 (interim dirty-tree Go series; replaced for Pure Go by the TASK_28 clean runs above) | 483,626 | 11,304 | failed on this host* |
| matmul f32 64x64 | 371,183 (interim dirty-tree Go series; replaced for Pure Go by the TASK_28 clean runs above) | n/a in collector subset | 9,198 | 35,522 |
| matmul f32 256x256 | n/a in collector subset | n/a in collector subset | 337,718 | 394,540 |
| mlp forward batch=1 (64->64->10) | 70,050 | n/a in collector subset | 28,388 | failed on this host* |

\* `torch.compile` (Inductor CPU code generation) failed on the reference Windows host for generated-kernel workloads because its compiler probe requires an MSVC toolchain that is not installed; only the matmul workloads compiled (extern BLAS path), and there compile mode was slower than eager at these sizes before counting compile time (0.11–0.22 s). Failed cases are recorded per workload in the harness JSON and must be shown wherever compile numbers are quoted. Elementwise-relu, reduction-sum, and decoder-forward rows have no Go values in the collector subset (marked n/a in the generated report); the decoder workload is shape-equivalent-approximate, not an identical architecture. PyTorch CPU matmul uses vendor BLAS, so its like-for-like Go pairing is the OpenBLAS path rather than the scalar Pure Go reference. These are single-host CPU observations at one thread count, not framework-level speed guarantees. The Go series above were collected on 2026-12-07 from a dirty maintainer tree (recorded in each artifact) and are interim snapshots; regenerate from a clean tree before quoting them as publishable baselines. No GPU comparison exists in this report (no CUDA device on the reference host).

## Regression gate

The scheduled workflow compares each new collector artifact against the previous artifact for the same target and writes `compare-report.json` (schema `gotorch-benchmark-compare/1`) into the uploaded artifact. The gate uses the machine-readable `results.json` inputs:

- Wall time: a median regression of 10% or more is a hard failure only when both measurements are trustworthy (CV% at or below 20%). With CV% in the 20–35% band it is a warning; above 35% the measurement is treated as noisy and inconclusive. Noisy results never fail the job and do not advance the baseline.
- Allocations: `allocs/op` and `B/op` increases above 10% are hard failures regardless of CV, because allocation counts are driven by code changes rather than host noise.
- Exit codes: 0 = pass (baseline advances), 3 = noisy/inconclusive (warning only, baseline retained), 2 = hard regression (job fails, baseline retained, compare report attached to the artifact for inspection).

Correctness is gated separately by the test suite and by the differential checks that run before any benchmark timing; this gate only ever compares already-measured performance artifacts. To run the comparison locally:

```powershell
pwsh -NoProfile -File .github/scripts/compare-benchmarks.ps1 `
  -BaselineJson <previous-results.json> -CurrentJson <current-results.json> `
  -ReportJson compare-report.json
```

## Optional accelerator paths

The CPU baselines above are the release baseline. The optional GPU, TPU and NPU reference paths are measured separately, with their own host metadata, commands and medians. None of those figures are CPU baselines or hardware throughput claims. See [accelerator parity and benchmark evidence](ACCELERATOR_EVIDENCE.md).
