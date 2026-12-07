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
| Collected UTC | 2026-12-07T05:31:32Z |
| Go | go1.27.4 windows/amd64 |
| OS | Microsoft Windows 10.0.28000 |
| CPU | AMD Ryzen 5 5600G with Radeon Graphics |
| Logical processors | 12 |
| GOOS / GOARCH | windows / amd64 |
| GOAMD64 | v1 |
| GOEXPERIMENT | unset |
| CGO_ENABLED | 0 |
| Collector settings | `200ms` per case, 5 samples |

## Windows AMD64 results

| Benchmark | ns/op | B/op | allocs/op | Samples |
|---|---:|---:|---:|---:|
| `BenchmarkArenaAllocateRelease` | 12907 | 112 | 2 | 5 |
| `BenchmarkBatchConstruction` | 12358 | 560 | 3 | 5 |
| `BenchmarkCPUElementwise/purego-reference/add/float32/contiguous/n=65536` | 2026126 | 2359846 | 30 | 5 |
| `BenchmarkCPUElementwisePeakMemory` | 1630509 | 2359846 | 30 | 5 |
| `BenchmarkCPUMatMulReference/float32/contiguous/n=8` | 15016 | 4752 | 25 | 5 |
| `BenchmarkCPUMatMulReference/float32/contiguous/n=64` | 371183 | 164240 | 25 | 5 |
| `BenchmarkExecutionEngineColdStart` | 16926 | 6528 | 45 | 5 |
| `BenchmarkFullCompilePipeline` | 78482 | 28366 | 453 | 5 |
| `BenchmarkNewExecutionPlan` | 28238 | 7632 | 94 | 5 |
| `BenchmarkParallelFor/chunk=256` | 52526 | 7680 | 145 | 5 |
| `BenchmarkPoolAllocateRelease/size=4096` | 12327 | 56 | 2 | 5 |
| `BenchmarkQuantizeInt8PerTensor` | 182883 | 164344 | 29 | 5 |
| `BenchmarkQuantizedMatMul` | 530353 | 92968 | 43 | 5 |
| `BenchmarkSubmitWait/workers=4` | 13424 | 440 | 8 | 5 |
| `BenchmarkTensorCopy` | 56168 | 131674 | 24 | 5 |

This recording is an interim snapshot: it was measured at git head `7bff2dc90160a1db5d8f1ddb88a0cb423eaaab39` with a dirty tree (unrelated maintainer work in progress, recorded as `git_dirty=true` in the artifact), so regenerate it from a clean tree before quoting it as a publishable baseline. The drift against the previous recording (2026-11-30) is large in both directions — for example the elementwise reference case dropped from 983049 to 30 allocs/op after the storage-access changes, while the compiler cases rose — which is exactly why each recording must carry its code identity and date.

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
| elementwise-add f32 n=65536 | 2,026,126 | 483,626 | 11,304 | failed on this host* |
| matmul f32 64x64 | 371,183 | n/a in collector subset | 9,198 | 35,522 |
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
