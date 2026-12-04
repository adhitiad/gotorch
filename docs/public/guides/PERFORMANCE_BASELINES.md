# Performance baselines

This page records the benchmark method and a baseline measured on one supported host. The same collector runs on every supported target through the scheduled workflow, which publishes `baseline-<os>-<arch>` artifacts containing raw output, host metadata and a Markdown summary.

## Method

The collector is `.github/scripts/collect-benchmarks.ps1`. It records host metadata, runs the selected Go benchmarks with `-benchmem`, collects a CPU profile via `-cpuprofile` and a heap in-use profile via `-memprofile`, and reports the median of repeated samples.

```bash
pwsh -NoProfile -File .github/scripts/collect-benchmarks.ps1 \
  -OutputDir benchmarks/local \
  -Benchtime 200ms \
  -Count 5
```

The `Makefile` wrapper is `make bench-baseline`. The default benchmark selection covers CPU kernels, memory pools, scheduling, tensor copy, compilation, data batching and quantization. The summary keeps a smaller stable subset; raw output retains every executed case. The collector records `build_tags`, `GOFLAGS` and `GOTORCH_OPENBLAS_LIBRARY`; pass `-BuildTags gotorch_blas` for the OpenBLAS path and set `GOEXPERIMENT=simd` in the environment for the SIMD path.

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
| Collected UTC | 2026-11-30T07:38:56Z |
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
| `BenchmarkArenaAllocateRelease` | 70.61 | 112 | 2 | 5 |
| `BenchmarkBatchConstruction` | 183.6 | 560 | 3 | 5 |
| `BenchmarkCPUElementwise/purego-reference/add/float32/contiguous/n=65536` | 28093938 | 7864424 | 983049 | 5 |
| `BenchmarkCPUElementwisePeakMemory` | 33264714 | 7864445 | 983049 | 5 |
| `BenchmarkCPUMatMulReference/float32/contiguous/n=8` | 148197 | 57872 | 4433 | 5 |
| `BenchmarkCPUMatMulReference/float32/contiguous/n=64` | 70764333 | 27541989 | 2117650 | 5 |
| `BenchmarkExecutionEngineColdStart` | 1442 | 2912 | 21 | 5 |
| `BenchmarkFullCompilePipeline` | 5276 | 2328 | 58 | 5 |
| `BenchmarkNewExecutionPlan` | 1309 | 1272 | 24 | 5 |
| `BenchmarkParallelFor/chunk=256` | 12634 | 7680 | 145 | 5 |
| `BenchmarkPoolAllocateRelease/size=4096` | 155.6 | 56 | 2 | 5 |
| `BenchmarkQuantizeInt8PerTensor` | 148573 | 164337 | 29 | 5 |
| `BenchmarkQuantizedMatMul` | 429730 | 92968 | 43 | 5 |
| `BenchmarkSubmitWait/workers=4` | 1893 | 440 | 8 | 5 |
| `BenchmarkTensorCopy` | 21656 | 131672 | 24 | 5 |

The large allocation counts in the pure Go CPU kernels are a known characteristic of the current reference path. They are recorded rather than hidden so optimization work has an honest starting point.

## Comparative methodology and interpretation limits

Comparative benchmarks (Pure Go vs SIMD vs OpenBLAS, micro-kernel vs model-level) must follow the same rules:

- **Same workload**: identical operation, dtype, layout, shape, seed/inputs, and output verification before timing. Use `benchmarkCheckDifferential`/reference parity before reporting speedup.
- **Same environment**: report Go version, OS/arch, CPU model, GOMAXPROCS, `GOAMD64`, `GOEXPERIMENT`, `CGO_ENABLED`, build tags, library path/version for OpenBLAS, and power/thermal policy when relevant. Do not compare numbers across different machines without this metadata.
- **Metrics**: report at minimum `ns/op`, `B/op`, `allocs/op`; include throughput (`MB/s`, `elem/s`, `FLOP/s`) and `peak-heap-bytes` when available. `peak-heap-bytes` is sampled with `runtime.ReadMemStats`; it measures process-global heap in-use, includes sampling noise/overhead, is comparable only within the same run/environment, and is not a substitute for per-operation heap profiling. For thread scaling, report configured vs effective BLAS threads and Go workers (`BenchmarkCPUWorkerScaling` covers reference/SIMD, `BenchmarkCPUOpenBLASMatMul` covers OpenBLAS). For variance, use repeated runs (`-count>=5`) and report median/CV% or `benchstat` where possible.
- **Interpretation limits**: end-to-end backend cost may include staging/copy overhead (especially SIMD/OpenBLAS current storage contract), so results are not isolated ISA/vendor-kernel peak throughput. A faster result on one size/workload does not generalize to all sizes. Small workloads may regress due to dispatch/staging overhead.
- **No unsupported claims**: do not claim “lebih cepat” without equivalent data from the same workload and environment. Cite the benchmark name, command, host metadata and compared backends; a faster result for one size does not generalize. SIMD/OpenBLAS are opt-in and supported only for declared combinations; fallback/reference correctness takes precedence.

See [CPU compute](CPU_COMPUTE.md), [Testing and benchmarks](TESTING_BENCHMARKS.md), and [Stress and resource leak testing](STRESS_TESTING.md).

## Optional accelerator paths

The CPU baselines above are the release baseline. The optional GPU, TPU and NPU reference paths are measured separately, with their own host metadata, commands and medians. None of those figures are CPU baselines or hardware throughput claims. See [accelerator parity and benchmark evidence](ACCELERATOR_EVIDENCE.md).
