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

The `Makefile` wrapper is `make bench-baseline`. The default benchmark selection covers CPU kernels, memory pools, scheduling, tensor copy, compilation, data batching and quantization. The summary keeps a smaller stable subset; raw output retains every executed case.

Each recorded value is the median of five samples at `200ms` per case. Timers are reset after fixture construction, so setup cost is not included. Optimization is off for the recorded run (`GOAMD64=v1`, no `GOEXPERIMENT`, `CGO_ENABLED=0`). Allocations are reported as `B/op` and `allocs/op`. Peak heap in-use per operation is captured from the heap profile (`go tool pprof -top -sample_index=inuse_space mem.prof`). CPU time per function is captured from the CPU profile (`go tool pprof -top cpu.prof`). Cold-start first execution is measured by `BenchmarkExecutionEngineColdStart`; steady-state execution by `BenchmarkExecutionEngineRun`; compile-only cost by `BenchmarkNewExecutionPlan` and `BenchmarkFullCompilePipeline`. These are implementation baselines, not claims about other frameworks or release speedups.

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

See [Testing and benchmarks](TESTING_BENCHMARKS.md) and [Stress and resource leak testing](STRESS_TESTING.md).

## Optional accelerator paths

The CPU baselines above are the release baseline. The optional GPU, TPU and NPU reference paths are measured separately, with their own host metadata, commands and medians. None of those figures are CPU baselines or hardware throughput claims. See [accelerator parity and benchmark evidence](ACCELERATOR_EVIDENCE.md).
