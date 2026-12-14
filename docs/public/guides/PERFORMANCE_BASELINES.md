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

## GGUF Q6_K packed execution (TASK_36 T36.4 local measurement)

An interim, single-host measurement of the Q6_K packed path (TASK_36 T36.2–T36.4) on the recorded Windows host (AMD Ryzen 5 5600G, 12 logical processors, 15.3 GB RAM, Go 1.27.4, `GOMAXPROCS=12`, no build tags). This was measured from a **dirty working tree** at HEAD `c58eaf0` plus the uncommitted TASK_36 changes, so it is **not** a TASK_28-clean baseline and does not advance the baseline artifact; regenerate from a clean tree before quoting it as one. Fixture: `qwen2.5-0.5b-instruct-q6_k.gguf` (Qwen/Qwen2.5-0.5B-Instruct-GGUF @ `9217f5db79a29953eb74d5343926648285ec7e67`, Apache-2.0, SHA-256 `2f82233630c349ccf6b8daccf48f9a7865713d9f08a2eadfa456cebe9b97c7f5`). Workload: prompt token IDs `[785 6722 315 9625 374]` ("The capital of France is"), 8 greedy tokens, one warmup run per mode, packed measured over 3 runs and dense over 1 measured run (cost), identical prompt/sequence/settings in both modes. Commands:

```bash
GOTORCH_T36_Q6K_PATH=<path.gguf> GOTORCH_T36_Q6K_MODE=packed go test ./src/inference -run TestGGUFRealQ6KPerfEvidence -v -count=1 -timeout 30m
GOTORCH_T36_Q6K_PATH=<path.gguf> GOTORCH_T36_Q6K_MODE=dense  go test ./src/inference -run TestGGUFRealQ6KPerfEvidence -v -count=1 -timeout 30m
GOAMD64=v1 CGO_ENABLED=0 go test ./src/compute -run=NONE -bench "BenchmarkPackedMatVecQ4_0|BenchmarkPackedMatVecQ6K" -benchtime=200ms -count=5 -benchmem
```

| Measurement (same host/method) | Packed (`PackedWeights`) | Dequantized dense (reference) |
| --- | ---: | ---: |
| Parse file | 2,435 ms | 2,396 ms |
| Load/bind | 2,586 ms | 118,384 ms |
| TTFT (median; packed n=3, dense n=1) | 1,537 ms | 66,491 ms |
| Prefill (tracer avg) | 1,579 ms | 90,294 ms |
| Decode (mean inter-token) | 527 ms/token (1.90 tok/s) | 75,324 ms/token (0.013 tok/s) |
| Total request, 8 tokens (median) | 5,270 ms | 593,762 ms (single run) |
| Sampled peak RSS (50 ms working-set sampling) | 5.72 GB | 12.56 GB (on 15.3 GB RAM; memory pressure possible) |
| Generated tokens | `[12095 13 1084 374 279 7772 3283 304]` | identical |

Isolated kernel medians (5 samples, `GOAMD64=v1 CGO_ENABLED=0`): Q6_K `PackedMatVec` at the `ffn_down` shape (in 4864, out 896) 1,686,639 ns/op, 5,576 B/op, 22 allocs/op; Q4_0 control (in 896, out 1024) 373,764 ns/op, 5,584 B/op, 22 allocs/op. Output correctness and tokens were verified before timing (packed tokens identical to the dense reference on this prompt; greedy packed outputs are prefix-identical to a pinned Ollama 0.40.15/llama.cpp raw reference on 4/4 quality prompts). These ratios are same-host observations of the tape-based float64 dense path versus the direct packed kernel on this workload, not general speed guarantees; generator-level allocation churn is high in both modes and its profiling is tracked in the TASK_36 T36.4 audit. Full method, raw logs, and caveats: `docs/internal/audit/TASK_36_AUDIT_T36.4.md`.

## Cross-framework matrix and generator churn fix (2026-12-11, interim)

After the Q6_K measurements above, the dominant generator allocation churn was profiled and fixed: inference leaf variables now retain instead of copy parameter tensors (`NewContextWithBorrowedLeaves`, training semantics unchanged), and RoPE buffer slicing reads only the requested range. On the same packed Q6_K checkpoint and method, decode improved from 527 ms/token (1.90 tok/s) to 263 ms/token (3.81 tok/s), TTFT median from 1,537 ms to 1,099 ms, and measured per-token allocation from 972 MB to 146 MB (−85%), with generated tokens unchanged. This remains a dirty-tree local measurement, not a clean baseline.

A same-host interim matrix against other frameworks (medians; Go `GOAMD64=v1 CGO_ENABLED=0` Pure Go reference backend, PyTorch 2.12.0+cpu, Candle 0.11.1 CPU, Burn 0.19 NdArray CPU; TensorFlow not measured — not installed on this host) gives no general-workload win for GoTorch: elementwise add f32 n=65536 — Go 907,250 ns/op vs PyTorch 11,424 ns (1 thread) / Candle 54,381 ns / Burn 112,005 ns; matmul f32 64×64 — Go 227,250 ns vs Candle 7,325 ns / PyTorch 8,550 ns / Burn 22,764 ns; small MLP batch=1 — Go 58,424 ns (mixed-dtype bench, approximate pairing) vs Candle 4,792 ns / PyTorch 27,853 ns (1 thread) / Burn 29,956 ns. Per-workload verdicts, reproduction commands, and caveats (single host, timing-only for Candle/Burn, library-default threading) are recorded in `docs/internal/audit/PERF_MATRIX_20261211.md`.

## Cross-framework comparison T37.2 (2026-12-11/12, interim dirty-tree)

TASK_37 T37.2 supersedes the interim matrix above with retained, reproducible harnesses for all four comparison frameworks on this host (Windows AMD64, Ryzen 5 5600G, `git_dirty=true`, single host — interim measurements, not publishable clean baselines). Full per-workload tables, capability-gap matrix, and raw-artifact inventory: `docs/internal/audit/TASK_37_PERFORMANCE_T37.2.md`. Headline medians (ns/op, eager, 1 thread; GoTorch Pure Go reference backend): elementwise add n=65536 — Go 895,456 vs Candle 9,731 / PyTorch 11,034 / Burn 35,782 / TensorFlow 36,998; matmul f32 64×64 — Go 263,937 vs Candle 5,911 / PyTorch 8,580 / Burn 15,608 / TensorFlow 44,144; SmolLM2-135M pinned inference — Go load 5,383 ms / TTFT 2,399 ms vs PyTorch (transformers, float32) load 159 ms / TTFT 81 ms, with identical gated output tokens on both sides. GoTorch wins no measured W1 workload on this host; no cross-framework ranking is claimed. TensorFlow is measured (2.22.0), not omitted; decoder SFT/LoRA rows for external frameworks are recorded not-run with reasons in the audit. Platform execution distinctions for these measurements (Windows native, Linux AMD64 under WSL2, Linux ARM64 cross-build locally with committed-tree CI cited separately) are recorded in the TASK_37 T37.3 platform record (`docs/internal/audit/TASK_37_PLATFORM_T37.3.md`); the cross-platform comparability gate remains open.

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

## TASK_44 clean optimized-backend series (2026-12-14, commit 4372b78)

Clean-tree series at `4372b786676734d28fa5ab54f5412f430b826dad` on the same recorded host (collector `git_dirty=false`; TASK_12 collector, 200 ms × 5, medians with CV%). This section is additive: the TASK_28 and interim sections above are unchanged historical data. Full evidence: [T44.1 performance record](../../internal/audit/TASK_44_PERFORMANCE_T44.1.md), [T44.2 optimization record](../../internal/audit/TASK_44_OPTIMIZATION_T44.2.md), [T44.3 model record](../../internal/audit/TASK_44_PERFORMANCE_T44.3.md), [T44.4 verification record](../../internal/audit/TASK_44_VERIFICATION_T44.4.md).

Pure Go reference (default build, no tags):

| Benchmark | ns/op (median) | CV% | B/op | allocs/op |
|---|---:|---:|---:|---:|
| `BenchmarkCPUElementwise/purego-reference/add/float32/contiguous/n=256` | 11445 | 2.92 | 640 | 28 |
| `BenchmarkCPUElementwise/purego-reference/add/float32/contiguous/n=4096` | 22399 | 5.97 | 752 | 29 |
| `BenchmarkCPUElementwise/purego-reference/add/float32/contiguous/n=65536` | 235199 | 0.78 | 752 | 29 |
| `BenchmarkCPUElementwise/purego-reference/mul/float32/contiguous/n=65536` | 253500 | 1.23 | 752 | 29 |
| `BenchmarkCPUElementwiseUnary/purego-reference/relu/float32/contiguous/n=65536` | 250905 | **49.01**† | 560 | 15 |
| `BenchmarkCPUReduction/sum/float32/n=1048576` | 776812 | 1.90 | 32 | 4 |
| `BenchmarkCPUMatMulReference/float32/contiguous/n=64` | 218191 | 2.18 | 115088 | 22 |
| `BenchmarkCPUModelLevel/mlp-small/batch=1/mixed` | 47131 | 1.89 | 62256 | 128 |
| `BenchmarkCPUWorkerScaling/elementwise-add/float32/purego-reference/workers=4` | 100924 | 3.57 | 1086 | 37 |

SIMD configuration (`GOEXPERIMENT=simd`, registry-selected rows only; direct-invocation relu/matmul diagnostics are excluded per the T44.1 record §2):

| Benchmark | ns/op (median) | CV% | B/op | allocs/op |
|---|---:|---:|---:|---:|
| `BenchmarkCPUElementwise/archsimd-cpu/add/float32/contiguous/n=65536` | 82902 | 7.18 | 262480 | 12 |
| `BenchmarkCPUElementwise/archsimd-cpu/mul/float32/contiguous/n=65536` | 81006 | 4.46 | 262480 | 12 |
| `BenchmarkCPUWorkerScaling/elementwise-add/float32/archsimd-cpu/workers=1` | 75346 | 2.21 | 262480 | 12 |

† CV above the 20% gate: inconclusive row, retained as a warning (see the T44.4 record §3). Typed-path rows at ≥1024 elements allocate 752 B/op vs the 640 B/op baseline (+112 B, one alloc) at 64–74% lower latency; below 1024 elements the previous paths run unchanged (640 B/op restored).

T44.2 optimization deltas (focused before/after, same host/settings; full tables in the T44.2 record §7): Pure Go add n=65536 −73.3%, relu −67.5%, reduction-sum n=1048576 −81.7% with B/op 8,388,648 → 32, SIMD worker-scaling add −55.8%, OpenBLAS matmul-256 w1/t1 −18.4% with B/op 1,574,958 → 263,110. No comparable workload changed verdict against external frameworks (see the T44.1 record).

OpenBLAS local series (new in this revision; previously unpublished from this host): OpenBLAS 0.3.34 (`libopenblas.dll` SHA-256 `0486735c…`, zip SHA-256 `e9cb6134…`, verified against the GitHub release digest; library kept outside the repo, pointed to by `GOTORCH_OPENBLAS_LIBRARY`). Matmul-256: comparative default-policy row (1 Go worker, 12 effective BLAS threads) 597,039 ns/op (CV 5.16); `go-workers=1/blas-threads=1` 825,946 → 673,803 after T44.2; `go-workers=4/blas-threads=4` (effective 3) 677,146 → 396,806 (after-row CV 22.81, flagged). No OpenBLAS n=64 benchmark size exists (32/128/256 only), so matmul-64 OpenBLAS remains not run. The Linux CI `openblas-bench` job remains the native-library evidence on its own runner.

Real-model lanes (SmolLM2-135M pinned, 1 thread, clean session; details and gates in the T44.3/T44.4 records): Go full-forward TTFT 2,804.8 ms / step 3,018.5 ms vs PyTorch 91.6 / 93.1 ms; Go incremental-KV prefill 2,677.9 ms / decode 2,261.9 ms vs PyTorch 100.1 / 41.9 ms. Peak process RSS by one external sampler: Go 4.35–4.37 GB, PyTorch 1.77–1.87 GB (Go heap reported separately in the records, never compared with RSS). The GGUF incremental lane is unsupported on the pinned tied-embedding artifact (loader rejects it before assembly; see KNOWN_LIMITATIONS).

Flagged for the T44.6 decision: Pure Go matmul worker-scaling w4 reads +12.1% against the T44.1 session in both post-change sessions while the matmul path itself was not modified (recorded in the T44.4 record §3); it does not affect any headline row above.

## TASK_48 interim follow-up (2026-12-14, working tree, NOT clean-tree)

This section is an additive interim record for TASK_48 (`docs/internal/planning/TASK_48.md`). It is **not** a clean publishable baseline (T48.5/T44.4 clean-tree policy applies): measurements were taken on a dirty working tree after `4372b78`, external PyTorch/TF/Candle/Burn harnesses were not rerun, and PyTorch numbers below are the frozen T44.4 references. Evidence: `docs/internal/audit/TASK_48_BASELINE_T48.0.md`, `TASK_48_PERFORMANCE_T48.1.md`, `TASK_48_PERFORMANCE_T48.2.md`, `TASK_48_PERFORMANCE_T48.3.md`.

Selected Go-side before/after (same host, median, count=5 unless noted):

| Workload | T44.4 clean baseline | T48 interim (dirty tree) | PyTorch frozen reference (T44.4) | Status |
|---|---:|---:|---:|---|
| add f32 n=65536 SIMD (`BenchmarkCPUElementwise/archsimd-cpu`) | 75,346 ns/op, 1680 B/op, 32 allocs | 44,647 ns/op, 336 B/op, 11 allocs | 11,412 ns/op | improved vs GoTorch baseline; still behind PyTorch |
| relu f32 n=65536 SIMD (`BenchmarkCPUElementwiseUnary/archsimd-cpu`; T44.4 selected Pure Go) | 228,535 ns/op (Pure Go selected), 560 B/op, 15 allocs | 29,892 ns/op, 272 B/op, 8 allocs | 8,635 ns/op | improved vs GoTorch baseline; still behind PyTorch |
| matmul f32 256x256 OpenBLAS (`BenchmarkCPUComparativeMatMul/openblas-cpu`, gotorch_blas + OpenBLAS 0.3.34) | 673,803 ns/op, 1592 B/op, 38 allocs | 198,114 ns/op (179,840-242,533), 859 B/op, 39 allocs | 338,508 ns/op | improved vs GoTorch baseline; below PyTorch on this local run only, **not a clean-tree claim** |
| Pure Go matmul f32 256x256 | 6,731,000 ns/op (MatMulReference bench) | 9,462,780 ns/op median, 65,936 B/op, 19 allocs (ComparativeMatMul bench, different name) | 338,508 ns/op | not apple-to-apples; alloc down materially, time not claimed improved |
| SmolLM2 incremental decode (pinned, Go side) | 2,261.9 ms median | 2,581.2 ms median (1 set, dirty tree) | 41.9 ms | parity PASS (0.000000 diff, tokens `[7042 30 7042 314]`); no performance improvement claimed |

Correctness gates: `go test ./src/compute -count=1` PASS; SIMD/dispatch/coverage/compiler matrix tests PASS; SmolLM2 incremental-vs-full-forward parity PASS. No global "beats PyTorch/Burn/Candle" claim is made; T48.5 clean-tree rerun and full external harness rerun remain required before any final verdict.

## TASK_48 T48.5 KV decode clean re-qualification (2026-12-14, commit `19ef0ea`)

Additive clean-tree series for the SmolLM2 incremental-KV lane only (other T48.5 workloads remain open; see `TASK_48_KV_T48.5.md` audit and `tools/gotorch-benchmark/inputs-t48kv/` artifacts). Two independent sessions, order swapped, 1 thread (`GOMAXPROCS=1` Go / `--threads 1` PyTorch), all CVs ≤20%:

| Lane (decode step, median) | Session A | Session B | Verdict vs PyTorch |
|---|---:|---:|---|
| Go default build | 116,5 ms (CV 1,65%) | 117,2 ms (CV 0,64%) | 3,13× behind |
| Go SIMD build (best supported) | 66,2 ms (CV 0,97%) | 66,4 ms (CV 3,39%) | **1,78× behind — Partial** |
| PyTorch eager pinned | 37,16 ms (CV 2,35%) | 37,42 ms (CV 2,57%) | reference |

Prefill (5 tokens): Go SIMD 235,2 / 226,5 ms vs PyTorch 85,1 / 80,1 ms. All parity gates passed in every session (tokens `[7042 30 7042 314]`, KV-vs-full-forward diff ≤0,000029). Accuracy on identical inputs (max abs err vs sequential float64): Go SIMD kernel 6,10e-05 vs PyTorch SGEMM 2,70e-04 — Go output is more accurate than PyTorch's on this workload while remaining slower. Host note: sessions ran after stopping an unrelated process that had saturated all cores at owner authorization; total CPU during sessions sampled 5–14%. Native CI on this commit is pending (no push authorized).
