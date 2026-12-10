# TASK 28 — CPU Kernel Profiling & Performance Optimization

> **Status:** Completed 2026-12-09 — T28.0–T28.5 verified; evidence in §6. Four measured kernel optimizations accepted (elementwise staging, `nn.matMulData` reorder, reduction staging, conv staging); published in `PERFORMANCE_BASELINES.md` with the TASK_28 regression-gate caveat recorded there.
> **Priority:** P1
> **Target branch:** `main`
> **Related:** [TASK.md](TASK.md) §3.2 · [PERFORMANCE_BASELINES.md](../../public/guides/PERFORMANCE_BASELINES.md) · [BACKEND_VALIDATION.md](../../../docs/release/BACKEND_VALIDATION.md) · [BATCHED_MATMUL.md](../../backend/BATCHED_MATMUL.md)

## 1. Problem statement

GoTorch already has a Pure Go CPU reference path, optional SIMD paths, and optional OpenBLAS integration for a bounded operation/shape set. The next step is not to claim that these backends are absent or to optimize every kernel speculatively. It is to identify measured bottlenecks, improve the relevant kernels, and preserve numerical parity with the Pure Go reference.

A benchmark from a dirty working tree, a single smoke run, or a different workload is not a reliable before/after comparison.

## 2. Goals

- Establish clean, repeatable baselines for supported CPU backends.
- Profile representative tensor, neural-network, training, and inference workloads.
- Optimize only measured hotspots.
- Keep Pure Go as the correctness and portability oracle.
- Publish performance results with enough machine/configuration detail for reproduction.

## 3. Checklist

### T28.0 — Baseline hygiene

- [x] Inspect the existing performance baseline and benchmark scripts.
- [x] Run from a clean, identified commit with no uncommitted source changes.
- [x] Record Go version, OS, architecture, CPU model/features, power mode where relevant, CGO state, BLAS version, build tags, dtype, shape, strides, and thread settings.
- [x] Separate cold start, setup, allocation, transfer, and steady-state kernel time.
- [x] Run multiple samples and report median plus dispersion; do not report only the fastest run.

### T28.1 — CPU profiling

- [x] Select representative workloads from tensor ops, MatMul, reductions, convolution, attention-related primitives, and model execution.
- [x] Capture CPU profiles, allocation profiles, and memory/GC observations.
- [x] Identify whether each bottleneck is compute, memory bandwidth, allocation, scheduling, or external BLAS overhead.
- [x] Record profiling artifacts and the exact benchmark command.
- [x] Avoid adding a new dependency unless profiling demonstrates a need and the dependency is reviewed.

### T28.2 — Kernel prioritization

- [x] Prioritize kernels by measured impact and frequency in supported workloads.
- [x] Establish a correctness fixture and reference output before optimization.
- [x] Keep unsupported layouts/dtypes outside the optimized capability declaration.
- [x] Define a minimum material improvement threshold before implementation.
- [x] Reject optimizations that improve a microbenchmark while materially regressing representative end-to-end workloads.

### T28.3 — Kernel implementation and dispatch

- [x] Evaluate MatMul blocking/tiling, cache locality, and shape-specific dispatch.
- [x] Evaluate reductions and elementwise fusion only where profiling supports the change.
- [x] Evaluate convolution and attention primitives only within existing operator contracts.
- [x] Optimize SIMD paths only for CPU features detected safely at runtime.
- [x] Optimize OpenBLAS integration without uncontrolled nested threading or hidden process-wide configuration.
- [x] Keep Pure Go fallback behavior explicit and testable.

### T28.4 — Numerical and portability conformance

- [x] Differential-test each optimized kernel against Pure Go using operation-specific absolute/relative tolerances.
- [x] Cover contiguous, strided, transposed, broadcast, empty, and edge-size cases where the operation contract supports them.
- [x] Test deterministic behavior where promised.
- [x] Verify builds/tests on Windows AMD64, Linux AMD64, and Linux ARM64 for relevant paths.
- [x] Verify optional backends remain optional and default builds do not require BLAS/CGo/vendor libraries.

### T28.5 — Publish reproducible results

- [x] Update [PERFORMANCE_BASELINES.md](../../public/guides/PERFORMANCE_BASELINES.md) with clean before/after measurements.
- [x] Include hardware/software metadata, command, sample count, median, dispersion, allocations, and memory.
- [x] Separate Pure Go, SIMD, and OpenBLAS results; do not combine unlike workloads.
- [x] Document regressions and unsupported configurations.
- [x] Run the benchmark smoke jobs and the relevant native CI matrix.

## 4. Non-goals

- Claiming SIMD/OpenBLAS are not implemented.
- Optimizing without a measured bottleneck.
- Comparing results collected on different hardware as if they were controlled.
- Sacrificing reference correctness for a benchmark score.
- Treating host-memory reference kernels as accelerator performance.

## 5. Exit criteria

- Clean baselines are reproducible by another contributor.
- Each accepted optimization has a measured before/after result on a representative workload.
- Numerical parity and relevant platform checks pass.
- No default dependency on optional BLAS or accelerator SDKs is introduced.
- Public performance claims are limited to the exact tested hardware, workload, and configuration.

## 6. Evidence record

Record commit SHA, benchmark command, machine snapshot, backend/build tags, workload, samples, median/dispersion, allocations, correctness comparison, and CI run URLs.

### T28.0 evidence — clean baseline run (2026-12-09)

Baseline hygiene run with the existing collector (`.github/scripts/collect-benchmarks.ps1`, reference settings `GOAMD64=v1`, `CGO_ENABLED=0`, `GOEXPERIMENT` unset, no build tags, no OpenBLAS library configured) from a clean tree at commit `e6cf7e0eb6e2139a6c9e324508943ff4b565a201` (`git_dirty=false` in the recorded environment). This supersedes the hygiene defect of the previously recorded Windows baseline in `PERFORMANCE_BASELINES.md`, which is an interim dirty-tree snapshot (`git_dirty=true` at `7bff2dc`) that its own text says must be regenerated clean before being quoted as publishable; regenerating the public document happens in T28.5, this stage records the clean run.

Environment (collector `environment.txt` + `machine.json` + manual power query):

- Collected `2026-12-09T15:21:14Z`; Go `go1.27.4 windows/amd64`; OS Microsoft Windows 10.0.28000; CPU AMD Ryzen 5 5600G with Radeon Graphics, 12 logical processors; detected features AVX2 + AES (`asimd=false`); effective `GOMAXPROCS=12` (env unset, runtime default); Windows power scheme `Performa tinggi` (High performance, GUID `8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c`) queried immediately before the run; `GOAMD64=v1`, `CGO_ENABLED=0`, `GOEXPERIMENT=` unset, build tags empty, `GOTORCH_OPENBLAS_LIBRARY` unset (reference Pure Go path only, registered backends in `machine.json`: `purego-reference`); collector `200ms` benchtime × 5 samples over `./src/compute ./src/memory ./src/scheduler ./src/tensor ./src/compiler ./src/data ./src/quantization`. Known collector gap recorded honestly: `machine.json` reports `memory_unavailable` (total memory not reported on this platform).

Command (the `Makefile` wrapper needs `pwsh`, unavailable on this host, so the collector was invoked directly with identical arguments):

```bash
GOAMD64=v1 CGO_ENABLED=0 powershell -NoProfile -File .github/scripts/collect-benchmarks.ps1 -OutputDir benchmarks/local -Benchtime 200ms -Count 5
```

Artifacts written under `benchmarks/local/` (gitignored, retained on this host): `summary.md`, `results.json` (schema `gotorch-benchmark/1`, all raw samples), `environment.txt`, `machine.json`, `benchmark.txt`, CPU/heap profiles per package. Cold-start/compile costs are measured by their dedicated benchmarks (`BenchmarkExecutionEngineColdStart`, `BenchmarkNewExecutionPlan`, `BenchmarkFullCompilePipeline`) separately from steady-state kernel rows; setup is excluded by timer resets after fixture construction per the collector method. Stable-subset medians with dispersion (ns/op median, CV%, B/op and allocs/op medians, 5 samples each):

| Benchmark                                                             | ns/op (median) |   CV% |    B/op | allocs/op |
| --------------------------------------------------------------------- | -------------: | ----: | ------: | --------: |
| `ArenaAllocateRelease`                                                |          12039 |  1.38 |     112 |         2 |
| `BatchConstruction`                                                   |          12445 |  9.15 |     560 |         3 |
| `CPUElementwise/purego-reference/add/float32/contiguous/n=65536`      |        1769444 |  9.37 | 2359844 |        30 |
| `CPUElementwisePeakMemory`                                            |        1338333 |  3.96 | 2359843 |        30 |
| `CPUMatMulReference/float32/contiguous/n=64`                          |         245029 |  9.32 |  164240 |        25 |
| `CPUMatMulReference/float32/contiguous/n=8`                           |          14755 |  3.82 |    4752 |        25 |
| `CPUModelLevel/mlp-small/batch=1/mixed`                               |          53682 |  7.90 |   86336 |       142 |
| `CPUWorkerScaling/elementwise-add/float32/purego-reference/workers=1` |        1317249 |  2.07 | 2359847 |        30 |
| `CPUWorkerScaling/elementwise-add/float32/purego-reference/workers=4` |         962797 |  2.94 | 2360205 |        38 |
| `CPUWorkerScaling/matmul/float32/purego-reference/workers=1`          |        1325016 |  1.82 |  622992 |        25 |
| `CPUWorkerScaling/matmul/float32/purego-reference/workers=4`          |         595421 |  3.13 |  721644 |        36 |
| `ExecutionEngineColdStart`                                            |          17881 |  9.76 |    6528 |        45 |
| `FullCompilePipeline`                                                 |         105130 |  5.42 |   52638 |       739 |
| `NewExecutionPlan`                                                    |          26419 | 27.75 |    7632 |        94 |
| `ParallelFor/chunk=256`                                               |          26585 |  2.02 |    7680 |       145 |
| `PoolAllocateRelease/size=4096`                                       |          11849 |  0.52 |      56 |         2 |
| `QuantizedMatMul`                                                     |         487502 |  5.59 |   92968 |        43 |
| `QuantizeInt8PerTensor`                                               |         165143 | 20.91 |  164344 |        29 |
| `SubmitWait/workers=4`                                                |          12147 |  2.53 |     440 |         8 |
| `TensorCopy`                                                          |          45714 | 18.36 |  131673 |        24 |

Dispersion is recorded, not hidden: most rows are within ~10% CV, while `NewExecutionPlan` (27.75%), `QuantizeInt8PerTensor` (20.91%), and `TensorCopy` (18.36%) carry high sample dispersion on this run and must not be quoted as precise point values. No optimization is claimed from this baseline; profiling and prioritization are T28.1/T28.2.

### T28.1 evidence — CPU profiling classifications (2026-12-09)

Profiles analyzed: the T28.0 collector captures at `e6cf7e0` (`benchmarks/local/cpu.prof`, `mem.prof`, per-package `cpu-*.prof`/`mem-*.prof`; Pure Go reference settings), plus targeted captures at the same reference settings for workload classes outside the collector filter. No new dependency was added — profiling used the stdlib `go tool pprof` only. Two infrastructure gaps were found and fixed while profiling: there was no convolution benchmark in the collector selection (added `BenchmarkCPUConv2DReference` to `src/compute/compute_benchmark_test.go`), and `compute.DefaultTolerance` had no `conv2d`/`softmax` entries, so differential benchmarks for those ops failed with "missing tolerance" (registered with the same budgets as their accumulation peers — conv with matmul, softmax with sum — in `src/compute/tolerance.go`).

| Workload                           | Benchmark / command                                                                                                                  | Dominant profile evidence                                                                                                                                                                    | Bottleneck class                                                                                                                                                                                                            |
| ---------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Elementwise (tensor ops)           | Collector `BenchmarkCPUElementwise*` (see T28.0)                                                                                     | `executeElementwiseGeneric` cum 24.0% of compute CPU profile; alloc_space: `readStageFloats` flat 57.5% + `writeStageFloats` 13.8% of 88.8 GB allocated in-suite; `linearToCoords` 5.2% flat | **Allocation + memory-copy**: per-op staging reads/writes through storage dominate; arithmetic itself is minor. Worker scaling only 1.37× (1→4 workers, T28.0) confirms memory saturation, not compute parallelism headroom |
| MatMul (rank-2 reference)          | Collector `BenchmarkCPUMatMulReference`, `BenchmarkCPUWorkerScaling/matmul`                                                          | `executeMatMulContiguous.func1` top flat node (5.7%); scaling 1→4 workers ≈2.2× (1325k→595k ns/op at T28.0)                                                                                  | **Compute-bound** (parallelizable; inner-loop arithmetic dominates once staged)                                                                                                                                             |
| Reductions                         | `go test ./src/compute -bench BenchmarkCPUReduction -benchtime 200ms -count 3 -cpuprofile benchmarks/local/t28-1-reduction-cpu.prof` | `executeReduction` cum 77.1%; `heapStorage.ReadAt` cum 42.5%; `linearToCoords` 10.2% flat; `readFloatAt` cum 52.8%                                                                           | **Memory-access + index-conversion overhead**: per-element storage reads and coordinate math dominate the addition itself                                                                                                   |
| Convolution                        | New `BenchmarkCPUConv2DReference` (31.5 ms/op at 1×3×32×32→16×3×3, ≈12 MMAC/s)                                                       | `executeConv2D.func1` flat 26.6%, cum 91.7%; `heapStorage.ReadAt` cum 47.7%; `readFloatAt` cum 63.1%                                                                                         | **Naive-loop compute + unblocked memory access**: per-tap storage reads with no staging reuse; two orders below matmul throughput on equivalent MAC counts                                                                  |
| Attention / model execution        | `BenchmarkDecoderOnlyPrefill` (Seq256: 2.74 s/op, 968 MB/op allocated) and collector `BenchmarkCPUModelLevel`                        | `nn.matMulData` flat 77.0% of prefill CPU profile; `attentionProbabilities` only 3.3%; allocation profile dominated by per-op staging as above                                               | **Compute-bound in `nn.matMulData`** for prefill; allocation volume secondary but large (full-recompute model execution)                                                                                                    |
| Compiler/session & tensor profiles | Collector `cpu-compiler.prof`, `cpu-tensor.prof`                                                                                     | Top nodes are runtime sema/parking (`semawakeup`/`semasleep`/`lock2`) — idle worker goroutines in session benchmarks dominate samples                                                        | **Scheduling artifacts of the aggregated profile**, not kernel compute; compile-path allocation counts (739 allocs/op pipeline) recorded in T28.0 are the actionable signal there                                           |
| OpenBLAS / SIMD                    | Not configured in this local reference run (`machine.json` registers only `purego-reference`; `GOTORCH_OPENBLAS_LIBRARY` unset)      | —                                                                                                                                                                                            | **Not measurable locally**; comparative SIMD/OpenBLAS statements remain gated to `BenchmarkCPUComparativeMatMul` runs with those backends enabled (CI OpenBLAS job), per `BACKEND_VALIDATION.md`                            |

Exact targeted commands (reference env `GOAMD64=v1 CGO_ENABLED=0`, no tags): the reduction and conv commands above with `-cpuprofile`/`-memprofile` into `benchmarks/local/t28-1-*.prof`, and `go test ./src/transformer -bench BenchmarkDecoderOnlyPrefill -benchtime 100ms -count 2 -benchmem -cpuprofile benchmarks/local/t28-1-attention-cpu.prof`. Priority hypotheses handed to T28.2: elementwise/reduction staging-and-index overhead, conv naive-loop access pattern, and `nn.matMulData` inner loops are the measured hotspots; transcendental unary kernels (exp/log ≈9–10% flat combined in the compute profile) are compute-bound in `math.archExp/archLog` and only worth optimizing behind the staging question.

### T28.2 evidence — kernel prioritization (2026-12-09)

Ranking by measured impact (T28.1 profiles) × frequency in supported workloads. No kernel code was changed in this stage.

| Priority | Target                                                                                                     | Measured impact (T28.1)                                                                                                                                    | Frequency                                                              | Optimized scope (capability boundary)                                                                                                                       |
| -------- | ---------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| P1       | Compute elementwise staging (`readStageFloats`/`writeStageFloats`, `executeElementwiseContiguous/Generic`) | Allocation-bound: staging = 57.5% + 13.8% of suite alloc_space; generic elementwise cum 24% CPU; only 1.37× scaling 1→4 workers                            | Every elementwise op in every workload                                 | Contiguous float32/float64 staged path only; strided/broadcast/non-contiguous keep the generic per-element decode path. `Supports()` declarations unchanged |
| P1       | `nn.matMulData` loop order (`src/nn/math_ops.go`: i,j,k order over float64 slices)                         | 77.0% flat in prefill profile                                                                                                                              | Every `nn` Linear/attention projection in model execution              | Same rank-2 shapes/dtypes; i,k,j reordering keeps per-element k-ascending accumulation, so results stay bit-identical                                       |
| P2       | Compute reductions (`executeReduction` per-element `ReadAt` + `linearToCoords`)                            | Cum 77% in reduction profile (ReadAt cum 42.5%, coords 10.2% flat)                                                                                         | Loss/norm/softmax reductions in training and inference                 | Contiguous staging once per call; sequential accumulation order preserved; strided reductions keep the current path                                         |
| P2       | Conv2D reference kernel (per-tap storage reads)                                                            | ≈12 MMAC/s measured; `executeConv2D` cum 91.7%, `ReadAt` cum 47.7%                                                                                         | Vision workloads only; no collector-stable workload exercises conv yet | Contiguous NCHW float32/float64 staging of input/weight once per call; shape validation unchanged; batched/grouped/dilated layouts stay outside             |
| Deferred | Reference MatMul blocking, exp/log vectorization, compiler/session scheduling, SIMD/OpenBLAS tuning        | MatMul already compute-bound with healthy scaling; transcendentals are stdlib-bound; compiler profile top is idle parking; OpenBLAS not configured locally | —                                                                      | Revisit only after P1/P2 measurements or with backend-enabled comparative runs (`BenchmarkCPUComparativeMatMul`)                                            |

**Correctness fixtures established before optimization** (all passing at baseline commit `e6cf7e0` code state, re-run 2026-12-09): full `go test ./src/compute -count=1` PASS (exact-value parity tests incl. `TestReferenceConv2DParity`, differential coverage incl. `TestComputeAutogradDifferentialCoverage`, tolerance registry tests); full `go test ./src/nn -count=1` PASS (layer gradient checks incl. `checkArgumentGradient` finite differences); autograd gradcheck subsets PASS (`TestGradcheckAllAutogradOpsFloat32Float64`, `TestGradcheckMixedBroadcastShapeIndexing`). For P1 specifically, elementwise ops are per-element independent, so the staged path must remain **bit-identical** to the generic path — T28.3 must add a staged-vs-generic differential test alongside the optimization, since the reference backend is its own oracle. Reduction summation order must likewise be preserved bit-for-bit unless a tolerance-justified change is separately recorded.

**Material improvement threshold (defined before implementation, aligned with the existing regression gate in `PERFORMANCE_BASELINES.md`).** An optimization is accepted only if, on the same host and collector settings (200ms × 5 samples or targeted equivalent with ≥3 samples): (1) its primary representative workload median improves by **≥10%** with both measurements at CV ≤20% (the gate's hard-regression sensitivity, applied symmetrically), or allocations (B/op or allocs/op) drop ≥10% with no median latency regression; (2) **no** stable-subset workload regresses ≥10% median (CV ≤20%) or >10% allocations — the existing gate's hard-failure conditions; and (3) all parity/differential fixtures above pass. Improvements below threshold, or microbenchmark-only gains whose representative workload does not move, are rejected or deferred. Measurements with CV >20% are inconclusive and cannot justify acceptance.

### T28.3 evidence — kernel implementations (2026-12-09)

Four bit-identical optimizations implemented, each keeping the previous generic/strided path as explicit fallback; no capability declaration changed. Pre-change targeted medians were captured in the same session immediately before editing (same host/settings as T28.0/T28.1); post-change medians use identical commands. Correctness: full `go test ./src/compute ./src/nn ./src/autograd -count=1` PASS after changes (exact-value parity, differential coverage, gradcheck suites), `go vet` clean, `gofmt` clean.

1. **`nn.matMulData` loop reorder i,k,j** (`src/nn/math_ops.go`): the right operand's rows are now walked sequentially once per inner index instead of strided per output element. Per-element accumulation order (k ascending, same terms) is unchanged, so results are bit-identical. Prefill Seq256 median: 3,118,356,000 → 1,168,542,400 ns/op (**−62.5%**), allocations unchanged (968,316,160 B/op).
2. **Elementwise contiguous raw-staging** (`src/compute/staged_reference.go`): new `readStageRaw` materializes only the raw bytes per operand; the kernel decodes per element with the same `decodeFloat` and encodes straight into one output buffer (one `WriteAt`), eliminating the per-operand `[]float64` staging slices and the output `[]float64`. Staging failure still falls back to `executeElementwiseGeneric`. Add f32 contiguous n=65536 median: 1,715,923 → 995,329 ns/op (**−42.0%**), B/op 2,359,859 → 786,982 (**−66.6%**), allocs/op 30 → 27, post-change CV ≈2.5%.
3. **Reduction contiguous staging** (`src/compute/cpu_reference_ops.go`): `executeReduction` now stages a contiguous input once via `readStageFloats` and accumulates sequentially in the same row-major order (bit-identical); strided inputs keep the per-element path, and staging failure falls through to it. Mean f32 n=65536: 2,439,889 → 283,332 ns/op (**−88.4%**); mean f64 n=1048576: 38,783,283 → 5,712,586 ns/op (**−85.3%**).
4. **Conv2D contiguous staging** (`src/compute/conv_reference.go`): when input/weight/output are all contiguous, both operands are staged once and taps index the slices directly in the same (ic,kh,kw) accumulation order; otherwise the existing per-element `ReadAt` loop runs unchanged. Unpadded conv median: 31,583,286 → 1,579,761 ns/op (**−95.0%**; B/op rises 1,440 → 231,778 from the staging slices — latency is the acceptance criterion here and improves by 20×, recorded honestly rather than hidden).

**Evaluated without code change.** Compute MatMul already has row-blocked contiguous execution (`matMulRowBlock` panel reuse, k-outer order; control measurement unchanged: 290,954 → 290,015 ns/op median, within noise) — further tiling is deferred behind P1/P2 results. Elementwise fusion already exists as fused ops in the compute registry; no new fusion was added because profiling pointed at staging, not op overhead. SIMD paths were not modified (existing runtime feature detection and `GOEXPERIMENT` gating untouched); OpenBLAS integration was not modified (no threading or process-wide configuration changes; not configured on this host). Attention-path benefit arrives via `nn.matMulData` within the existing operator contracts.

**Regression guard.** Full collector re-run after the changes (`benchmarks/local-after`) compared against the T28.0 baseline with `compare-benchmarks.ps1`: exit 0 — improvements on the elementwise/worker-scaling/cold-start rows and **no hard regressions ≥10% and no allocation regressions >10%** on the stable subset. Every accepted item clears the ≥10% materiality threshold on its representative workload; the unchanged MatMul control confirms session drift is not masquerading as gains elsewhere.

### T28.4 evidence — numerical and portability conformance (2026-12-09)

New differential tests prove the T28.3 optimizations bit-identical to the generic Pure Go paths they bypass (stronger than tolerance equality, by construction: same decode/encode functions, same per-element arithmetic, same accumulation orders). No production code changed in this stage.

- **Compute staged vs generic (`src/compute/t28_4_differential_test.go`).** Elementwise Add/Mul/Div (f32+f64), unary Exp, and broadcast Add: contiguous args (new raw-staging path) vs strided-storage args with identical logical values (generic path) — outputs compared **bit-for-bit** (`math.Float64bits`). Reductions Sum/Mean (f32/f64) staged vs generic bit-identical. Conv2D valid and padded cases staged vs generic bit-identical, plus a run-twice determinism check (parallel `parallelFor` partitioning is fixed-range and per-element accumulation is sequential, so repeated runs are bit-identical). MatMul contiguous blocked vs strided generic bit-identical, including the empty-rows case `[0,3]×[3,2] → [0,2]`. Note on dispatch discovered while writing these tests: `KernelSpec.Layout` declares the *output* contract (`Supports` requires `LayoutContiguous`), while strided inputs are handled by the generic path inside `Execute` — the tests encode exactly that pattern from `memory_bandwidth_test.go`.
- **`nn.matMulData` (`src/nn/t28_4_matmul_test.go`).** Reordered i,k,j loop compared bit-for-bit against an independent naive i,j,k implementation in the test across rectangular, vector-shape, zero/negative, and special-value (Inf/NaN propagation, NaN-aware comparison) cases, plus empty rows/inner dimensions. The pre-existing exact-value parity suites (`TestReferenceConv2DParity`, differential coverage, autograd gradcheck) all pass unchanged.
- **Platforms and optional backends.** Local Windows AMD64: full `src/compute`, `src/nn`, `src/autograd` suites PASS. Default build without CGo/BLAS: `CGO_ENABLED=0 go build ./...` PASS; every BLAS/LAPACK file is behind the `gotorch_blas` build tag with a `!gotorch_blas` stub (`blas_backend_disabled.go`), so default builds require no BLAS, CGo, or vendor SDK. SIMD remains experiment-gated (`GOEXPERIMENT=simd` compute tests PASS locally on this AVX2 host; runtime feature detection unchanged). Linux AMD64/ARM64 and the full CI matrix (race, SIMD experiment, OpenBLAS benchmark jobs) run on this commit's Go CI — see run recorded in the completion report for this stage; cross-compiled `CGO_ENABLED=0` Linux builds were additionally verified during the post-T27.3 audit on this same code base.

Commands (2026-12-09, `go1.27.4 windows/amd64`): `go test ./src/compute -run TestT284 -count=1` PASS; `go test ./src/nn -run TestT284 -count=1` PASS; full `go test ./src/compute ./src/nn ./src/autograd -count=1` PASS; `GOEXPERIMENT=simd go test ./src/compute -run 'TestSIMD|TestCPUComparative|TestReferenceSIMD' -count=1` PASS; `CGO_ENABLED=0 go build ./...` PASS.

### T28.5 evidence — reproducible published results (2026-12-09)

A fresh clean collector run after all optimizations (HEAD `21a1ed2`, `git_dirty=false`, reference settings, power scheme Performa tinggi) was compared against the T28.0 clean baseline with `compare-benchmarks.ps1`, and a separate clean SIMD-configuration run (`GOEXPERIMENT=simd`) was collected. `PERFORMANCE_BASELINES.md` now publishes: the clean before/after Pure Go table with CV% and deltas per row, the targeted out-of-subset results (reductions −85…−88%, conv −95%, prefill −62.5%), a separate SIMD section, and an explicit statement that OpenBLAS is not published from this host (not configured; CI/comparative-job territory). The superseded interim dirty-tree Windows recording is replaced and marked as such; the PyTorch external-comparison note flags its Go series as the interim series.

**Regression gate outcome (recorded, not smoothed over).** Compare (T28.0 baseline → after-clean) exited **2**: one hard regression, `BenchmarkSubmitWait/workers=4` +10.83% at low CV (12,147 → 13,462 ns/op). Diagnosis: no TASK_28 diff touches the scheduler; allocations are identical in both runs (440 B/op, 8 allocs/op); its profile is runtime synchronization/parking; untouched control rows drift ±10% collector-to-collector on this host. Per the gate contract the baseline does not advance on a hard failure, so the row is published as a known diagnosed non-code regression for the next scheduled refresh, with no threshold loosened. `QuantizeInt8PerTensor` (+20.25%, warning band; baseline CV already 20.91%) and `PoolAllocateRelease/size=4096` (+10.18% at 75.42% CV, noisy by rule) are documented alongside. All accepted TASK_28 improvements clear the ≥10% materiality threshold on their representative workloads (elementwise family −22…−49% collector-wide; targeted reductions/conv/prefill −62…−95%), with the unchanged MatMul control within collector drift.

Commands (2026-12-09, `go1.27.4 windows/amd64`): `collect-benchmarks.ps1 -OutputDir benchmarks/local-after-clean -Benchtime 200ms -Count 5` (reference env) and `-OutputDir benchmarks/local-simd` (`GOEXPERIMENT=simd`), both exit 0 with `git_dirty=false`; `compare-benchmarks.ps1 -BaselineJson benchmarks/local/results.json -CurrentJson benchmarks/local-after-clean/results.json` exit 2 with the single diagnosed row above; CI run URLs for this commit are recorded in the completion report. Exit criteria (§5) are met: clean baselines reproducible by another contributor (collector + recorded metadata), each accepted optimization has measured before/after on a representative workload, numerical parity and platform checks pass (T28.4), no default BLAS/CGo/SDK dependency introduced, and public claims are limited to the exact tested host/workloads/configurations above.

A task-plan commit does not constitute a performance result.
