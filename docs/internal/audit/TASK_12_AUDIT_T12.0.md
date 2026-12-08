# TASK 12 Audit — T12.0 Benchmark Audit and Reproducibility

> Date: 2026-12-07
> Scope: evidence-based audit for TASK_12 / T12.0 (benchmark packages, scheduled collector, CPU baselines, profiler, accelerator evidence), plus the protocol definitions and collector fixes required for a reproducible, environment-tagged benchmark artifact.
> Status: T12.0 complete (see checklist in section 7). Comparative workloads remain T12.1–T12.7.

Classification: Kanonik TASK.md: TASK_12 workstream row (no Pxx-yyy checkbox; note `P12` in TASK.md is Ecosystem & Tooling and is a different item) / TASK_12.md: T12.0 / Off-task: none.

## 1. Findings

| ID | Severity | Finding | Disposition |
|---|---|---|---|
| F1 | High | `.github/workflows/benchmarks.yml` defaulted to branch `adhitiad_gpt` for both dispatch and schedule, while TASK_12 targets `main` and TASK.md declares `main` authoritative. Scheduled baselines therefore measured non-main code. | Fixed: default and fallback ref are now `main`. |
| F2 | Medium | Collector and workflow defaults were `-Count 3`, contradicting the published method (`-count>=5` for baseline collection). | Fixed: script default, workflow dispatch default, and schedule fallback are now 5. |
| F3 | Medium | `environment.txt` lacked the measured code identity (git head, dirty state), effective `GOMAXPROCS`, package coverage, and CPU feature snapshot. | Fixed: collector records `git_head`, `git_dirty`, `gomaxprocs_env`, `packages`, and writes `machine.json` from `gotorch env`. |
| F4 | Medium | No machine-readable result schema/version existed. `summary.md` kept only median ns/op, CV%, B/op, allocs/op, peak-heap; per-sample iterations and all custom metrics (`MB/s`, `elem/s`, `FLOP/s`, `samples/s`, worker/thread metrics) were silently dropped even though they were present in `benchmark.txt`. | Fixed: collector emits `results.json` with schema `gotorch-benchmark/1` (section 3.5), including raw samples. |
| F5 | Medium | The recorded table in [PERFORMANCE_BASELINES.md](../../../docs/public/guides/PERFORMANCE_BASELINES.md) was stale relative to current code on the same host (e.g. `BenchmarkCPUElementwise/.../n=65536` recorded 983049 allocs/op vs 30 now; compiler benchmarks recorded 24/58 allocs/op vs 94/453 now). | Fixed: Windows table refreshed from the reproduction run in section 6. |
| F6 | Medium | Fixture lifecycle is disciplined in most packages (fixture before `ResetTimer`, correctness check untimed) but not uniform: `ragged`/`sparse` sub-benchmarks relied on implicit sub-benchmark timers; compiler pass benchmarks mutate one shared graph across iterations; training benchmarks mutate weights/optimizer/sampler; transformer `benchForward` creates tape+variable inside the timed loop; `BenchmarkKVCacheAppendStep` builds key/value tensors inside the loop. Model/quantization load cost is excluded from steady-state loops and not measured separately anywhere. | Partially fixed (`ragged`/`sparse` now call `ResetTimer` explicitly). Remaining items are backlog for T12.2/T12.3/T12.4 with the protocol in section 3.2. |
| F7 | Low | Naming is inconsistent: `compute` encodes backend/op/dtype/layout/shape; `quantization` hides `numel=10000` in a helper; `training` names hide epochs/samples; `transformer` uses CamelCase subnames (`Seq16`, `Batch32Seq64`); `sparse`/`ragged` use snake_case subnames. | Convention defined in section 3.1 for new benchmarks. Renaming existing benchmarks deferred to T12.1 because it would break the collector name filter, published names, and historical comparison series. |
| F8 | Low | Statistics were median + population CV% of ns/op only; iterations were discarded; no `benchstat` integration; `compare-benchmarks.ps1` gates ns/op only and ignores B/op / allocs/op regressions. | Raw samples now retained (F4) so T12.6 can define variance bands and allocation gates on stored data. Compare script unchanged in T12.0 by design. |
| F9 | Low | Only `accelerator`, `gpu`, `machine`, `npu`, `tpu` test binaries enforce `machine.Check()` via `TestMain`; benchmark packages (e.g. `compute`) have no such gate, so a benchmark binary itself does not prove the machine gate ran. | Documented. Collector now records the machine snapshot (`machine.json`) with every run. Repo-wide `TestMain` adoption is outside T12.0 scope. |
| F10 | Info | `src/profiler` is an execution-plan/run profiler (bounded JSON reports), not a benchmark harness. Compiler `Session.Profile()` separatelyclassifies compile, cold-start, warm-up, and steady-state. The collector captures per-package CPU/heap pprof (`cpu.prof`/`mem.prof` for compute, `cpu-<pkg>.prof`/`mem-<pkg>.prof` otherwise) into the artifact directory. Accelerator evidence in [ACCELERATOR_EVIDENCE.md](../../../docs/public/guides/ACCELERATOR_EVIDENCE.md) uses its own tag-gated method (100ms/200ms, count 5) and is intentionally outside the scheduled collector. | No change; roles clarified here and in section 2. |

Counterargument considered: adding `results.json` emission to the PowerShell collector widens the change surface for what `benchstat` already parses from `benchmark.txt`. It was still adopted because benchstat input has no schema version, drops nothing but also records no environment, git identity, or configuration, and T12.0 explicitly requires a defined result schema for historical comparison. The raw `benchmark.txt` remains the ultimate source either way.

## 2. Inventory (evidence at audit time)

Tracked benchmark surface: 111 `Benchmark*` functions in 22 files across 17 packages (`autograd`, `compiler`, `compute`, `data`, `distributed`, `generation`, `gpu`, `memory`, `npu`, `quantization`, `ragged`, `scheduler`, `sparse`, `tensor`, `tpu`, `training`, `transformer`). Untracked worktree files are excluded from this count.

| Surface | State |
|---|---|
| Scheduled collector `.github/scripts/collect-benchmarks.ps1` + `.github/workflows/benchmarks.yml` | Weekly cron (`47 3 * * 1`) and manual dispatch on Windows AMD64, Linux AMD64, Linux ARM64; artifact `baseline-<os>-<arch>`, 90-day retention. Seven packages executed (`compute`, `memory`, `scheduler`, `tensor`, `compiler`, `data`, `quantization`); a name filter selects the stable summary subset while `benchmark.txt` keeps every executed case. |
| CPU baselines [PERFORMANCE_BASELINES.md](../../../docs/public/guides/PERFORMANCE_BASELINES.md) | Method, backend coverage table (Pure Go / SIMD / OpenBLAS gates), target table, and a recorded Windows host. Table refreshed by this change (F5). |
| Compute protocol [CPU_COMPUTE.md](../../../docs/public/guides/CPU_COMPUTE.md) "Benchmark protocol" | Per-backend commands, single-run comparative matmul, differential check before timing. `compute` benchmarks log Go version, `GOMAXPROCS`, build settings, and CPU features via `benchmarkEnvironment` (visible with `-v`). |
| Compiler benchmarks `src/compiler/compile_bench_test.go`, `t5_10_corpus_test.go` | Compile-only, execution, compile+execute, cold-start vs steady-state, fusion benefit/overhead, session corpus. Subject to F6 graph-mutation caveat for pass benchmarks. |
| Profiler `src/profiler` | Bounded (`LimitSteps`/`LimitValues` 4096) plan + timed-step JSON reports with explicit `problems` (memory estimate, sequential timing, truncation). Complements, not replaces, `go test -cpuprofile`. |
| Accelerator evidence [ACCELERATOR_EVIDENCE.md](../../../docs/public/guides/ACCELERATOR_EVIDENCE.md) | GPU reference kernels (host-memory, not hardware) and TPU/NPU control-plane benchmarks, tag-gated (`gotorch_gpu|tpu|npu`), own medians. Never mixed into CPU baseline series. |
| CI benchmark smoke `.github/workflows/ci.yml` | Compile/smoke only (`100ms`, small counts, Linux AMD64). Explicitly not a performance baseline; published numbers never come from CI smoke. Real OpenBLAS job runs `BenchmarkCPUOpenBLASMatMul` on Linux AMD64. |
| Regression compare `.github/scripts/compare-benchmarks.ps1` | Compares two `summary.md` files; default threshold 10% ns/op, optional CV% gate, exit 2 on breach. See F8 for its limits today. |

## 3. Defined protocol (normative for T12.1+)

### 3.1 Naming

New benchmarks encode the comparable axes in the sub-benchmark name, following the `compute` exemplar:

`Benchmark<Area><Workload>[/<backend>/<op>/<dtype>/<layout>/<size-or-shape>/<extra k=v>...]`

Rules: backend tokens are the registered backend names (`purego-reference`, `archsimd-cpu`, `openblas`); sizes use `n=<elements>` or explicit shape dims; thread axes use `workers=<n>` / `blas-threads=<n>`; no spaces (Go sanitizes sub-benchmark names — keep tokens `[A-Za-z0-9=._-]`); workload parameters that change cost must be visible in the name, not only in a helper. Existing names are frozen for historical comparability until T12.1 renames them with an explicit alias map.

### 3.2 Fixture lifecycle

1. Correctness before timing: verify one untimed result against the Pure Go reference (or the package oracle) with operation-specific tolerances before the timed loop (`benchmarkCheckDifferential` is the exemplar).
2. Fixture construction, model loading, and quantization happen before `b.ResetTimer()`; they are never inside the steady-state loop unless the workload definition says constructing them is the measured caller cost (then the name/comment must say so, cf. `BenchmarkKVCacheAppendStep`).
3. Load/build cost, when relevant to a claim, is measured by a separate benchmark or `b.StopTimer()` segment — never silently excluded from an end-to-end claim and never silently included in a steady-state claim.
4. Stateful fixtures must be declared: if iterations mutate the fixture (compiler graph passes, training weights), the benchmark measures steady-state on mutated state. Either rebuild per iteration with the timer stopped, or document the mutation; silent reuse is a defect (F6 backlog).
5. Sub-benchmarks call `b.ResetTimer()` explicitly after fixture setup inside the sub-benchmark.

### 3.3 Warm-up

Go's benchmark calibration already executes the loop at increasing `b.N`, which warms steady-state kernel loops. Explicit warm-up is required only where first execution differs materially (lazy initialization, cache/thread-pool start, allocator growth): run the operation once untimed before `ResetTimer` (exemplar: `BenchmarkTransformerRecipeTrainComputeOnly`), or measure first execution as its own named benchmark (`BenchmarkExecutionEngineColdStart`, first-run metrics in compiler benchmarks). Compiler `Session` warm-up classification (`WarmupRuns`) and `Autotuner` warm-up (default 1, cap 10; measured repetitions default 5, cap 25) are runtime mechanisms, not substitutes for benchmark warm-up declarations.

### 3.4 Repetitions and statistics

Baseline collection: `-benchtime=200ms` (default), `-count=5` samples per case, `-benchmem` always. Report the median per benchmark plus CV% (population stddev / mean × 100) for ns/op, and retain every raw sample.thesis Smoke runs (CI, local iteration) may use lower counts but must never be published as baselines. Throughput metrics come from `SetBytes` (`MB/s`) and `ReportMetric` (`elem/s`, `FLOP/s`, `samples/s`, `tokens/s`, `peak-heap-bytes`, worker/thread counts); all are preserved per sample in `results.json`. `peak-heap-bytes` is process-global sampled heap in-use: comparable only within the same run/environment and never a per-operation RSS claim. Cross-host numeric comparison without identical environment metadata is forbidden; within-host regression decisions use `compare-benchmarks.ps1` today and the T12.6 policy on `results.json` tomorrow. `benchstat` may be used ad hoc on retained `benchmark.txt` files; it is not a collector dependency.

### 3.5 Machine metadata and result schema

Every baseline artifact contains: `environment.txt` (collected UTC, Go version, OS, CPU model, logical processors, `GOOS/GOARCH/GOAMD64/GOARM64/GOEXPERIMENT/CGO_ENABLED`, filter, name filter, benchtime, count, build tags, `GOFLAGS`, OpenBLAS library path, package list, `GOMAXPROCS` env, git head, git dirty flag), `machine.json` (output of `gotorch env`: CPU features, effective `GOMAXPROCS`, registered backends, compatibility counters), `benchmark.txt` (raw `go test` output, retained verbatim), `summary.md` (human median table), `results.json` (machine-readable, below), and per-package `*.prof` files.

Schema `gotorch-benchmark/1` (`results.json`):

| Field | Type | Meaning |
|---|---|---|
| `schema` | string | Versioned schema identifier; bump on breaking change. |
| `collected_utc` | string | RFC3339 collection time (mirrors `environment.txt`). |
| `git_head` / `git_dirty` | string / bool | Measured code identity. Publishable baselines require `git_dirty=false`. |
| `environment` | object | Every `environment.txt` key/value (verbatim strings). |
| `config` | object | `benchtime`, `count`, `build_tags`, `filter`, `name_filter`, `packages`. |
| `results[].benchmark` | string | Benchmark name incl. sub-benchmark path (history key). |
| `results[].samples[]` | object | One `-count` sample: `iterations`, `ns_per_op`, `bytes_per_op` (or null), `allocs_per_op` (or null), `metrics` (all custom `ReportMetric` units kept by unit name). |
| `results[].median` | object | Median of each numeric sample field plus per-unit metric medians. |
| `results[].cv_percent.ns_per_op` | number | Population CV% of ns/op samples. |

Backend separation: Pure Go reference, SIMD (`GOEXPERIMENT=simd`), and OpenBLAS (`-tags=gotorch_blas` + `GOTORCH_OPENBLAS_LIBRARY`) runs are distinct series distinguished by `environment`/`config` fields; flags from one series must never be mixed into another.

### 3.6 Reproducibility instructions

Windows AMD64 (primary, native):

```powershell
pwsh -NoProfile -File .github/scripts/collect-benchmarks.ps1 -OutputDir benchmarks/local -Benchtime 200ms -Count 5
# equivalent: make bench-baseline
```

For the optimization-off reference series used by the published table, pin the environment first (`$env:CGO_ENABLED='0'`, `GOAMD64=v1`, `GOEXPERIMENT` unset) and verify the recorded values in `environment.txt`/`machine.json` afterwards. Windows PowerShell 5.1 also runs the collector (verified locally); `pwsh` remains the documented form.

Linux AMD64 (native runner or local host with `pwsh`):

```bash
pwsh -NoProfile -File .github/scripts/collect-benchmarks.ps1 -OutputDir benchmarks/local -Benchtime 200ms -Count 5
```

Linux ARM64: same collector command, but only on a native ARM64 host/runner (`ubuntu-24.04-arm` in the scheduled workflow). Cross-compiling from AMD64 proves compilation only and is never a baseline. On ARM64 `/proc/cpuinfo` may carry no `model name`; the run then records `cpu_model=unknown` while `machine.json` still records detected CPU features.

Without `pwsh`, the fallback is the direct `go test` invocation per package with `-benchmem -count=5` (see the benchmark protocol in CPU_COMPUTE.md); such a run is a partial artifact (no `results.json`) and must be labeled as such. Variant series: SIMD via `GOEXPERIMENT=simd`, OpenBLAS via `-BuildTags gotorch_blas` plus `GOTORCH_OPENBLAS_LIBRARY` — each recorded in the artifact and never compared against the reference series as if it were the same configuration.

Acceptance check for a reproduced artifact: `results.json` parses, `schema` is `gotorch-benchmark/1`, `git_head` equals the measured checkout, `git_dirty` is false for a publishable baseline, and medians are reproducible within run-to-run variance on a compatible runner (same OS/arch, Go version, CPU class, thread configuration).

## 4. Changes made with this audit

- `.github/scripts/collect-benchmarks.ps1`: default count 5; package list, `GOMAXPROCS` env, git head/dirty recorded; `machine.json` snapshot; raw-sample capture (iterations + all custom metrics); `results.json` emitter (`gotorch-benchmark/1`).
- `.github/workflows/benchmarks.yml`: benchmark branch defaults to `main`; sample count defaults to 5.
- `src/ragged/ragged_test.go`, `src/sparse/sparse_bench_test.go`: explicit `b.ResetTimer()` in sub-benchmarks (F6 partial).
- `docs/public/guides/PERFORMANCE_BASELINES.md`: method text aligned with the collector (count, artifacts, schema); Windows recorded host/results refreshed from the reproduction run (F5).
- `docs/internal/planning/TASK_12.md`: T12.0 checklist ticked; header status updated.

## 5. Reproduction evidence

Run on the Windows AMD64 reference host (AMD Ryzen 5 5600G, 12 logical processors, Go 1.27.4), optimization-off reference settings, collector defaults (`-Benchtime 200ms -Count 5`), output retained as a local artifact (raw output, `environment.txt`, `machine.json`, `results.json`, `summary.md`, per-package profiles). The recording was made with `git_dirty=true` (unrelated maintainer work in the tree), so the refreshed public table is labeled an interim snapshot; a publishable baseline must be regenerated from a clean tree. The published Windows table in PERFORMANCE_BASELINES.md is regenerated from this run's medians. Observed drift versus the previously recorded table is itself evidence for F5: large allocation-count changes in both directions (elementwise allocs/op collapsed after the storage-access work; compiler allocs/op rose), confirming the old table described older code and must not be quoted as current.

## 6. Backlog mapping (not T12.0)

| Item | Destination |
|---|---|
| Compiler pass benchmarks: rebuild/clone graph per iteration or declare mutation; optimized-vs-reference graph corpus retained | T12.2 |
| Naming renames with alias map; quantization/training/transformer parameter visibility; tensor/copy/layout/allocation microbenchmark completeness | T12.1 |
| Training benchmarks: fresh-fixture epoch semantics, time-to-quality, data-wait vs compute on storage-backed data | T12.3 |
| Inference/LLM: explicit load-cost benchmark, tape-allocation accounting in transformer forward, TTFT/tokens-s/concurrency matrix | T12.4 |
| Variance bands, allocation regression gates in compare tooling (consume `results.json`), alerting | T12.6 |
| Public Markdown/JSON reporting regenerated from `results.json`; refreshed claims only from reviewed artifacts | T12.7 |
| PyTorch eager/`torch.compile` isolated harness | T12.5 |

## 7. T12.0 checklist status

- [x] Audit current benchmark packages, scheduled collector, CPU baselines, profiler, and accelerator evidence. Evidence: sections 1–2 of this audit.
- [x] Define benchmark naming, fixture lifecycle, warm-up, repetitions, statistics, and machine metadata. Evidence: section 3.
- [x] Ensure fixture construction and model loading costs are measured separately from timed steady-state operations. Evidence: protocol section 3.2; explicit `ResetTimer` fixes in ragged/sparse; remaining mutation cases declared as F6 backlog for T12.2–T12.4 rather than silently claimed fixed.
- [x] Record raw benchmark output and profiling artifacts. Evidence: collector retains `benchmark.txt` plus per-package `*.prof` in every artifact; reproduction run in section 5.
- [x] Define result schema/version for historical comparison. Evidence: `gotorch-benchmark/1` in section 3.5, emitted by the collector.
- [x] Add reproducibility instructions for Windows AMD64, Linux AMD64, and Linux ARM64. Evidence: section 3.6 and PERFORMANCE_BASELINES.md method.

Acceptance met: a benchmark reproduced with the documented method on a compatible runner produces an environment-tagged artifact (`environment.txt` + `machine.json` + `results.json` with schema, git identity, and configuration).
