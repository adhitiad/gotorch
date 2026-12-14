# TASK 44 — Audit T44.0: Baseline and Evidence Audit

> **Status:** T44.0 complete 2026-12-14. This is a read-only baseline and
> evidence audit; T44.1–T44.6 remain open and no capability is promoted by
> this record.
> **Baseline:** `main` at `f49796ed4489beb3d671968bd07475d87ce1b9dd`
> (2026-12-14), clean worktree. `a4a6bb3..f49796e` contains documentation
> commits only; `git diff a4a6bb3..HEAD -- src cmd` is empty.
> **Host:** Windows AMD64, AMD Ryzen 5 5600G, 12 logical CPUs, 15.3 GiB RAM,
> Windows 11 Pro for Workstations 10.0.28000, "Performa tinggi" power scheme.
> **Scope owners reused:** TASK_12 (collector/schema), TASK_28 (profiling and
> measured CPU fixes), TASK_37/TASK_43 (comparative evidence), TASK_30/TASK_32
> (model/KV and checkpoint runtime).
> **Non-claims:** no new benchmark, no SIMD/OpenBLAS competitive result, no
> incremental-KV claim for the pinned SafeTensors path, no GPU/TPU/NPU or
> multi-host claim, and no version/tag/release change.

## 1. Method

The audit re-read `TASK_12`, `TASK_28`, `TASK_30`, `TASK_31`, `TASK_37`,
`TASK_43` and the TASK_44 ownership table, then inspected the current source
paths that produce or select the measured executions. One retained TASK_43
W1 workload was reproduced with the historical harness pins. Raw evidence is
retained in `tools/gotorch-benchmark/inputs-t44/` (see its `README.md` and
`environment.txt`).

No source, test, benchmark, dependency, version or release file was changed.
The only additions are this audit, the T44.0 raw artifacts, and task-index
status synchronization.

Focused checks after writing this record: `go test ./src/compute ./src/inspect
-count=1` PASS; `go test ./src/inference -run 'TestGGUFIncremental' -count=1`
PASS; `go test ./src/interop -run 'TestT43RetainedBenchmarkArtifacts'
-count=1` PASS; a focused `GOEXPERIMENT=simd` compute set (SIMD differential,
default-registry fallback, small-workload rejection, dispatch explanation)
PASS; `git diff --check` PASS; and documentation validation PASS.
The documentation validator needed the git-ignored local Python virtual
environments temporarily moved out of the tree; otherwise it reports trailing
whitespace inside third-party venv LICENSE files. No full `go test ./...` was
run because no Go source or test file changed.

## 2. Exact baseline record

| Item | Recorded value |
|---|---|
| Commit | `f49796ed4489beb3d671968bd07475d87ce1b9dd` |
| Branch / dirty state | `main`, clean (`git status --porcelain` empty) |
| TASK_44 planning baseline | Document said `a4a6bb3`; every commit in `a4a6bb3..HEAD` is docs-only, so the audited code state equals that baseline |
| Go | `go1.27.4 windows/amd64`; `GOAMD64=v1`, `GOEXPERIMENT` empty, `CGO_ENABLED=1` shell default |
| Reproduction build | `CGO_ENABLED=0`, `GOAMD64=v1`, no build tags, `GOMAXPROCS` unset (runtime default 12) |
| CPU | AMD Ryzen 5 5600G, 6 cores / 12 threads, max 4200 MHz; AVX2 and AES available, ASIMD false |
| Memory | Usable 16,424,173,568 bytes; 2 x 8192 MiB at 2400 MT/s installed |
| OS / power | Windows 11 Pro for Workstations 10.0.28000; active scheme "Performa tinggi" (`8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c`) |
| Optional native library | `GOTORCH_OPENBLAS_LIBRARY` unset; no local OpenBLAS DLL verified |
| Python harness | Python 3.14.5, PyTorch 2.15.0+cpu (inter-op threads 6, intra-op 1), transformers 5.10.1, psutil 7.2.2 |
| TensorFlow harness | 2.22.0 retained from TASK_43; not rerun in this audit |
| Rust harness | rustc/cargo 1.100.1; Candle 0.11.1, Burn 0.19.0 per `Cargo.toml`/`Cargo.lock` |
| OpenBLAS CI host | Linux AMD64 `openblas-bench` job installs `libopenblas-dev`; separate GoTorch-only measurement, not an external-framework comparison |

The TASK_44 document's "Baseline inspected" line was stale relative to
`main`; this audit records the actual commit and the docs-only delta. The
TASK_43 measurements were collected at `6aede80` with `git_dirty=true`; the
intervening `src`/`cmd` changes are the TASK_43 completion commit and
subsequent fixes/refactors (`353b197`, `7b0d2ed`, `094f92b`, `f8eb6b4`,
`73b3e4d`, `293bc5b`, `7b47910`, `a4a6bb3`), so the reproduction below checks
that the retained result still holds on the audited code state.

## 3. Existing evidence map and TASK_44 gaps

| Evidence area | Existing source / artifact | What it establishes | What it does not establish |
|---|---|---|---|
| Collector and statistics | `.github/scripts/collect-benchmarks.ps1`, schema `gotorch-benchmark/1`, `tools/gotorch-benchmark/inputs-t43/results.json` | Registered backend snapshot, build/tag/library metadata, default 200 ms x 5 runs, median/CV/allocation reporting | Per-result selected backend and fallback reason |
| TASK_28 CPU work | `docs/internal/planning/TASK_28.md` §6 | Four measured fixes: elementwise staging, `nn.matMulData` order, reduction staging, conv staging; bit-identical differential evidence; OpenBLAS/SIMD not configured locally | Any optimized-backend competitive comparison |
| TASK_37 comparison | `docs/internal/audit/TASK_37_PERFORMANCE_T37.2.md` | Same-host W1/W2/W3 protocol for PyTorch/TensorFlow/Candle/Burn vs GoTorch | SIMD/OpenBLAS external comparison; incremental decode; clean-tree publication |
| TASK_43 comparison | `docs/internal/audit/TASK_43_COMPETITIVE_T43.3.md` §6–§7; `results-t43-*` artifacts | Re-executed W1/W2/W3 with pinned harnesses; retained failures and unsupported rows; per-workload verdicts | Backend-selection proof per row; OpenBLAS; incremental SafeTensors decode; comparable memory metric |
| SIMD CI | `.github/workflows/ci.yml` `simd` job: `GOEXPERIMENT=simd`, differential tests, `BenchmarkCPU(Elementwise|SIMDThreshold)` | GoTorch SIMD correctness and GoTorch-only timing on the CI host | Same-host comparison against optimized external frameworks |
| OpenBLAS CI | `.github/workflows/ci.yml` `openblas-bench` job | Real Linux `libopenblas` GEMM and thread-policy timing | Same-host external-framework comparison; Windows OpenBLAS availability |

The specific TASK_44 gaps are:

1. **G1 — optimized backends are not in the competitive table.** TASK_37 and
   TASK_43 W1 headline rows use `purego-reference`; SIMD and OpenBLAS are
   separate GoTorch-only CI measurements.
2. **G2 — selection proof is incomplete.** The collector records the
   registered backend list and build flags, but `results.json` rows contain
   only benchmark name, samples, median and CV. A benchmark name may identify
   a directly invoked backend, yet registry dispatch and fallback are not
   recorded per result.
3. **G3 — model timing is full-forward.** The pinned SmolLM2 harness calls
   `forwardDecoderOnly` for every step; TASK_43's "generate step" row is not
   incremental KV decode.
4. **G4 — memory metrics are incomparable.** Go reports `heapAlloc`; PyTorch
   reports process RSS. TASK_43 labels this correctly but does not measure a
   common metric.
5. **G5 — TASK_43 §1 artifact table is stale.** It lists the older
   `inputs/results.json` and `results-t37-*` files while §7 evidence is
   `inputs-t43/results.json` and `results-t43-*`; the retained-artifact test
   does verify the T43 files, so this is a prose-index defect, not missing
   data.
6. **G6 — local optional-backend availability.** SIMD requires
   `GOEXPERIMENT=simd`; OpenBLAS requires the build tag and a loadable
   library. Neither is available in an ordinary local build.
7. **G7 — no clean optimized-backend run.** The retained TASK_43 artifacts
   are `git_dirty=true`; T44.1/T44.4 need clean-tree runs and a repeat.
8. **G8 — no 12-worker Go kernel stratum.** TASK_43 states there are no
   separate Go 12-thread kernel rows; worker scaling is 1/2/4 workers.

## 4. Backend selection and how a benchmark proves it

### 4.1 Registry contract

`src/compute/registry.go` assigns explicit precedence: OpenBLAS 10, SIMD 20,
reference 30. `NewDefaultCPURegistry` registers an OpenBLAS backend only when
`DefaultOpenBLASConfig()` returns a non-empty `GOTORCH_OPENBLAS_LIBRARY`, a
SIMD backend only when the build experiment and CPU features allow it, and
always registers `purego-reference` last. `Registry.Explain` exposes the
considered candidates; `inspect.Dispatch` turns that into a machine-readable
snapshot with `selected`, `selected_kind`, `fallback`, per-backend `eligible`
and `coverage_reason`.

`DefaultOpenBLASConfig()` reads `GOTORCH_OPENBLAS_LIBRARY`; an empty value
makes `NewOpenBLASCPUBackend` return `(nil, nil)`. Therefore a
`-tags=gotorch_blas` build without a library is an honest fallback build, not
proof that BLAS ran. `src/compute/blas_backend_disabled_test.go` pins this
boundary for ordinary builds.

### 4.2 Recorded snapshots (2026-12-14)

| Build | Registered backends (precedence) | `add` | `matmul` / `relu` / `sum` |
|---|---|---|---|
| Default | `purego-reference` (30) | reference, fallback false | reference, fallback false |
| `GOEXPERIMENT=simd` | `archsimd-cpu` (20), `purego-reference` (30) | **archsimd-cpu**, fallback false | reference, **fallback true**; SIMD declared false / coverage unsupported |
| `-tags=gotorch_blas`, no library | `purego-reference` (30) | reference, fallback false | reference, fallback false |

Raw snapshots: `inputs-t44/env-default.json`, `env-simd.json`,
`dispatch-default.json`, `dispatch-simd.json`, `dispatch-blas-tag.json`.
The SIMD probe confirms the subset is narrower than a build tag: only
contiguous `add` (and the other declared elementwise ops) is eligible;
`matmul`, `relu` and `sum` remain scalar. A local OpenBLAS registration could
not be verified because no loadable library is configured. The only recorded
real-OpenBLAS execution is the Linux AMD64 CI `openblas-bench` job
(`docs/release/BACKEND_VALIDATION.md` §6 records an older successful run);
this audit did not re-run or retrieve that job's timing log.

### 4.3 How each benchmark family proves its backend

- **Direct backend benchmarks** (`BenchmarkCPUElementwise`,
  `BenchmarkCPUElementwiseUnary`, `BenchmarkCPUMatMulReference`,
  `BenchmarkCPUWorkerScaling`): the backend is named in the benchmark path
  and passed explicitly to `Run`; the benchmark first differential-checks the
  produced output against the reference (`benchmarkCheckDifferential`) and
  skips when `Supports` is false. The path name is therefore evidence of the
  invoked backend, and the differential check is evidence of correctness, not
  of registry dispatch.
- **Registry benchmarks** (`BenchmarkCPUSIMDThreshold`): use
  `registry.Execute`, so the selected backend and the scalar fallback below
  the SIMD threshold are exercised. This is the existing pattern T44.1 should
  use for fallback proof.
- **OpenBLAS benchmark** (`BenchmarkCPUOpenBLASMatMul`): skips unless
  `GOTORCH_OPENBLAS_LIBRARY` is set, logs the library and requested/effective
  BLAS threads, and differential-checks before timing.
- **Kernel-only** (`BenchmarkCPUSIMDKernelOnly`): raw staged-slice SIMD kernel;
  it excludes storage staging, `Supports` and dispatch, and must never be
  mixed with the end-to-end rows.
- **Dispatch CLI** (`go run ./cmd/gotorch --format=json dispatch --op=...`):
  reports the actual selector decision and fallback for a concrete
  operation/dtype/layout. This is the missing per-result companion for the
  collector.

**T44.1 requirement:** pair every GoTorch competitive row with a dispatch
snapshot for the same operation/dtype/layout, or with the explicit backend
name when the benchmark bypasses the registry. A build tag, a registered
backend or a capability bit alone is not sufficient.

## 5. Coverage, staging and threading cost surface

`src/compute/coverage.go` declares:

- **Reference:** all listed operations for float16/bfloat16/float32/float64,
  contiguous output; strided inputs are accepted by the scalar path.
- **SIMD:** `add`/`sub`/`mul`, contiguous float32/float64 only, status
  `experimental`; requires `GOEXPERIMENT=simd` plus AVX2 (amd64) or ASIMD
  (arm64). The runtime gate also requires at least 32 elements; below that
  the registry falls back to the reference backend.
- **OpenBLAS:** rank-2 `matmul`, contiguous float32/float64 only, status
  `experimental`; CBLAS SGEMM/DGEMM with staged storage and a capped thread
  policy.

Costs that must remain inside end-to-end results:

- Every backend stages storage reads/writes; TASK_28 already removed the
  dominant per-element staging for contiguous elementwise, reduction and
  convolution reference paths and reordered `nn.matMulData`.
- OpenBLAS copies input bytes into Go slices and copies output back, and
  serializes its process-global thread setter behind `openBLASProcessMu`.
- SIMD default construction uses one worker (`NewSIMDCPUBackend`); worker
  scaling is a separate constructor/benchmark.
- The default reference backend also uses one worker
  (`NewReferenceCPUBackend`); `GOMAXPROCS=12` does not make the W1 reference
  row multi-threaded. `BenchmarkCPUWorkerScaling` is the separate 1/2/4-worker
  stratum.
- TASK_43's external 12-thread rows therefore have no matching Go 12-worker
  kernel row. T44.1 must either add that stratum or mark the pair not run; it
  must not compare external 12T against Go worker=1.

## 6. W1 reproduction on the audited commit

Workload: `elementwise-add-n65536`, float32 contiguous, 1-thread stratum.
Historical pins: Go `CGO_ENABLED=0 GOAMD64=v1`, no tags, 200 ms x 5; PyTorch
2.15.0+cpu eager, 1 thread, 5 samples, 0.2 s per sample.

| Side | TASK_43 retained median (ns/op) | 2026-12-14 median (ns/op) | CV | Delta |
|---|---:|---:|---:|---:|
| GoTorch Pure Go | 903,112 (CV 0.48%) | 917,458 (CV 1.07%, n=5) | 1.07% | +1.59% |
| PyTorch eager | 11,633.04 (CV 1.96%) | 10,991.59 (CV 1.47%, n=5) | 1.47% | -5.51% |

Raw outputs: `inputs-t44/go-w1-elementwise-add-n65536.txt` and
`inputs-t44/pytorch-w1-elementwise-add-n65536.json`. Both deltas are inside
the retained 10% materiality band; the Go sample CV is 1.07%, below the 20%
noise gate. The TASK_43 verdict is unchanged: on this workload the Pure Go
reference path is about 83x slower than PyTorch eager on the same host. This
reproduction is one workload, not a re-run of the W1 matrix, and it does not
test SIMD or OpenBLAS.

The Go benchmark name carries `-12` because the process runs with
`GOMAXPROCS=12`; the invoked `purego-reference` backend has one worker, so
the row remains the 1-thread stratum. PyTorch's harness sets
`torch.set_num_threads(1)` and records `threads=1`.

The focused reproduction reports 3,457,024–3,473,408 peak-heap bytes versus
6,406,144 in the retained collector row. It ran one benchmark in a fresh
process instead of the retained multi-benchmark filter, so heap peak is not
compared here; only `ns/op` and its CV are.

## 7. Real checkpoint generation path and incremental KV

### 7.1 Pinned SafeTensors SmolLM2

`src/interop/hf_checkpoint_bench_t37_test.go` constructs `sequence`, calls
`forwardDecoderOnly(t, loaded.Model, sequence)` for every one of four
generation steps, and appends the argmax token. `forwardDecoderOnly` in
`src/interop/model_build_test.go` creates a fresh tape, calls
`model.Forward(ctx, input, nil)` and returns the full logits. This is a
full-forward path: no KV state is passed, and the growing sequence is
recomputed each step. The PyTorch harness matches it explicitly:
`tools/pytorch-benchmark/smollm2_inference_benchmark.py` documents and runs
"greedy full-forward generation" with `model(input_ids=torch.tensor([seq]))`
per step.

`src/transformer/model_kv.go` does implement `ForwardWithKV`, and
`src/inference/text_bundle.go` has `forwardBundleModelKV` for bundle models
that declare `forward`. `src/inference/gguf_kv.go` uses it for GGUF. However,
`LoadedCheckpointModel` exposes a plain `Model *transformer.DecoderOnlyModel`
and the pinned interop harness does not call `ForwardWithKV`; there is no
correctness-qualified SmolLM2 incremental harness or generator path in the
repository. The existence of the KV type is not evidence that this checkpoint
uses it.

**T44.3 consequence:** the pinned SmolLM2 lane can be compared as
*full-forward generation* (both sides have the same semantics), with prefill
and full-forward steps labelled as such. It cannot be compared or reported as
incremental decode. An HF incremental lane requires a new differential
harness against full recompute and exact token parity before timing; that is
conditional work, not assumed support.

### 7.2 GGUF incremental path

`src/inference/gguf_generate.go` drives the incremental generator;
`TestGGUFIncrementalMatchesFullRecomputeGreedy`,
`TestGGUFIncrementalManualForwardMatchesFullHistory`,
`TestGGUFIncrementalPrefixSeedReconstruction`, stream isolation/concurrency,
EOS/cancellation and transactional context-limit tests are present. The first
two passed locally on 2026-12-14
(`go test ./src/inference -run 'TestGGUFIncremental...' -count=1`), using the
synthetic minimal GGUF fixture. This qualifies the code path, not a real
pinned checkpoint timing.

**T44.3 consequence:** a GGUF incremental lane is supportable only with a
pinned real GGUF artifact and parity/timing evidence. No such retained timing
artifact currently exists; the in-repo GGUF corpus is synthetic. If a real
artifact is unavailable, record the incremental comparison as not run rather
than relabelling the SafeTensors full-forward numbers.

### 7.3 Memory metrics

TASK_43's W3 SmolLM2 memory row records Go `heapAlloc`
(3,462,930,712 B at 1T and 2,365,873,112 B at 12T) and PyTorch peak process
RSS during load (1,901,015,040 B and 1,910,992,896 B). These are different
quantities. T44.3 must measure process RSS consistently for both processes
where possible, and may add Go heap only as a separately labelled Go-specific
metric.

## 8. Non-comparable and not-run pairs recorded before implementation

| Pair / workload | Status | Reason |
|---|---|---|
| Pure Go W1 vs SIMD/OpenBLAS W1 | Not run | TASK_37/TASK_43 headline rows are reference-only; SIMD is add/sub/mul-only and OpenBLAS is matmul-only |
| SIMD `matmul` / `relu` / `sum` vs external | Unsupported | SIMD coverage declares only contiguous add/sub/mul; dispatch falls back to reference |
| OpenBLAS local W1 | Not run locally | `GOTORCH_OPENBLAS_LIBRARY` unset and no loadable DLL verified |
| OpenBLAS CI vs external harness | Not a comparison | CI runs GoTorch-only on Linux; external harnesses are not present in that job |
| PyTorch `torch.compile` W1 | Failed / separate | Inductor requires MSVC `cl`, absent on this Windows host; failures retained, not deleted |
| TensorFlow W3 SmolLM2 | Unsupported | No native TensorFlow path for this HF checkpoint/precision in the harness |
| Candle/Burn W2 training, W3 decoder | Not run | Harnesses do not implement those strata; no substitute built |
| GoTorch W2 vs PyTorch/TF W2 | Partially comparable | `BenchmarkMLPRecipeTrain` is a different workload; not verdict-bearing |
| Go heap vs PyTorch RSS | Incomparable | Different metrics; must not be presented as the same memory measure |
| SafeTensors full-forward vs incremental decode | Not equivalent | Pinned Go and PyTorch paths both recompute the full sequence |
| Go 12-worker kernel row vs external 12T | Not run | No Go 12-worker kernel rows; worker scaling is 1/2/4 |
| MLX | Not run | No MLX runtime on this Windows host; package remains data-only |
| GPU/TPU/NPU | Out of scope | TASK_15–TASK_17 ownership; no physical accelerator claim |
| Multi-host distributed | Out of scope | TASK_31 ownership; loopback/same-host is not physical multi-host proof |
| Real GGUF pinned checkpoint timing | Not run | In-repo GGUF fixtures are synthetic; no retained real-checkpoint timing artifact |

## 9. What T44.1–T44.6 must do next

- **T44.1:** reuse the TASK_12 collector and isolated harnesses. Run one
  clean-tree series with default Pure Go, `GOEXPERIMENT=simd` on its supported
  subset, and `-tags=gotorch_blas` with a real library on a host that can also
  run the external harnesses. Pair each GoTorch row with a dispatch snapshot.
  Keep 1T and fixed multi-thread strata separate; classify unsupported and
  failed rows instead of substituting workloads. Local OpenBLAS is a
  prerequisite gap, not something a build tag can hide.
- **T44.2:** use T44.1 profiles to rank staging, allocation, dispatch and
  thread costs. Re-check the TASK_28 fixes first; do not reimplement them
  without a measured regression or a newly exposed limitation.
- **T44.3:** keep two lanes. The SafeTensors SmolLM2 lane is full-forward and
  may be compared only as such. The GGUF lane may be incremental only with a
  pinned real artifact, parity gate and clean timing. Measure load, prefill,
  full-forward steps and (where applicable) incremental decode separately;
  measure process RSS consistently or label heap metrics.
- **T44.4:** collect from a clean tree, repeat in a second session, retain
  commands/environment/raw JSON, and run the native Windows AMD64, Linux
  AMD64 and Linux ARM64 CI. Verify default Pure Go builds and optional
  SIMD/OpenBLAS builds independently.
- **T44.5–T44.6:** publish only workload-specific results. No aggregate
  leaderboard, no blanket framework superiority claim, no release/version
  change.

### New files and packages

No new reusable package is authorized or needed. The existing
`src/compute` benchmarks, `cmd/gotorch dispatch`, TASK_12 collector and
`src/interop`/`src/inference` model tests cover the planned surfaces.
`src/compute/competitive_backend_t44_test.go` is not created now because the
existing benchmark family already names the backend and differential-checks
output; T44.1 should extend it only if the selector/fallback proof cannot be
recorded through `dispatch` plus the collector. `src/interop/hf_incremental_bench_t44_test.go`
is conditional on implementing and correctness-qualifying an HF incremental
path; it is not authorized by the current full-forward harness.

## 10. T44.0 acceptance mapping

| T44.0 item | Evidence |
|---|---|
| Re-read TASK_12/28/37/43 and map artifacts, profiles and caveats | §3, §9; source/status references above |
| Record exact main commit, clean/dirty, toolchain, machine, OS, CPU, RAM, power, threads, optional libraries | §2 and `inputs-t44/environment.txt` |
| Verify backend selection and how a benchmark proves it | §4 and `inputs-t44/dispatch-*.json`, `env-*.json` |
| Inspect Pure Go/SIMD/OpenBLAS coverage including dispatch and staging | §5; `src/compute/coverage.go`, registry, benchmark source |
| Reproduce one retained TASK_43 W1 result with historical pins | §6 and `inputs-t44/go-w1-*`, `pytorch-w1-*` |
| Inspect checkpoint generation paths and incremental-KV exposure | §7; `hf_checkpoint_bench_t37_test.go`, `model_build_test.go`, `model_kv.go`, `text_bundle.go`, GGUF tests |
| Record non-comparable/not-run pairs before implementation | §8 |

## 11. Open limitations

- The W1 reproduction is one workload and one local session; it is not a
  second full collection session.
- Local OpenBLAS is unavailable and no loadable DLL was found; no Windows
  OpenBLAS result exists in this audit.
- Native Linux AMD64/ARM64 CI cannot run locally; cross-builds would not
  replace it.
- TASK_43 artifacts are dirty-tree interim measurements; they remain
  historical evidence, not a publishable clean baseline.
- The pinned SmolLM2 checkpoint was not present locally during this audit, so
  no timing was rerun; the code path was inspected and the retained TASK_43
  evidence was used.
- No real pinned GGUF checkpoint timing artifact exists in the repository;
  the incremental GGUF tests use synthetic fixtures.
- TASK_43 §1's artifact table should be read together with §7; its older
  `inputs/results.json` / `results-t37-*` listing is stale, while the
  retained-artifact test verifies the `inputs-t43/` and `results-t43-*` files.
