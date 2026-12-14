# TASK 44 — Verification Record T44.4: Reproducibility, Regression and Platform Verification

> **Status:** T44.4 complete 2026-12-14 on commit
> `4372b786676734d28fa5ab54f5412f430b826dad` (pushed to `main`).
> **Clean-tree method:** measurements were produced from a separate git
> worktree at that commit with empty `git status --porcelain` (collector
> records `git_dirty=false`). The main working tree still carries one
> unrelated owner-directed uncommitted formatting change to
> `docs/internal/planning/TASK_47.md`, left untouched per owner decision;
> it is not part of any measured code state and is called out wherever
> `git_dirty` appears.
> **Non-claims:** benchmarks ran on the Windows AMD64 host only (Linux CI
> jobs are correctness/build gates, not comparative benchmarks); no
> version/tag/release change; TF/Candle/Burn model lanes remain not-run
> as recorded in T44.3.

## 1. Native CI (commit 4372b78)

| Workflow | Run | Conclusion |
|---|---|---|
| Go CI | 49202733232 | **success** |
| Documentation validation | 49202733200 | **success** |

Go CI job conclusions (all success): `test` on windows-latest/amd64,
ubuntu-latest/amd64 (incl. Linux race stage and benchmark smokes),
ubuntu-24.04-arm/arm64; SIMD experiment on windows/amd64, ubuntu/amd64,
ubuntu-24.04-arm/arm64; OpenBLAS performance benchmark (Linux AMD64,
real `libopenblas` installed in-job); accelerator contract tests
(windows/ubuntu/arm); Rust worker native verification; version
consistency. The API compatibility gate was skipped by workflow design
on push (PR-only). URLs:
https://github.com/adhitiad/gotorch/actions/runs/49202733232 and
https://github.com/adhitiad/gotorch/actions/runs/49202733200

Local cross-builds (compile checks only, never presented as native
execution): `CGO_ENABLED=0 go build ./...` for windows/amd64,
linux/amd64, linux/arm64; `GOEXPERIMENT=simd` builds of `./src/compute`
for linux/amd64, linux/arm64, windows/amd64; `-tags gotorch_blas`
linux/amd64 `CGO_ENABLED=0` build. All passed from the clean worktree.

## 2. Second-session reproducibility (collector)

Clean collector reruns (`inputs-t444/clean-collector/`, `git_dirty=false`,
identical filter/name-filter/Benchtime/count as T44.1) vs the T44.1
pre-optimization series and vs the T44.2 dirty interim after-series.
Policy unchanged (TASK_12): median of 5, CV, 10% materiality at CV ≤20%,
allocation gate as warning band. No sample was discarded or re-selected.

Headline reproducibility (clean vs dirty-interim after): every row is
within ±10% except the flagged rows in §3. Representative deltas
(clean vs T44.1 baseline → vs T44.2 interim):

- purego add n=65536: 235,199 (−73.9% vs T44.1; −0.9% vs interim), CV 0.8
- purego sum n=1048576: 776,812 (−81.3%; −0.2%), B/op 32
- purego workerscaling add w4: 100,924 (−63.8%; +1.7%)
- simd add elementwise n=65536: 82,902 (−88.3% vs flagged T44.1 baseline;
  +6.1% vs interim 78,127)
- simd workerscaling add w1/w4: 75,346 / 78,827 (−75.0% both vs T44.1;
  +1.4% / +3.6% vs interim)
- simd relu direct: 601,990 (−29.2%; −0.9%)
- Untouched control rows (matmul-64 +2.2%/−0.6%, comparative matmul-256
  +3.2%/+1.0%, mlp +2.6%/−3.0% vs T44.1/interim) confirm session drift is
  small on this host today.

## 3. Flagged rows (visible warnings, not claims)

1. **purego relu n=65536 clean CV 49.0%** (median 250,905; +9.8% vs
   interim 228,535). CV >20% → inconclusive row. The improvement vs
   T44.1 (−65.4%) rests on the interim/focused evidence; the clean row
   itself is retained flagged and used for no verdict.
2. **purego matmul worker-scaling w4 persists at +12.1% vs T44.1**
   clean (636,791, CV 7.4) and +1.9% vs interim after (666,991). Two
   independent post-change sessions agree with each other (~640–667k)
   against the pre-change session (595,545). The matmul kernel path was
   not touched by any T44.2 hunk (diff-audited), w1 sibling is +2.0%, and
   matmul-64/256 headline rows are +2–4%; the isolated w4 scaling row is
   therefore recorded as an unexplained cross-session drift on an
   untouched path — flagged for the T44.6 maintainer decision, not
   absorbed into any claim and not a reason to weaken the gate.
3. SIMD threshold rows (n=16/31, registry fallback) move within
   −6.6%…+3.3% clean-vs-interim with baseline B/op restored — noise band.

## 4. Model lanes — clean session vs T44.3 interim sessions

Same pins/gates/sampler; Go binaries built in the clean worktree.

| Lane / metric (median ms) | T44.3 interim (2 runs) | Clean session | Drift |
|---|---:|---:|---:|
| Go full-forward TTFT | 2,704.1 / 2,675.9 | 2,804.8 | +3.7% / +4.8% |
| Go full-forward step | 2,934.6 / 2,895.0 | 3,018.5 | +2.9% / +4.3% |
| Go incremental prefill | 2,555.5 / 2,618.2 | 2,677.9 | +4.8% / +2.3% |
| Go incremental decode | 2,169.0 / 2,196.9 | 2,261.9 | +4.3% / +3.0% |
| Go load wall (FF / KV) | 6,846 / 5,804 (run1) | 6,971 / 6,208 | +1.8% / +7.0% |
| PyTorch FF TTFT / step | 86.4 / 94.3 | 91.6 / 93.1 | +6.0% / −1.3% |
| PyTorch KV prefill / decode | 91.1 / 41.3 | 100.1 / 41.9 | +9.9% / +1.5% |
| Peak RSS Go FF/KV (sampler) | 4.52/4.32 GB (run1) | 4.35 / 4.37 GB | within ~4% |
| Peak RSS PyTorch FF/KV | 1.89 / 1.81 GB | 1.77 / 1.87 GB | within ~7% |

All correctness gates passed again (tokens `[7042 30 7042 314]`, Go KV
parity diff 0.000000 at every step). No lane changed verdict vs T44.3:
Go remains ~31× behind PyTorch full-forward and ~28×/~54× behind on
incremental prefill/decode (clean medians 2,678/2,262 vs 100.1/41.9).

## 5. Platform and fallback verification

- **Default Pure Go build:** `CGO_ENABLED=0 go build ./...` passes for
  windows/amd64, linux/amd64, linux/arm64 (local compile checks) and the
  native CI `test` jobs run the full suite on all three platforms. The
  module's only dependencies remain `github.com/ebitengine/purego` and
  `golang.org/x/sys` (unchanged in this series); no Python/Rust/CGo/
  OpenBLAS/accelerator SDK is required to build or run the default core.
- **SIMD builds:** CI `simd` jobs pass on windows/amd64, linux/amd64,
  linux/arm64 (differential tests + vet, benchmarks on Linux AMD64);
  local `GOEXPERIMENT=simd` compile checks pass on all three targets.
  Runtime fallback verified by focused tests in the default build
  (`TestSIMDBackendDisabledBuildUsesScalarFallback`,
  `TestSIMDSupportedOpsRouteToReferenceWhenSIMDUnavailable`,
  `TestDefaultCPURegistryAlwaysHasScalarFallback` — PASS in worktree).
- **OpenBLAS builds:** CI verifies optional build/vet with and without
  CGo on the three platforms and runs the real-library benchmark only on
  Linux AMD64 (where `libopenblas-dev` is installed; job success above).
  Local dispatch snapshots (`inputs-t444/dispatch-*.json`) re-prove
  selection: default → reference only; SIMD → archsimd for add/sub/mul,
  reference fallback elsewhere; `-tags gotorch_blas` **without** library
  → reference only (honest fallback, no error); with the verified
  library → `openblas-cpu` for matmul only. Focused opt-in boundary tests
  (`TestOpenBLASRequiresOptInBuildTag`, `TestNativeBoundary*`) PASS.
- **Accelerator contracts:** CI `accel-contract` jobs pass on all three
  platforms (contract/fallback tests only — no hardware claim, unchanged
  from T44.0).
- **Unavailable pairs (documented, not claimed):** comparative benchmarks
  exist only for the Windows AMD64 host (external harnesses here);
  OpenBLAS comparative rows require a loadable library (present locally
  via the pinned temp DLL and in Linux CI); MLX runtime absent on this
  host (retained from T44.0); Linux/ARM64 benchmark comparisons not run.

## 6. Regression policy conformance

Thresholds were not weakened anywhere: 10% materiality, CV ≤20%
verdict gate, allocation increases reported as warnings with absolute
bytes. No wall-clock threshold assertions were added to unit tests
(new tests assert values/tokens/errors only; the incremental timing
harness records durations in logs but asserts no time bound — verified
by inspection of all T44.2/T44.3 test files). Noisy rows (clean relu
CV 49.0%, §3) remain visible warnings. The two flagged items in §3 do
not block acceptance because neither is a comparable-headline row whose
verdict depends on it, and both are preserved for T44.6.

## 7. T44.4 acceptance mapping

| T44.4 item | Evidence |
|---|---|
| Clean-tree comparisons; retain artifacts/scripts/pins/commands/env | §2 method; `inputs-t444/` (collector `git_dirty=false`, commands in `environment.txt`) |
| Second-session repeat; no fastest-sample selection | §2, §4 (clean collector + clean model session; all samples retained) |
| Reuse TASK_12 statistics/regression policy unchanged | §2, §6 |
| Noisy/inconclusive results visible as warnings | §3 |
| Native CI Windows/Linux AMD64/Linux ARM64; benchmark only where available | §1 (runs 49202733232 + 49202733200, success), §5 scoping |
| Default Pure Go builds without external runtimes/SDKs | §5 |
| Optional SIMD/OpenBLAS builds and fallback verified independently | §1, §5 (CI jobs + dispatch snapshots + fallback tests) |
| No wall-clock thresholds in unit tests | §6 (verified by inspection) |

Acceptance is met for the declared comparison host (Windows AMD64) with
native-CI correctness on all three platforms. The clean series now
exists for T44.5 to publish into `PERFORMANCE_BASELINES.md` under its
own rules; T44.6 owns the final per-workload decision.

## 8. Artifact index

- `tools/gotorch-benchmark/inputs-t444/clean-collector/{purego,simd}/` —
  clean collector outputs (results, benchmark.txt, profiles, env).
- `tools/gotorch-benchmark/inputs-t444/dispatch-*.json`, `env-*.json`.
- `tools/gotorch-benchmark/inputs-t444/go-{fullforward,incremental}-1t-clean.log`,
  `pytorch-{fullforward,incremental}-1t-clean.{log,json}`, `rss-*-clean.json`.
- CI runs: https://github.com/adhitiad/gotorch/actions/runs/49202733232 ,
  https://github.com/adhitiad/gotorch/actions/runs/49202733200
- Commit under test: `4372b786676734d28fa5ab54f5412f430b826dad`.

## 9. Consolidated changed-files evidence (T44.5)

Every file changed by TASK_44 T44.0–T44.5 (plus this record's own
convergence edits), with its reason. Dependencies: **none added or
changed** (`go.mod` untouched; `purego`/`x/sys` pre-date this task).
Fixtures: **none added to the repository** — model/GGUF artifacts live
outside the repo in temp storage, pinned by SHA-256 in the records.
Packages: **none created** (all Go changes are inside existing packages).

| File | Change | Reason (record §) |
|---|---|---|
| `src/compute/direct_stage.go` | Typed direct views + cached endianness probe | T44.2 §5 |
| `src/compute/simd_backend.go`, `simd_backend_part2.go` | SIMD read/write via typed views with decode fallback | T44.2 §5 |
| `src/compute/blas_backend_openblas.go` | OpenBLAS read/write via typed views with staged fallback | T44.2 §5 |
| `src/compute/cpu_reference_ops.go` | Typed reduction accumulation hook (≥1024 gate) | T44.2 §5 |
| `src/compute/staged_reference.go` | `accumulateReductionTyped`; same-shape hook with aliasing guards | T44.2 §5 |
| `src/compute/staged_elementwise_typed.go` (new) | Same-shape typed elementwise loop | T44.2 §5 |
| `src/compute/t442_typed_staging_test.go` (new) | Reference typed-path bit-parity tests (offsets, non-direct, broadcast, workers) | T44.2 §6 |
| `src/compute/simd_t442_typed_test.go` (new) | SIMD typed-view differential + concurrent-use tests | T44.2 §6 |
| `src/interop/hf_incremental_bench_t44_test.go` (new) | Env-gated pinned SmolLM2 incremental-KV timing harness with parity gate | T44.3 §3 |
| `src/inference/gguf_real_t44_test.go` (new) | Env-gated tied-GGUF loader rejection characterization | T44.3 §5 |
| `tools/pytorch-benchmark/smollm2_incremental_benchmark.py` (new) | PyTorch incremental-KV harness (separate file; retained full-forward harness unchanged) | T44.3 §3 |
| `tools/gotorch-benchmark/inputs-t44/` … `inputs-t444/` (new) | Raw benchmark/profile/log artifacts per workstream | T44.0–T44.4 records |
| `docs/internal/audit/TASK_44_AUDIT_T44.0.md`, `TASK_44_PERFORMANCE_T44.1.md`, `TASK_44_OPTIMIZATION_T44.2.md`, `TASK_44_PERFORMANCE_T44.3.md`, this record (new) | Evidence records | T44.0–T44.5 |
| `docs/public/guides/PERFORMANCE_BASELINES.md` | Additive TASK_44 clean series section (historical sections unchanged) | T44.5 |
| `docs/public/guides/CPU_COMPUTE.md`, `KNOWN_LIMITATIONS.md`, `README.md` | Registry-selection/staging clarifications; SmolLM2 KV qualification; GGUF tied limitation | T44.5 |
| `docs/internal/planning/TASK_44.md`, `TASK.md`, `ROADMAP.md`, `RELEASE_CHECKPOINTS.md`, `PERFORMANCE_PRIORITY_CROSSWALK.md`, `AGENTS.md` | Status synchronization only | T44.5 |

No other source, test, fixture, package, dependency, version, or release
file was changed by TASK_44.
