# TASK 12 Audit — T12.6 Performance Regression Policy

> Date: 2026-12-07
> Scope: TASK_12 / T12.6 regression policy: target-specific baselines and variance bands, stable runners/artifacts, hard correctness gates vs noisy performance signals, alerting with raw artifacts, allocation/memory tracking, tuning-change record.
> Status: T12.6 complete. Policy is implemented in `.github/scripts/compare-benchmarks.ps1` (JSON mode) and wired into the scheduled baseline workflow; thresholds below are the normative defaults.

Classification: Kanonik TASK.md: TASK_12 workstream row / TASK_12.md: T12.6 / Off-task: none.

## 1. Policy (normative defaults)

Inputs are `results.json` artifacts (schema `gotorch-benchmark/1`, T12.0) produced by the scheduled collector on native runners — one series per target (Windows AMD64, Linux AMD64, Linux ARM64). Baselines are **target-specific**: a result is only ever compared within the same OS/arch, Go version class, CPU class, and thread configuration recorded in its environment block.

| Signal | Hard regression (fail) | Warning (noisy, no fail) | Rationale |
|---|---|---|---|
| Wall time (median ns/op) | ≥ +10% **and** both sides CV ≤ 20% | ≥ +10% with any CV in (20%, 35%] → warning; any CV > 35% → inconclusive/noisy | Time is host-noise-sensitive; only trustworthy measurements may hard-fail. |
| Allocations/op | increase > +10% and strictly greater count | — (always hard) | Alloc counts are code-driven and stable across runs; CV does not gate them. |
| Bytes/op | increase > +10% | — (always hard) | Same stability argument as allocs. |
| CV% itself | — | reported in entries; >35% marks the measurement noisy | Prevents predictable flaky gates on loaded/shared runners. |

The 20%/35% CV bands are calibrated from observed collector data: in the T12.0 reference run (count=5), most benchmarks sat below 20% CV while a known noisy tail (cold-start 28.8%, full-compile-pipeline 25.4%, parallel-for 28.3%, quantize 34.9%, new-execution-plan 21.4%, worker-scaling-4 20.1%) would have flapped a naive threshold gate. Those benchmarks are warning-tier until their variance is understood, not silently exempt.

Exit codes (JSON mode): `0` pass, `3` noisy/inconclusive (workflow converts to a warning annotation, baseline **not** advanced), `2` hard regression (workflow job fails = the alert; baseline not advanced). Legacy summary.md mode keeps its previous semantics (exit 2 on regression or explicit CV breach; CV gate only when `-MaxCVPercent` is passed explicitly).

## 2. Stable runners, artifacts, and baseline advancement

- Baseline source of truth: the scheduled `benchmarks.yml` matrix on native runners (Windows AMD64 primary, Linux AMD64, Linux ARM64), weekly cron + manual dispatch. CI smoke benchmarks (`ci.yml`) are compile/smoke checks only and never feed baselines.
- Each run uploads `baseline-<os>-<arch>` (90-day retention) containing `benchmark.txt` (raw), `environment.txt`, `machine.json`, `results.json`, `summary.md`, per-package profiles, and now `compare-report.json` (schema `gotorch-benchmark-compare/1`) when a previous baseline existed.
- Baseline advancement is cache-based and conservative: the workflow restores the last `results.json` from cache, compares, and **only advances the cached baseline on a clean pass** (or bootstraps it on the first run). Hard regressions and noisy verdicts leave the previous baseline in place, so a regression keeps alerting instead of being absorbed.
- Alerting = the scheduled job failing on a hard verdict, with the compare report and both raw `results.json` artifacts attached for traceability (benchmark name, baseline/current medians, % change, CVs, allocation deltas, git heads of both sides).

## 3. Hard correctness gates stay separate

Performance comparison never gates correctness. Correctness remains hard-gated by the existing test suite (including differential-vs-reference checks before any benchmark timing, T12.1 protocol) in CI. The regression compare consumes only already-timed artifacts; a fast-but-wrong change fails tests first and never reaches a "performance improvement" verdict. Conversely, a correct-but-slow change fails only through the trusted-measurement path above — noisy hosts produce warnings (exit 3), not red jobs.

## 4. Tuning-change record

Material performance tuning must leave, in the same change: (a) before/after medians from the same runner class with raw artifacts referenced, (b) allocation deltas (the compare report covers this mechanically on the next scheduled run), and (c) a note in the relevant audit/record (the `TASK_12_AUDIT_T12.x.md` series and `PERFORMANCE_BASELINES.md` recorded-host refreshes with git head + dirty/clean labeling). The T12.2 measured-semantics change (pass benchmarks re-baselined after the clone-per-iteration fix) is the worked example: numbers changed because the measurement became honest, and the series break is declared in the audit rather than hidden.

## 5. Verification (fixture evidence)

Executed this session against the retained T12.0 collector artifact (`t12-full/results.json`):

| Case | Setup | Expected | Observed |
|---|---|---|---|
| Identical baseline/current | same file both sides | pass, exit 0 | exit 0, no hard regressions |
| Injected wall regression | `BenchmarkTensorCopy` medians ×1.5 (CV ≈13.7%, trusted) | hard regression | kind=regression, +50% |
| Injected allocation regression | `BenchmarkArenaAllocateRelease` allocs 2→6, bytes ×3 | hard alloc regression | kind=alloc-regression, +200% |
| Injected noisy regression | `BenchmarkBatchConstruction` ns ×1.3 with CV forced to 45% | warning only | kind=noisy-regression, verdict warn |
| Combined fixture | all three injections | verdict fail, exit 2, hard=2 warn=1 | exactly that; report JSON verdict=fail |
| Legacy summary mode | smoke-pre vs full-run summaries | runs, previous semantics | exit 2 with regression/CV tables (inputs differ in benchtime/count by construction; smoke only) |

Workflow YAML validated locally (`yaml.safe_load`); the cache/compare steps themselves are not exercisable outside GitHub Actions — residual risk recorded in section 6.

## 6. Residual risks and declared gaps

- The scheduled compare wiring (cache restore/save, marker-gated advancement) is validated by YAML parsing and by exercising the compare script locally, but has not executed on a GitHub runner in this session; first scheduled run after merge is its live test. If cache actions misbehave, baseline collection and artifact upload are unaffected (compare is guarded by file existence; upload uses `if: always()`).
- `compare-benchmarks.ps1` has no automated CI test; fixture verification above is manual evidence recorded here. A script test harness is backlog if the policy grows.
- Bands are uniform across targets by design (same policy everywhere); per-target tuning (e.g. wider bands for shared Linux runners) should be changed in the script defaults + this document together, with CV distributions from scheduled artifacts as evidence.
- Alerting is the scheduled job itself; there is no external notification wiring (chat/email) in this repo's workflows.

## 7. T12.6 checklist status

- [x] Establish target-specific baseline and variance bands. (Section 1; per-target series from the scheduled matrix, CV bands 20%/35% calibrated from observed distributions.)
- [x] Use stable benchmark runners/artifacts. (Native scheduled runners only; artifacts carry raw output + environment + machine snapshot + compare report.)
- [x] Separate hard correctness gates from noisy performance signals. (Section 3; exit-code separation 0/3/2.)
- [x] Alert on material regressions with raw artifact links. (Hard verdict fails the scheduled job; compare report + both raw results attached; baseline not advanced on failure.)
- [x] Track allocations and memory regressions in addition to wall time. (Hard allocs/op and B/op gates in JSON mode; peak-heap remains a sampled metric in artifacts, not a gate, per its documented limits.)
- [x] Keep a record of tuning changes and their trade-offs. (Section 4 protocol; worked example T12.2.)

Acceptance met: regressions are traceable end-to-end (raw artifact → compare report → job verdict, with git heads on both sides), and gates cannot fail unpredictably on noisy hosts because untrusted measurements downgrade to warnings by construction.
