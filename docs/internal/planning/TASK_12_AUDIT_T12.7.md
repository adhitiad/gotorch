# TASK 12 Audit — T12.7 Reporting and Public Evidence

> Date: 2026-12-07
> Scope: TASK_12 / T12.7 reporting: methodology and exact support matrix publication, environment/version/device/thread/dtype/precision/batch/sequence/build-flag completeness, Markdown + machine-readable JSON reports, measured-vs-projected labeling, README/docs claims discipline.
> Status: T12.7 complete. With this audit, T12.0–T12.7 are all complete; the TASK_12 Definition of Done is addressed item by item in section 4.

Classification: Kanonik TASK.md: TASK_12 workstream row / TASK_12.md: T12.7 / Off-task: none.

## 1. What was added

- **Regenerable report generator:** `.github/scripts/generate-performance-report.ps1` merges collector `results.json` artifacts (Go reference series, optional Go SIMD series) with the PyTorch harness output into:
  - `tools/pytorch-benchmark/performance-report.json` (schema `gotorch-performance-report/1`): sources with collection time, git head, and dirty flags; claim labels; support matrix; comparative rows with per-workload medians, compile status, and Go/PyTorch ratios.
  - `tools/pytorch-benchmark/performance-report.md`: the human-readable rendering of the same data (sources table, comparative medians, support matrix, regeneration commands).
- **Retained raw inputs in-repo:** `tools/pytorch-benchmark/inputs/go-reference-results.json` (T12.0 collector run, 2026-12-07T05:31Z, git_dirty=true) and `go-simd-results.json` (SIMD collector run, 2026-12-07T06:29Z, git_dirty=true), plus the harness's own `results.json`. Regeneration from these inputs was executed this session and produced the reports above byte-for-byte from the same sources (modulo the generated timestamp).
- **Public evidence:** `PERFORMANCE_BASELINES.md` gained an "External comparison (PyTorch, CPU)" section whose table is copied from the generated report (same medians, same n/a cells where the collector subset has no series, same failed-compile annotation), plus the regression-gate section from T12.6. The Go series are labeled interim dirty-tree snapshots in both places; a clean-tree regeneration is required before they are quoted as publishable baselines.
- **README audit:** searched for performance/speed/benchmark/comparison claims — none exist; nothing required correction. Rule going forward (recorded here): performance statements in README/docs may only restate medians from a generated report whose sources are retained and labeled.

## 2. Completeness against the checklist axes

| Required axis | Where recorded |
|---|---|
| Environment | Collector `environment.txt` + `machine.json` per artifact; report sources block carries collected_utc/git head/dirty |
| Versions | Go version in collector environment; Python/PyTorch versions in harness JSON environment block |
| Device / driver | CPU model + logical processors in collector environment; PyTorch JSON records `cuda_available=false` (no GPU device/driver exists on the reference host — declared, not omitted) |
| Threads | `gomaxprocs_env` + `machine.json` gomaxprocs (Go); `threads=1` recorded in harness config/environment (PyTorch) |
| Dtype / precision | Encoded in benchmark/workload names throughout (f32/f64, quantize formats) |
| Batch / sequence length | Encoded in benchmark names (batch=, seq=, n=, prompt/new-token axes in T12.4) |
| Build flags | `build_tags`, `GOFLAGS`, `GOEXPERIMENT`, `GOAMD64`, `CGO_ENABLED`, OpenBLAS library path in collector environment; harness reports interpreter/torch build (CPU wheel) |

## 3. Claim labeling

Every number in the generated report and the public section is labeled by the report's `claim_labels` block: **measured** = median of recorded samples on the recorded host/configuration (ratios are quotients of medians); **unsupported** = configurations marked unsupported/failed have no measured value and must not be interpolated (compiler-probe compile failures, GPU, OpenBLAS pairing, SIMD where no series exists); **projections** = none exist in this report. The public section repeats the failed-compile annotation inline so it cannot be quoted without it.

## 4. TASK_12 Definition of Done — item by item

| DoD item | Evidence |
|---|---|
| Stable suite covers tensor, CPU, compiler, training, inference, LLM, data, distributed where implemented | T12.1 compute/tensor, T12.2 compiler+corpus, T12.3 training+checkpoint, T12.4 inference (load/generate/queue/preprocess/KV), data benchmarks in T12.0 inventory, distributed transport/checkpoint/scaling in T12.3 |
| External comparison uses identical workloads and pinned environments | T12.5 harness: exact-math workloads verified vs float64, pinned torch wheel + recorded environment; decoder explicitly shape-equivalent-approximate |
| Correctness and model-quality checks precede performance claims | Differential checks before timing (T12.1–T12.4), convergence/fidelity gates (T12.3 epochs-to-target + final loss; T12.4 logit-diff fidelity per format) |
| Raw data, scripts, metadata, results retained | Collector artifacts per run; `tools/pytorch-benchmark/results.json` + inputs + generated reports retained in-repo; session temp raw outputs recorded per audit |
| Regression policy is reproducible and target-specific | T12.6: per-target series on native runners, CV bands 20%/35%, allocation hard gates, exit-code separation, cache-advanced baselines |
| README and published performance statements are evidence-backed | README has no performance claims (audited); public baselines/comparison sections restate only generated-report medians with dirty-tree and failed-compile labels |

## 5. Commands run and raw evidence

```powershell
$env:GOEXPERIMENT='simd'; pwsh -NoProfile -File .github/scripts/collect-benchmarks.ps1 -OutputDir <temp>/t12_7_simd -Benchtime 200ms -Count 5
pwsh -NoProfile -File .github/scripts/generate-performance-report.ps1 `
  -GoReference tools/pytorch-benchmark/inputs/go-reference-results.json `
  -GoSIMD tools/pytorch-benchmark/inputs/go-simd-results.json `
  -PyTorch tools/pytorch-benchmark/results.json `
  -OutputJson tools/pytorch-benchmark/performance-report.json `
  -OutputMd tools/pytorch-benchmark/performance-report.md
pwsh -NoProfile -File .github/scripts/validate-docs.ps1
```

Generator defects found and fixed during verification: a PowerShell case-insensitive variable collision (`$goSimd` vs parameter `$GoSIMD`) and locale-dependent number formatting (now invariant). Both fixes are in the committed script; the first generated report above is the post-fix output.

Residual honesty notes: (1) both Go input series are dirty-tree snapshots (git head `7bff2dc…`, uncommitted T12 work in the tree) — labeled in the report and in the public section; a clean-tree regeneration after commit is the publishable refresh. (2) The report's Go columns inherit the collector's name-filter subset, so relu/reduction/matmul-256/decoder Go cells are n/a there even though targeted session measurements exist in the T12.1/T12.4/T12.5 audits — the public table keeps the n/a rather than mixing provenance. (3) The generator script has no automated test; its verification is the executed regeneration recorded here.

## 6. T12.7 checklist status

- [x] Publish benchmark methodology and exact support matrix. (PERFORMANCE_BASELINES.md method + generated report support matrix.)
- [x] Include environment, versions, device, driver, threads, dtype, precision, batch, sequence length, and build flags. (Section 2 mapping; driver axis recorded as absent/CPU-only where true.)
- [x] Generate Markdown and machine-readable JSON reports. (`performance-report.md` + `.json`, schema `gotorch-performance-report/1`.)
- [x] Distinguish measured facts, projections, unsupported configurations, and estimates. (`claim_labels` block; projections: none; unsupported/failed explicit per row.)
- [x] Update performance claims in README/docs only from reviewed reports. (README audited clean; public sections restate generated-report medians with caveats.)

Acceptance met: reports regenerate from retained raw data (section 5 commands against `tools/pytorch-benchmark/inputs/`), and contain no unsupported framework-level superiority claims — the comparative table is presented with equivalence classes, failed cases, and host/configuration labels attached to every number.
