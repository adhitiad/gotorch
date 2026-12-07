# TASK 13 Audit — T13.0 Production Baseline Audit

> Date: 2026-12-07
> Scope: evidence-based baseline audit for TASK_13 / T13.0 (CI, release scripts, support/SemVer policy, changelog, checksums, dependency/license inventory, supply chain, security review, fuzzing, stress, known limitations), feature-claims-to-evidence mapping, and critical/high blocker identification.
> Baseline: `main` at `a52ef259073bcdfcc9d5c67cec0ffff239139f89` (“docs: sinkronkan status TASK_11/TASK_12/TASK_18 dan format tabel TASK.md”). All inventory counts are from the tracked tree at that commit (`git ls-tree` / `git grep HEAD`); modified and untracked worktree files from other in-flight tasks are excluded and are not evidence for this baseline.
> Status: T13.0 complete (see checklist in section 7). T13.1–T13.8 remain open; no finding below is closed by this audit.

Classification: Kanonik TASK.md: TASK_13 workstream row (status “Planning complete; ongoing hardening remains”) / TASK_13.md: T13.0 / Off-task: none. Note: `P13` in TASK.md is the completed v1.0.0 production-readiness phase (`P13-001`–`P13-010` all checked) and is a different item from this continuous-hardening workstream; P13 completion is the baseline this audit measures, not TASK_13 completion.

Counterargument considered: fixing the F1 workflow default inside T13.0 (two lines, following the T12.0 F1 precedent for `benchmarks.yml`) was rejected. T13.0 acceptance is a referenced readiness report with an owner and remediation path per blocker; the branch-policy question underneath F1/F2 (which ref wins, and where that is decided) belongs to T13.6/T13.2, and the proving evidence (a scheduled run measuring `main`) belongs to the remediation task. Changing automation in the audit change would also collide with the unrelated dirty worktree from TASK_10/TASK_11.

## 1. Findings

Owner for every finding is the repository owner/project lead (`@adhitiad`, `.github/CODEOWNERS`, `community/GOVERNANCE.md`, `community/MAINTAINERS.md`: no additional maintainer team is currently declared). “Destination” is the sub-task that owns the fix and its verifying evidence.

| ID | Severity | Finding | Disposition |
|---|---|---|---|
| F1 | High | Scheduled stress evidence does not measure `main`: `.github/workflows/stress.yml` defaults both dispatch and the weekly cron fallback (`23 4 * * 1`) to ref `adhitiad_gpt`. Any scheduled stress result is therefore evidence about a non-main tree and cannot support a main-branch release claim. `benchmarks.yml` was already corrected to `main` in T12.0; `stress.yml` was not. | Open → T13.2. Remediation: default dispatch input and cron fallback ref to `main` (same pattern as `benchmarks.yml`), then record one scheduled/manual run on `main` as evidence. |
| F2 | Medium | Branch policy has drifted across surfaces: `CONTRIBUTING.md` and `.agent/rules/git-and-release.md` require `main` (owner instruction excepted), `AGENTS.md` adds the activated-workstream exception, `.agent/workflows/release-readiness.md` still describes promotion `adhitiad_gpt` → `main` and references `TASK_2.md`, `ci.yml` triggers on pushes to `main, adhitiad_gpt, gpu_gtorch/**, tpu_gtorch, npu_gtorch`, and `stress.yml` defaults to `adhitiad_gpt` (F1). | Open → T13.6. Remediation: one authoritative branch rule, then align agent instructions, workflow triggers/defaults, and `release-readiness.md` with it. |
| F3 | Medium | Security documentation understates fuzz coverage: the table in [SECURITY_REVIEW.md](../../../docs/public/guides/SECURITY_REVIEW.md) lists 10 targets in 5 packages, while the tracked tree at baseline contains 33 `Fuzz*` targets across 10 packages (`autograd` 3, `data` 3, `distributed` 4, `interop` 10, `tensor` 5, `quantization` 2, `compiler` 1, `compute` 1, `optim` 1, `shape` 1, `registry` 1). No listed target is missing; the table is incomplete. | Open → T13.1. Remediation: regenerate the table from the tracked targets (or state the count + package rule) and keep it in the same change as new fuzz targets. |
| F4 | Medium | Supply-chain provenance stops at checksums: [SUPPLY_CHAIN.md](../../../docs/public/guides/SUPPLY_CHAIN.md) states no binary signing, SLSA provenance attestation, or full SBOM is produced at this version; verification material is `SHA256SUMS`, `SOURCE_SHA256SUMS`, and `manifest.json` only. | Open → T13.4. Remediation: SBOM generation for module/build artifacts and evaluated signing/attestation without weakening reproducibility (`CGO_ENABLED=0`, `-trimpath`, `-buildvcs=false` stay mandatory). |
| F5 | Medium | Production distributed deployment is documented as unsupported, correctly but residually: authentication is an interface contract (no-op authenticator and in-memory transport are test-only) and collective engines are deterministic single-process simulations, per [SECURITY_REVIEW.md](../../../docs/public/guides/SECURITY_REVIEW.md) residual risks, [KNOWN_LIMITATIONS.md](../../../docs/public/guides/KNOWN_LIMITATIONS.md), and [SUPPORT_POLICY.md](../../../docs/public/guides/SUPPORT_POLICY.md) “What is not supported”. | Open → T13.1/T13.2. Not a release blocker for the library while the boundary stays labeled; becomes a blocker for any future production-serving claim. |
| F6 | Medium | Operational observability is almost absent from the core: no `log/slog`, OpenTelemetry, or Prometheus usage anywhere in tracked `src/`; the only structured-logging injection point is `app/serving` (`Logger *slog.Logger`). `src/profiler` is a bounded execution-plan profiler and `src/inspect` inspects bundles/environments — neither is operational telemetry. No runbook/incident-response document exists at baseline outside planning files (TASK_13/17/22). | Open → T13.7. Remediation: safe structured fields + correlation IDs, health/memory/concurrency/backend metrics surface, redaction/retention rules, runbooks; local library use must stay independent of hosted services. |
| F7 | Low | Changelog hygiene: `CHANGELOG.md` places `## [1.0.0] - 2026-12-01` first, then an `## Unreleased` section whose only content is a stale `0.1.2` sync note, then `## [0.1.2]`. `.github/scripts/generate-changelog.ps1` falls back to `Unreleased` when no tagged section matches, so the next tag risks publishing that stale note if the section is not moved/refreshed first. `gotorch.Version` (`1.0.0`, `gotorch.go`) and the `v1.0.0` tag are in sync at baseline. | Open → T13.8. Remediation: move `Unreleased` to the top with current content before the next tag. |
| F8 | Low | Governance facts are honest but thin: `.github/CODEOWNERS` assigns every area to the single owner (its header says to replace `@adhitiad` with a team when one exists) and lists `/security/`, a path that does not exist in the tracked tree; `.agent/rules/07-documentation-and-roadmap.md` and `.agent/workflows/release-readiness.md` still name `TASK_2.md` as the detailed canonical checklist whereas current practice is `TASK_**.md` mapped from `TASK.md`. `community/GOVERNANCE.md`/`MAINTAINERS.md` consistently state no maintainer team exists yet. | Open → T13.6. Remediation: area ownership as responsibilities (even if one person), remove/repair stale paths and stale `TASK_2.md` references in the same policy pass as F2. |

Blocker assessment: this static baseline audit found **no critical** blocker and one **high** finding (F1) that invalidates scheduled-stress evidence for `main` — it does not indicate a code defect. “No critical found” is a statement about documented/wired evidence at the baseline commit; it is not a security verdict, which requires the executable work in T13.1/T13.2. No release tag may be claimed from this audit; T13.8 remains the release gate.

## 2. Inventory (evidence at baseline commit)

### 2.1 CI and release automation

| Surface | State at baseline |
|---|---|
| `.github/workflows/ci.yml` | Push triggers include legacy branches (F2) plus `pull_request`. Jobs: native test matrix Windows AMD64 (`windows-latest`), Linux AMD64 (`ubuntu-latest`), Linux ARM64 (`ubuntu-24.04-arm`) with supply-chain verify, architecture check, `gofmt -l` on tracked files, `go list`, tests, required compiler tests, published examples, vet, OpenBLAS-tag build/vet/`CGO_ENABLED=0` checks, Linux-only race, benchmark smoke; separate `simd` (`GOEXPERIMENT=simd`) differential job and `accel-contract` job (TPU/NPU/GPU tags, hardware-free) on all three platforms; Linux AMD64 `openblas-bench` with a real installed library. |
| `.github/workflows/release.yml` | Triggered by immutable `v*` tags. Native verify matrix first (`verify-release.ps1`), documentation validation, SIMD experiment, accelerator contract checks; a `release-gate` job aggregates required checks and only then are artifacts built, release notes generated, and the GitHub release created with binaries, checksums, and manifest. |
| `.github/workflows/publish-go-module.yml` | Re-runs the native verify matrix and validates the SemVer tag before requesting the tag from `proxy.golang.org`, then smoke-tests module installation. |
| `.github/workflows/docs-validation.yml` | Runs `validate-docs.ps1` (links, one usage page per `src/` package and `cmd/`, package-doc and language-index coverage, public/private separation, planning-marker absence). For baseline commit `a52ef25…`: run `47765533733` completed `success`. |
| `.github/workflows/license-check.yml` | Path-filtered on `go.mod`/`go.sum`/`LICENSE` changes (PR + push to `main`): runs `verify-license.ps1`. |
| `.github/workflows/stress.yml` | Weekly cron + manual dispatch over the same 3-platform matrix for the `stress`-tagged suites in `src/distributed`, `src/memory`, `src/scheduler`. Ref defaults to `adhitiad_gpt` — see F1. |
| `.github/workflows/benchmarks.yml` | Weekly cron + dispatch, default ref `main` (corrected in T12.0); artifact retention 90 days. Scheduled baselines continue under the T12.6 policy. |
| `.github/scripts/verify-release.ps1` | Refuses a dirty worktree unless `-AllowDirty` (local only); checks installed Go == `go.mod`, `gotorch.Version` is SemVer, target matches runner, formatting; then `go list`, `go test ./... -count=1`, `go vet ./...`, required compiler/compute/profiler/runtime tests, supply-chain check, Linux race, `CGO_ENABLED=0 -trimpath` build, one binary per `cmd/`, published examples. |
| `.github/scripts/build-release-artifacts.ps1` + `generate-changelog.ps1` | Per-target `CGO_ENABLED=0 -trimpath -buildvcs=false` binaries under `bin/<os>-<arch>/`, `SHA256SUMS`, `SOURCE_SHA256SUMS` over tracked sources at the tag, `manifest.json` (version, tag, commit, Go version, targets, sizes/hashes), `RELEASE_NOTES.md` from the changelog section matching the tag (fallback `Unreleased` — see F7). |

Executable evidence recorded in this session (overlay runs on the dirty worktree, therefore **not** publishable release evidence): `validate-docs.ps1` passed and `verify-supply-chain.ps1 -AllowDirty` passed (“2 modul langsung, hash go.sum, hash lisensi dan batas impor sesuai”) on Go 1.27.4 / windows-amd64. For the baseline commit itself: Documentation validation run `47765533733` (`success`, head `a52ef25…`); Go CI run `47765533817` on the same head was still `in_progress` when checked during the audit and is not claimed as passed here — T13.8 must cite the concluded run.

### 2.2 Versions, compatibility, and support

- `gotorch.Version = "1.0.0"` in `gotorch.go`; tag `v1.0.0` exists and is immutable per policy; module path `github.com/adhitiad/gotorch` (a `v2` requires `/v2`).
- [API_STABILITY.md](../../../docs/public/guides/API_STABILITY.md): SemVer 2.0 rules, public-surface definition, compatibility classes (Supported / Experimental / Deprecated / Internal), breaking-change definition, ADR-0009 recorded. Accelerator packages are explicitly Experimental with build-tag behavior as contract.
- [SUPPORT_POLICY.md](../../../docs/public/guides/SUPPORT_POLICY.md): latest `v1.x` minor gets bug+security fixes; previous minor gets security fixes for 90 days; platforms Windows AMD64 primary, Linux AMD64/Linux ARM64 compatibility, native runners required before a tag; untagged/local builds unsupported.
- [KNOWN_LIMITATIONS.md](../../../docs/public/guides/KNOWN_LIMITATIONS.md) at baseline is the synchronization surface for maturity, compute/numerical, interop, distributed, and platform limits (used in section 3).

### 2.3 Supply chain and dependencies

- `go.mod` (Go 1.27.4): exactly 2 direct modules — `github.com/ebitengine/purego v0.11.3` (Apache-2.0, only imported under `-tags=gotorch_blas`) and `golang.org/x/sys v0.50.0` (BSD-3-Clause). No transitive third-party modules, no `replace`/`exclude`.
- [DEPENDENCIES.md](../../../docs/public/guides/DEPENDENCIES.md): inventory with `go.sum` hashes and license-file SHA-256 values; external OpenBLAS is user-supplied, never vendored or downloaded.
- `.github/scripts/verify-supply-chain.ps1`: rejects `replace`/`exclude`, enforces the recorded allowlist, `go mod verify`, license hashes, and the import boundary for default and `gotorch_blas` builds; runs in CI and in release verification. Limits are F4.

### 2.4 Security and reliability evidence

- [SECURITY.md](../../../docs/public/guides/SECURITY.md) + [SECURITY_REVIEW.md](../../../docs/public/guides/SECURITY_REVIEW.md): trust boundaries for model/interop parsers, tensor serialization, graph definitions, distributed wire format, membership/collectives; enforced limits (validate-before-allocate, checked shape math, bounded chunk reads, payload caps, trailing-byte rejection); residual risks are F5.
- Fuzzing: 33 tracked targets (F3 for the documentation gap). Harnesses bound input size and avoid network/filesystem per the review doc; regression seeds run as ordinary tests.
- Stress: tracked `stress`-tagged suites in `src/distributed`, `src/memory`, `src/scheduler` (Makefile `stress` target, default 20000 iterations); scheduled execution is F1.
- Security intake: `community/SECURITY.md` (GitHub private reporting, no fixed SLA while volunteer-maintained) referenced from [SUPPORT_POLICY.md](../../../docs/public/guides/SUPPORT_POLICY.md). Severity triage/disclosure/patch procedure beyond report intake is T13.1 work.
- Reliability mechanics in code (bounded pools/queues, cancellation, chunked reductions) are governed by `.agent/rules/03-compute-concurrency.md` and exercised by CI race tests on Linux; a release-critical leak/OOM matrix is T13.2 work, not claimed here.

### 2.5 Governance and contributor operations

- `CONTRIBUTING.md`: work targets `main`; ADR-before-implementation for fundamental contracts; docs/API checks (`validate-docs.ps1`, `go doc`); extension/model submission requirements (no sandbox claims, checksums ≠ authentication).
- `.github/CODEOWNERS`, `.github/PULL_REQUEST_TEMPLATE.md`, 8 issue templates (bug ×2 formats, feature ×2, documentation, performance, architecture proposal, config), and `community/` (CODE_OF_CONDUCT, GOVERNANCE, MAINTAINERS, RELEASE_PROCESS with an unchecked readiness checklist, SECURITY, SUPPORT, CONTRIBUTOR_RECOGNITION, DECISION_MAKING, PROJECT_OPERATIONS).
- ADRs `docs/public/adr/0001`–`0017` + index cover framework/CPU/distributed foundations, data/tokenizer, extension boundary, versioning (0009), supply chain (0010), accelerator selection (0011–0013), and the P18–P28 runtime/orchestration direction (0014–0016). Drift items are F2/F8.

## 3. Feature claims mapped to evidence and compatibility class (at baseline)

| Claim area | Class | Evidence at baseline | Boundary that must not be overstated |
|---|---|---|---|
| Core CPU framework (tensor, autograd, NN/optim, data/tokenizer, compiler, training/inference runtime, quantization subset, interop parsers, distributed contracts) | Supported within `v1.x` rules | `TASK.md` P0–P13 checked; native 3-platform CI definitions; published examples run in CI; API pages under `docs/public/api/`; 50 English usage pages | Support is per documented contract and published limits, not blanket “full compatibility” |
| Pure Go CPU kernels | Supported (mandatory reference) | Default build, `CGO_ENABLED=0` verified in CI/release scripts | Reference for all optimized paths; no vendor dependency |
| SIMD backend | Experimental, opt-in (`GOEXPERIMENT=simd`) | Architecture-isolated kernels + differential tests vs Pure Go in the CI `simd` job | Contiguous `float32`/`float64` add/sub/mul only (known limitations) |
| OpenBLAS adapter | Optional, build-tag gated (`-tags=gotorch_blas` + explicit library path) | Mock-ABI tests everywhere; real-library bench job on Linux AMD64 | User-supplied library; in-flight vendor calls are not context-interruptible |
| GPU package | Experimental (`gotorch_gpu`) | Hardware-free contract tests; accelerator evidence doc | Host-memory reference kernels on owned byte buffers; no physical GPU execution, no capability claim |
| TPU/NPU packages | Experimental (`gotorch_tpu`/`gotorch_npu`) | Hardware-free adapter/contract tests | Discovery/coverage/placement only; no kernel execution |
| Physical GPU/TPU/NPU execution | Unsupported (planned P15–P17) | `TASK.md` P15–P17 unchecked; known limitations | Requires native hardware runner evidence before any support claim (T13.5) |
| Distributed collectives/membership | Supported as local contracts; multi-process production unsupported | Contract tests, bounded wire decoding, residual-risk docs (F5) | No-op authenticator/in-memory transport are test-only |
| ONNX / Hugging Face / Safetensors parsing | Supported within published subsets | Bounded parsers, fuzz targets, compatibility manifests | Parsing ≠ model assembly or execution; read the subset tables, not the format name |
| GGUF / GPTQ / AWQ / EXL2 execution | No claim at baseline | No tracked GGUF/quantized-linear implementation at `a52ef25…` (related files exist only as uncommitted worktree overlay and are excluded) | TASK_14 owns this; overlay code must not be cited as baseline capability |
| `app/serving` | Transport/lifecycle boundary only | Serving contract + limitations doc | Does not load models or run generation; process-global readiness/rate-limit limits apply |
| Runtime orchestration, registry, advanced scheduling, fleet, polyglot adapters (P18–P28 / TASK_14–24) | Planned | `TASK.md` workstream table: “Planning added; implementation not started” (TASK_14 onward) | ADRs 0014–0016 are direction records, not implementations |

## 4. Changes made with this audit

- `docs/internal/planning/TASK_13.md`: T13.0 items ticked; header status updated. No other checklist in TASK_13 is ticked.
- No Go source, workflow, script, or published-doc change is made by T13.0. Findings F1–F8 are recorded with owner and destination sub-task (section 6) instead of being fixed silently inside the audit.

## 5. Reproduction (how to re-derive this baseline)

```powershell
git rev-parse HEAD   # expect a52ef259073bcdfcc9d5c67cec0ffff239139f89 for this report
git grep -h "func Fuzz" HEAD -- "src/*/*_test.go" | Measure-Object -Line   # 33
powershell -NoProfile -File .github/scripts/validate-docs.ps1
powershell -NoProfile -File .github/scripts/verify-supply-chain.ps1 -AllowDirty   # overlay-tolerant local form
gh run view 47765533733 --json headSha,status,conclusion   # docs validation for the baseline commit
```

Publishable executable evidence for a tag still requires a clean tree and the concluded native matrix (T13.8); the two local runs above were made on a dirty worktree and are labeled overlay evidence.

## 6. Backlog mapping (not T13.0)

| Item | Destination |
|---|---|
| F1 scheduled-stress ref → `main` + one recorded scheduled run | T13.2 |
| F3 fuzz table regeneration; threat models per parser; intake/triage/disclosure procedure; dependency vuln/license cadence | T13.1 |
| F5 authenticated transport + multi-process collective evidence before any production distributed claim | T13.1/T13.2 |
| Reliability matrix: load/reload/inference concurrency, checkpoint recovery, disk-full/OOM/cancellation paths, leak cleanup checks | T13.2 |
| Compatibility enforcement in practice: schema-version fixtures per format, experimental promotion/removal procedure exercised on a real change | T13.3 |
| F4 SBOM + signing/attestation evaluation; immutable-tag protection audit | T13.4 |
| Support-matrix re-verification against build tags/native CI (incl. physical-hardware evidence gate for P15–P17) | T13.5 |
| F2/F8 single branch policy + agent-instruction sync; CODEOWNERS area responsibilities; stale path/reference cleanup | T13.6 |
| F6 structured logging/metrics/retention/redaction + operational runbooks | T13.7 |
| F7 changelog `Unreleased` placement; full release gate on a clean tree with concluded CI runs cited by ID | T13.8 |

## 7. T13.0 checklist status

- [x] Audit main CI, release scripts, support policy, SemVer, changelog, checksum, dependency/license inventory, supply-chain policy, security review, fuzzing, stress tests, and current known limitations. Evidence: section 2.
- [x] Map all current feature claims to evidence and compatibility class. Evidence: section 3.
- [x] Identify critical/high security, reliability, data-integrity, and release blockers. Evidence: section 1 (no critical found by this static audit; F1 high reliability-evidence finding; F5 bounds production distributed claims).
- [x] Check that published docs and actual code/tests are synchronized. Evidence: sections 1–3 (drift recorded as F2, F3, F7, F8 rather than silently aligned).
- [x] Establish an owner and remediation path for each release blocker. Evidence: section 1 disposition column (owner `@adhitiad` per CODEOWNERS/GOVERNANCE for all findings; destination sub-task per finding) and section 6.

Acceptance met: this report references exact source/docs/workflow evidence at commit `a52ef259073bcdfcc9d5c67cec0ffff239139f89`, records unresolved risk (F1–F8), and claims nothing about executable release readiness beyond the cited runs.
