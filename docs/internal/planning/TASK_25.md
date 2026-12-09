# TASK 25 — Release Stabilization & Repository Consistency

> **Status:** In progress. T25.0–T25.3 and T25.4.0–T25.4.7 are verified; candidate `v0.2.7-rc.1` passed the full automated pipeline end-to-end on 2026-12-09 (see [CANDIDATE_RELEASE_REPORT.md](../../../docs/release/CANDIDATE_RELEASE_REPORT.md) and §6). T25.3.5 was closed by GitHub API read-back of the repository About description on 2026-12-09. T25.5 completed 2026-12-09 (ONNX executor lifecycle hardening). T25.6–T25.8 remain open.
> **Target branch:** main
> **Module baseline:** v0.2.6 (the retracted v1.0.0 tag is not the current module version; pin `v0.2.6` or later explicitly — `@latest` still resolves to `v1.0.0`, audit anomaly A1).
> **Canonical owner:** this file. README.md and README.id.md contain only a short status statement and a link here.

## 1. Objective

Bring the repository to a coherent, verifiable release-stabilization state. This task reconciles source and test evidence with P0–P28, detailed TASK_14–TASK_24 workstreams, public support documentation, repository instructions, README metadata, SemVer/release processes, and CI.

T25 is a release and repository-consistency workstream, not a new implementation phase and not a claim that every subsystem is production-ready. The P18–P28 crosswalk is maintained in [TASK.md](TASK.md); the detailed implementation and qualification checklists remain in TASK_14–TASK_24.

## 2. Checklist rules

- `[x]` means the item has source/documentation evidence and the relevant verification passed at the stated scope.
- `[ ]` means implementation, evidence, review, or verification is still open. A skipped CI job is not a pass.
- Local, loopback, process, WSL2, synthetic-fixture, and smoke-benchmark evidence must not be promoted into physical multi-host, real-checkpoint, or cross-platform qualification claims.
- A documentation-only correction does not make an implementation capability complete.
- The README files must link to this task rather than maintaining a competing T25 checklist.

## 3. Canonical P18–P28 workstream crosswalk

| Phase | Detailed workstream | Phase checks | Open boundary |
|---|---|---:|---|
| P18 | [TASK_14](TASK_14.md) | 9/9 | GGUF/ONNX are bounded subsets; complete GPTQ/AWQ/EXL2 checkpoint execution is not implemented. |
| P19 | [TASK_15](TASK_15.md) | 8/8 | Mapped storage and budgets have explicit limits; temporary autograd allocations are not all budgeted. |
| P20 | [TASK_16](TASK_16.md) | 8/8 | Workflow/RAG is bounded; no built-in general-purpose embedding model is implied. |
| P21 | [TASK_17](TASK_17.md) | 7/8 | Separate-physical-host gateway and remote-worker authentication/transport-security qualification remain open. |
| P22 | [TASK_18](TASK_18.md) | 5/8 | Separate-host integration, real quantized GGUF quality, and final owner sign-off remain open. |
| P23 | [TASK_19](TASK_19.md) | 8/8 | Local filesystem provider is implemented; no hosted registry service is claimed. |
| P24 | [TASK_20](TASK_20.md) | 7/8 | Comparable benchmark evidence across all supported platforms remains open. |
| P25 | [TASK_21](TASK_21.md) | 8/8 | Observability and SLO examples are implemented for the declared scope. |
| P26 | [TASK_22](TASK_22.md) | 8/8 | Governance components are implemented; applications still own external persistence/secret-provider integration. |
| P27 | [TASK_23](TASK_23.md) | 7/8 | Separate-physical-host fleet lifecycle qualification remains open. |
| P28 | [TASK_24](TASK_24.md) | 8/8 | Python fixture/export tooling and optional Rust rank-2 matmul worker; Rust evidence is Windows AMD64 only. |

Phase-level total: **83/89 checked**, with six open gates: P21-008, P22-005, P22-006, P22-008, P24-008, and P27-008. Workstream files contain the source-level acceptance evidence and must remain consistent with these phase statuses.

## 4. Release-stabilization checklist

### T25.0 — Dispatch test semantics and regression coverage

- [x] Dispatch tests assert stable semantic results rather than backend-specific ordering where ordering is not contractual.
- [x] Regression tests pass on Linux AMD64 and Linux ARM64 for the repaired semantics.
- [x] The relevant package tests are included in ordinary Go CI.

### T25.1 — Python fixture, manifest, digest, and runtime compatibility

- [x] The tokenizer fixture has canonical LF bytes (226 bytes) and its SHA-256 matches the manifest and tokenizer metadata.
- [x] `.gitattributes` and explicit LF export behavior preserve byte-identical fixture output across Windows and Linux.
- [x] A CRLF regression test verifies the exporter does not introduce platform-dependent fixture bytes.

### T25.2 — Windows formatting and native release verification

- [x] Replace the prior all-files `gofmt` invocation that exceeded the Windows command-line argument limit with the bounded formatter.
- [x] The shared release-verification script is invoked by native CI on Windows AMD64, Linux AMD64, and Linux ARM64.
- [x] Native CI run [#322](https://github.com/adhitiad/gotorch/actions/runs/48256229577) passed all native test, SIMD, accelerator-contract, and OpenBLAS jobs on commit `444e542`; the API compatibility gate was skipped because this was a push event.

### T25.3 — Documentation, audit evidence, and roadmap synchronization

**All child items are complete, including the GitHub repository metadata reconciliation in T25.3.5.**

- [x] **T25.3.0 — GitDiagram architecture review.** Embed the GitDiagram preview in the public Architecture Guide and state that it is sampled/inferred, not a source of truth. At review it showed 26 components and 24 connections; source evidence existed for 14 connections.
- [x] **T25.3.1 — Registry audit evidence.** Add [T19.0 audit](../audit/TASK_19_AUDIT_T19.0.md) based on source, tests, manifest/provider, integrity verification, resolver, and lifecycle implementation. Explicitly state that the local filesystem provider is not a hosted registry.
- [x] **T25.3.2 — Polyglot audit evidence.** Add the consolidated [T24.0–T24.7 audit](../audit/TASK_24_AUDIT_T24.0_T24.7.md), with source/test evidence, pins, bounded operation scope, platform and security limits.
- [x] **T25.3.3 — Architecture documentation correction.** Separate implemented subsets, experimental/narrow integrations, and unqualified capabilities. Do not describe GGUF, ONNX, RAG, gateway, fleet, or distributed contracts as wholly planned.
- [x] **T25.3.4 — Canonical roadmap synchronization.** Create this TASK_25 plan, remove duplicate T25 checklists from README files, add the P18–P28 ↔ TASK_14–TASK_24 crosswalk, correct stale task status headers, reconcile P24-008 with TASK_20 T20.7, and fix Python/Rust capability evidence mismatches.
- [x] **T25.3.5 — Repository metadata synchronization.** Source-controlled TASK.md, AGENTS.md, README.md, README.id.md, and public architecture/interoperability guides are synchronized. The GitHub repository About description was updated by the owner and read back via the GitHub API on 2026-12-09 (repository `updated_at` 2026-12-09T08:30:48Z); the saved description matches the proposed text exactly ("Go-native deep learning and numerical computing framework with a Pure Go CPU reference path, optional SIMD/OpenBLAS acceleration, bounded GGUF/ONNX support, and experimental runtime, gateway, registry, fleet, and polyglot integrations.") and no longer advertises the retracted v1.0.0 release. Read-back evidence is recorded in the T25.4.0 audit (anomaly A10) and re-verified during T25.4.2.
- [x] **T25.3.6 — Documentation verification.** The documentation validator passed relative-link, API-doc-coverage, and YAML checks in [run #211](https://github.com/adhitiad/gotorch/actions/runs/48259850568). The full Go CI matrix passed in [run #325](https://github.com/adhitiad/gotorch/actions/runs/48259850646) on `055b1ef`; native Windows AMD64, Linux AMD64, Linux ARM64, SIMD, accelerator-contract, OpenBLAS and benchmark smoke jobs passed. The PR-only API compatibility gate was skipped on push and is not counted as a pass. The phase/workstream checklist reconciliation is recorded below.

### T25.4 — SemVer, tag integrity, and release pipeline

Sequential sub-tasks: T25.4.0 (audit) is the evidence base, T25.4.1 (policy) decides from that evidence, and T25.4.2 (reconciliation) implements the decisions. No tag or history change is made before the T25.4.0 audit is approved.

- [x] **T25.4.0 — Version-history audit.** [VERSION_AUDIT.md](../../../docs/release/VERSION_AUDIT.md) (2026-12-09) reconciles every version across Git tags (local, remote, dangling objects), GitHub Releases (none exist, including drafts), the Go module proxy and checksum database (five published versions), `CHANGELOG.md`, and `gotorch.Version`. Headline findings: the `retract v1.0.0` directive in the semver-lower `v0.2.5` does not redirect `@latest`/upgrade resolution (anomaly A1); the sole surviving remote tag `v0.2.5` points at a commit whose tag-triggered workflows failed on all native platforms (A2); no GitHub Release has ever been created because the publish job runs without a checkout (A3). The audit is read-only and changes no tag or history.
- [x] **T25.4.1 — Versioning policy and single source of truth.** [VERSIONING.md](../../../docs/release/VERSIONING.md) (2026-12-09) establishes the root `VERSION` file as the only source of truth: `gotorch.Version` and the `Makefile` default are validated mirrors, `BASE_REF` is the last supported release tag (a distinct concept), tags are `v`+`VERSION` and immutable, build metadata is not part of version identity, development form (`<core>-dev`) is never taggable, major ≥2 requires the `/vN` module path validated against `VERSION`, and a retracting successor must exceed the retracted version (audit A1). Enforcement: `.github/scripts/check-version-consistency.ps1`, wired into the CI `version-consistency` job, the `verify-release.ps1` preflight on every native/tag path, the root Go test `TestVersionMatchesVersionFile`, and `make version-check`. The tree is seeded in development form (`0.2.5-dev`, matching const and Makefile); choosing the next release number is deferred to T25.4.2.
- [x] **T25.4.2 — Reconciliation implementation.** Choose the next release number (including semver ordering against the retracted `v1.0.0` and the proxy publication list), move `VERSION` from development form to the exact release form in the release-prep commit, fix the release publish job, synchronize changelog and status documents (including the stale `check-api-compat.ps1` default base ref and the T25.3.5 closure), and run the complete tag-triggered release workflow on the declared native platform matrix before declaring a release ready. Verify release notes, checksums, provenance, and tag-to-commit identity agree on the new tag, and read back proxy/checksum-database/GitHub Release evidence instead of assuming it.
- [x] **T25.4.3 — Signed annotated release tags.** [TAG_SIGNING.md](../../../docs/release/TAG_SIGNING.md) (2026-12-09) mandates SSH-ed25519 signed annotated tags for every new release: the trusted signer list is `.github/signing-keys/allowed_signers` (single active owner signer, fingerprint recorded in the policy), `.github/scripts/verify-tag-signature.ps1` fail-closes on unsigned, lightweight, missing, or untrusted-signer tags, and the `Tag signature` CI job gates both tag-triggered workflows before artifacts or proxy publication. Historical tags are documented as unsigned/unverifiable and are neither moved nor re-signed. Completes when the signed `v0.2.6` tag passes that job in the tag-triggered workflows.
- [x] **T25.4.4 — Release workflow hardening.** [RELEASE_VALIDATION.md](../../../docs/release/RELEASE_VALIDATION.md) (2026-12-09) makes `validate-release` the first job in both tag-triggered workflows (`release.yml`, `publish-go-module.yml`): `.github/scripts/validate-release-tag.ps1` fail-closes on invalid tag format/prefix, unsigned or lightweight tags, untrusted signers, tag≠`VERSION`, `gotorch.Version`/`Makefile` drift, module-path/major mismatch, reused numbers, dev-form tagging, missing or mismatched target commit (`ExpectedSha`/`HEAD` pinning), commits outside the allowed `main` ancestry, dirty trees, and mid-validation commit changes; downstream testing/build/publication jobs all `needs` the gate and the artifacts job checks out the validated SHA explicitly. Every scenario is covered by `.github/scripts/test-validate-release-tag.ps1` against a disposable clone. The former `Tag signature` job is subsumed by this gate (same signature script inside). Exercised locally by the 12-scenario harness (all pass, 2026-12-09); the first tag-triggered run of the new gate is the next release tag after this change.
- [x] **T25.4.5 — Native/SIMD/fixture/docs pipeline hardening.** [PLATFORM_COMPATIBILITY.md](../../../docs/release/PLATFORM_COMPATIBILITY.md), [BACKEND_VALIDATION.md](../../../docs/release/BACKEND_VALIDATION.md), and [TEST_FIXTURES.md](../../../docs/release/TEST_FIXTURES.md) (2026-12-09) audit every release-pipeline failure found by T25.4.0–T25.4.2 (fixture CRLF/version drift, Windows formatter invocation, dispatch-test semantics, broken docs link, asset-name collision on publish) with root causes and resolutions; no workflow uses `continue-on-error`; cross-builds (windows/linux amd64+arm64, CGO on/off), SIMD differential suites, OpenBLAS-tag compilation, and published examples are evidenced per platform from the `030aaf6` CI runs plus local matrix checks. The release publish job now stages uniquely named assets (`<cmd>-<target>`) with a rewritten `SHA256SUMS` so uploads cannot collide across platforms. Completes when the remediated `v0.2.6` GitHub Release and the post-change CI matrix are read back. Completed 2026-12-09: the remediated release exists with 34 assets (see §6), and the post-change matrix is the CI evidence recorded there.
- [x] **T25.4.6 — Supply-chain verification.** [SUPPLY_CHAIN_SECURITY.md](../../../docs/release/SUPPLY_CHAIN_SECURITY.md) (2026-12-09) verifies the `v0.2.6` bundle end-to-end: `SHA256SUMS` (32 entries) matches the published assets including a downloaded spot-check, `manifest.json` binds tag/commit/Go version/targets, `SOURCE_SHA256SUMS` matches 1962 files at the tag commit, the SPDX 2.3 SBOM parses with all required fields and lists both direct dependencies with licenses/PURLs (OSV query on 2026-12-09: zero advisories for `purego v0.11.3` and `x/sys v0.50.0`), GitHub Artifact Attestations verify for sampled binaries and the SBOM via `gh attestation verify`, and a one-byte tamper test proves checksum detection. The publish-job asset-name collision that blocked the automated GitHub Release upload was remediated from the attested workflow bundle without moving the signed tag, and the workflow staging fix prevents recurrence.
- [x] **T25.4.7 — Candidate release end-to-end.** [CANDIDATE_RELEASE_REPORT.md](../../../docs/release/CANDIDATE_RELEASE_REPORT.md) (2026-12-09) records the full-chain proof on candidate `v0.2.7-rc.1` (signed tag `c5fa948` on `fac2ba1`): both tag-triggered workflows succeeded completely including the new `validate-release` gate and the automated GitHub Release publish job (34 assets, `prerelease=true`, notes byte-identical to the changelog section, `latest` still `v0.2.6`); the candidate is on `proxy.golang.org` with matching Origin and sumdb records; a separate consumer project installed and ran against `v0.2.7-rc.1` from the proxy alone; and downloaded release assets pass `sha256sum -c` (32/32) plus independent `gh attestation verify`. API compatibility vs `v0.2.6` differs only in the `Version` constant. Decision recorded: GO for preparing stable `v0.2.7` as its own subsequent release step; no stable publication was made by the candidate, and no P0 pipeline blocker remains (T25.5–T25.8 stay open and are not candidate blockers).

### T25.5 — ONNX executor ownership and repeated-run lifecycle

- [x] Test executor output ownership, aliasing, mutation, and caller-close semantics. Completed 2026-12-09: the audit found per-Run retain leaks, output aliasing of executor-internal handles, and stale cross-run state in `ONNXExecutor`; the fix (per-run value store with guaranteed cleanup, caller-owned retained outputs, terminal idempotent `Close`) plus [ONNX_EXECUTOR_LIFECYCLE.md](../../../docs/runtime/ONNX_EXECUTOR_LIFECYCLE.md) and the lifecycle suite in `src/interop/onnx_lifecycle_test.go` cover output isolation, caller-close independence, retain/release balance via counting storage, and post-Close output validity.
- [x] Add repeated `Run` and `Close` lifecycle tests, including failure and cancellation paths. Completed 2026-12-09: repeated runs (including 100-run bounded-memory test and 20× create/destroy), shape-failure and context-cancellation recovery, concurrent runs, and concurrent Close are all covered by the lifecycle suite; local repeated-run heap delta after GC was negative (−248928 bytes over 100 × 256 KiB runs). Local `-race` linking is unavailable on this Windows host (zig cc lacks the `synchronization` import library); the Linux race job in `verify-release.ps1` is the race evidence path and is recorded as such in the lifecycle doc.
- [x] Document any unsupported ownership or re-entrancy behavior. Completed 2026-12-09: [ONNX_EXECUTOR_LIFECYCLE.md](../../../docs/runtime/ONNX_EXECUTOR_LIFECYCLE.md) states the contract explicitly — thread-safe but serialized single-flight execution, caller-owned model/initializer lifetimes, backend sequential-safety requirement, and terminal Close semantics — matching the implementation.

### T25.6 — Batched ONNX MatMul backend compatibility and fallback

- [ ] Define backend capability matching for the batched MatMul shapes/layouts used by ONNX.
- [ ] Verify behavior when SIMD/OpenBLAS support rank-2 inputs but the executor receives a batched rank-3 tensor.
- [ ] Provide an explicit reference fallback or a deterministic unsupported-operation error; never silently dispatch an incompatible backend.

### T25.7 — Native Rust worker verification and float64 conformance

- [ ] Build and execute the optional Rust worker natively on each platform that will be advertised.
- [ ] Record float32 benchmark results separately from float64 differential/parity results.
- [ ] Validate protocol, TLS-terminating proxy deployment assumptions, worker failure handling, and Pure Go fallback.
- [ ] Do not infer Linux/ARM64 support from a Windows AMD64 build or Go-core CI.

### T25.8 — Final cross-platform release-readiness review

- [ ] Reconcile all task checklists, audit evidence, public compatibility matrices, README metadata, module version, tags, and GitHub repository description.
- [ ] Verify native Windows AMD64, Linux AMD64, and Linux ARM64 CI plus required SIMD, accelerator-contract, optional BLAS, docs, and release-gate jobs.
- [ ] Record any skipped PR-only or hardware/host-dependent checks as open rather than passing.
- [ ] Obtain maintainer sign-off and publish the release only after the applicable exit gates pass.

## 5. Capability boundaries relevant to release readiness

- **Go version/module:** module version is `v0.2.6`; the retracted `v1.0.0` tag is not the current usable module baseline, and `@latest` still resolves to it (explicit pinning required, audit A1).
- **CPU:** Pure Go is the required reference path. SIMD is experimental and limited to contiguous float32/float64 add/subtract/multiply. OpenBLAS is optional and limited to documented CBLAS/LAPACK operations.
- **Accelerators:** GPU is a host-memory reference path; TPU/NPU packages are adapter/placement contracts. No physical GPU, TPU, or NPU kernel execution is claimed.
- **Model formats:** GGUF and ONNX have bounded, explicit subsets. GPTQ/AWQ/EXL2 dequantization components exist, but full quantized checkpoint assembly/forward execution is not claimed. No general PyTorch API or Python pickle compatibility is provided.
- **RAG/workflow:** workflow and retrieval foundations exist; embedding execution depends on a configured implementation. In-process tools are not security sandboxes.
- **Gateway/fleet/distributed:** local and process-level evidence exists, but separate-physical-host gateway/fleet qualification and production multi-node distributed training are not established.
- **Polyglot:** Python tooling exports a synthetic fixture, not a pretrained model or an integrated Python training runtime. The Rust worker is optional rank-2 float32/float64 matmul; performance measurement is float32 on Windows AMD64 and float64 is differential-verified only.

## 6. Verification record

- **Final Go CI:** [run #325](https://github.com/adhitiad/gotorch/actions/runs/48259850646), commit `055b1efc51d04e3bbd80fe638d21c823e3680eb3`, completed successfully. Native Windows AMD64, Linux AMD64, Linux ARM64, SIMD (all three platform targets), accelerator-contract (all three platform targets), OpenBLAS build/vet without and with CGo, OpenBLAS benchmark, published examples, and Linux AMD64 compute/training/data benchmark smoke jobs passed. API compatibility gate was skipped on push (PR-only).
- **Final documentation validation:** [run #211](https://github.com/adhitiad/gotorch/actions/runs/48259850568), same commit, completed successfully. Relative Markdown links, API documentation coverage, and YAML validation all passed.
- **Phase checklist reconciliation:** P18–P28 phase-level checklist contains 89 items: 83 checked, six open (P21-008; P22-005/006/008; P24-008; P27-008).
- **Detailed workstream reconciliation:** TASK_14–TASK_24 contains 457 checkboxes: 450 checked and seven open — TASK_17 (2), TASK_18 (2), TASK_20 (1), TASK_23 (2). Workstream-level definitions of done contain additional gates, so this count is not expected to equal the phase count.
- **Repository metadata (resolved):** T25.3.5 is closed. The owner updated the GitHub About description and it was read back via the API on 2026-12-09 (`updated_at` 2026-12-09T08:30:48Z) matching the proposed text in T25.3.5 exactly; it no longer advertises the retracted `v1.0.0` release.
- **Release v0.2.6 (T25.4.2–T25.4.6):** signed annotated tag `v0.2.6` (object `b777996b1b7790cb87745446ae3a0c4eb7e3471c`) on commit `030aaf67efde85e9de3001c954e575eee0d8dd4b`. Main CI on that commit passed fully ([Go CI #48267622435](https://github.com/adhitiad/gotorch/actions/runs/48267622435), including the new `Version consistency` job; documentation validation `48267622471` also passed). The tag-triggered publish workflow ([run #48268621343](https://github.com/adhitiad/gotorch/actions/runs/48268621343)) succeeded completely (verify matrix, tag signature, proxy request, three-platform smoke), so `v0.2.6` is on `proxy.golang.org` (Origin `030aaf6…`, sumdb record present, pkg.go.dev `@v0.2.6` HTTP 200, `go get @v0.2.6` prints `0.2.6`). The release workflow ([run #48268621358](https://github.com/adhitiad/gotorch/actions/runs/48268621358)) passed verification, signature, artifacts, checksum/manifest verification, and attestation, then failed only at asset upload (HTTP 422 duplicate asset name across platforms); the [GitHub Release v0.2.6](https://github.com/adhitiad/gotorch/releases/tag/v0.2.6) was completed manually from that attested bundle with uniquely renamed assets (34 assets read back; spot-downloaded asset hash matches `SHA256SUMS`), and the workflow staging fix landed in `7f4ee8c`. `@latest` still resolves to retracted `v1.0.0` (documented hazard A1; explicit pinning required). API compatibility vs the `v0.2.5` tag commit: only the `Version` constant differs (+3 added declaration lines) — the basis for choosing patch `v0.2.6` over resurrecting the `v1.x` line (vs `v1.0.0`: 9 breaking candidates, +6785 declaration lines).
- **Earlier baseline:** Go CI [#322](https://github.com/adhitiad/gotorch/actions/runs/48256229577) and Documentation Validation [#208](https://github.com/adhitiad/gotorch/actions/runs/48256229513) also passed on commit `444e542`; the final #325/#211 runs supersede them for this synchronization.
- **Candidate v0.2.7-rc.1 (T25.4.7):** release workflow [run #48274872579](https://github.com/adhitiad/gotorch/actions/runs/48274872579) and publish workflow [run #48274872687](https://github.com/adhitiad/gotorch/actions/runs/48274872687) both completed successfully on signed tag `v0.2.7-rc.1` (commit `fac2ba1`), including the `validate-release` gate, all native/SIMD/accelerator jobs, checksum/manifest verification, attestation, automated prerelease publication (34 assets), proxy request, and three-platform smoke tests. Read-backs: GitHub Release notes byte-identical to the changelog section, `latest` remains `v0.2.6`, proxy `.info` Origin `fac2ba1…`, sumdb record `h1:qcSH3doGd3Ezoc/5+yZPHvCv6zTDWpZgVNSh/nkxIw=`, downloaded assets pass `sha256sum -c` 32/32 and `gh attestation verify`, and a separate consumer project installs, runs, and tests against `v0.2.7-rc.1` from the proxy alone. Full evidence in [CANDIDATE_RELEASE_REPORT.md](../../../docs/release/CANDIDATE_RELEASE_REPORT.md); readiness decision recorded there (GO for preparing stable `v0.2.7`; no stable publication made).

## 7. Contributor handoff

Start with [AGENTS.md](../../../AGENTS.md), then [TASK.md](TASK.md), this release checklist, and the relevant detailed workstream. Keep the README files as summaries; update this file whenever T25 status changes.
