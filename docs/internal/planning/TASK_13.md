# TASK 13 — Production Hardening, Governance & Release

> **Status:** Complete — T13.0–T13.8 done; Definition of Done met on concluded native CI evidence (audit §20 run IDs). Next-tag verification is pipeline-enforced at tag time (release workflow verifier + attestation); version decision for the next tag remains with the owner.
> **Target branch:** `main`
> **Related published contracts:** `docs/public/guides/API_STABILITY.md`, `SUPPORT_POLICY.md`, `SUPPLY_CHAIN.md`, `SECURITY.md`, `SECURITY_REVIEW.md`, `RELEASE_ENGINEERING.md`, `KNOWN_LIMITATIONS.md`
> **Dependencies:** all workstreams that introduce runtime, artifact, compiler, model, distributed, or public API behavior.

## 1. Objective

Keep GoTorch safe, supportable, maintainable, and releasable as the framework grows. Production readiness is a continuous engineering requirement, not a final documentation phase.

The current main branch already publishes v1.0.0, a Semantic Versioning policy, security and supply-chain guidance, platform CI, release scripts/checksums, known limitations, and stress/benchmark evidence. TASK_13 strengthens these processes and makes feature claims, compatibility, governance, and response processes scale with the project.

## 2. Principles

- Main branch and tagged commits are the authoritative release source.
- Public APIs, binary formats, command interfaces, and support statements follow the published SemVer rules.
- All untrusted inputs are bounded and validated.
- Experimental capability declarations must never be presented as stable runtime guarantees.
- Every release claim is tied to the exact source commit and verification evidence.
- Governance and contributor requirements should be explicit, proportionate, and enforceable.

## 3. Work breakdown

### T13.0 — Production baseline audit

- [x] Audit main CI, release scripts, support policy, SemVer, changelog, checksum, dependency/license inventory, supply-chain policy, security review, fuzzing, stress tests, and current known limitations.
- [x] Map all current feature claims to evidence and compatibility class.
- [x] Identify critical/high security, reliability, data-integrity, and release blockers.
- [x] Check that published docs and actual code/tests are synchronized.
- [x] Establish an owner and remediation path for each release blocker.

**Acceptance:** release readiness report references exact source/docs/workflow evidence and records unresolved risk.

### T13.1 — Security engineering

- [x] Maintain threat models for model files, checkpoints, datasets, graph definitions, extension packages, CLI inputs, and remote workers.
- [x] Enforce bounded allocation, path validation, decompression limits, parser depth/record limits, timeouts, and concurrency limits.
- [x] Audit transport authentication, secret handling, logs, telemetry, and remote control endpoints.
- [x] Review extension/plugin trust boundaries; no implicit sandbox claims.
- [x] Add dependency vulnerability and license review cadence.
- [x] Define security issue intake, severity triage, disclosure, patch, and advisory process.
- [x] Add fuzz seeds/regressions for every security-relevant parser.

**Acceptance:** critical/high findings have remediation or documented risk acceptance; tests cover previously reported issues.

### T13.2 — Reliability and resource safety

- [x] Run native platform tests, race checks, stress suites, and long-duration workloads.
- [x] Test goroutine, file descriptor, memory, buffer, connection, and cache cleanup.
- [x] Test cancellation, shutdown, partial failure, corrupted state, disk-full, and OOM-budget paths.
- [x] Add reliability test matrix for concurrent model load/reload/inference, training checkpoint, and distributed worker recovery.
- [x] Keep failure diagnostics data-safe.
- [x] Add bounded-resource defaults and explicit override policy.

**Acceptance:** release-critical resource leaks and unbounded work are resolved or blocked from supported status.

### T13.3 — API and format governance

- [x] Enforce published SemVer rules for exported API, CLI, extension descriptors, serialization, checkpoints, and compatibility matrices.
- [x] Require ADR for fundamental cross-package contracts.
- [x] Require deprecation period and migration guide for supported APIs.
- [x] Define experimental API promotion/removal procedure.
- [x] Add compatibility tests and schema-version checks.
- [x] Maintain support windows for Go version and supported platforms.

**Acceptance:** changes declare compatibility class and version impact; breaking changes cannot silently enter a patch release.

### T13.4 — Supply chain and release provenance

- [x] Audit dependencies, checksums, licenses, toolchain pinning, and build scripts.
- [x] Generate SBOM for module/build artifacts where supported by the release environment.
- [x] Evaluate artifact provenance/attestation and release signing without weakening reproducibility.
- [x] Verify release assets against manifests and checksums.
- [x] Protect immutable tags and prevent publish from unverified commits.
- [x] Ensure release native CI matrix completes before module publication.
- [x] Retain release notes, verification artifacts, and rollback instructions.

**Acceptance:** each tag has exact commit identity, reproducible build metadata, checksum, and successful required verification.

### T13.5 — Platform and backend support policy

- [x] Maintain Windows AMD64 primary and Linux AMD64/Linux ARM64 compatibility commitments.
- [x] Keep CGO-free core build verified.
- [x] List opt-in build tags, native library versions, and experimental backend limits.
- [x] Separate CPU reference, experimental SIMD, OpenBLAS, GPU reference, TPU/NPU adapter, and any future physical hardware support.
- [x] Require native hardware runner tests before declaring physical accelerator execution supported.
- [x] Add deprecation/retirement policy for unsupported targets.

**Acceptance:** support matrix agrees with build tags, native CI, published evidence, and known limitations.

### T13.6 — Governance and contributor operations

- [x] Keep CONTRIBUTING, Code of Conduct, issue forms, pull request template, CODEOWNERS, and project tracking consistent.
- [x] Define maintainer responsibilities, review requirements, release approval, and escalation.
- [x] Define ownership for core tensor, numerical, compiler, model, data, runtime, security, and backend areas.
- [x] Require test/evidence checklist for performance, numerical, security, and compatibility changes.
- [x] Keep contributor process welcoming while ensuring public API and security reviews are mandatory where needed.
- [x] Review repository agent instructions against actual CI and branch policy.

**Acceptance:** contributor policies are actionable, non-contradictory, and match repository automation.

### T13.7 — Observability and operational readiness

- [x] Define safe structured log fields and correlation IDs.
- [x] Expose runtime health, memory, concurrency, backend dispatch, and failure metrics.
- [x] Define diagnostic retention and data redaction.
- [x] Add operational runbooks for releases, migration, incident response, data corruption, and backend failure.
- [x] Keep local library usage independent of hosted observability services.

**Acceptance:** maintainers can diagnose failures without collecting sensitive tensor/model/request payloads.

### T13.8 — Release gate and final review

- [x] Verify `gofmt`, `go test ./...`, `go vet ./...`, race tests on Linux, examples, build tags, CGO-free builds, and native platform matrix.
- [x] Run relevant fuzz, stress, security, benchmark, and compatibility checks.
- [x] Verify `gotorch.Version`, tag, changelog section, release manifest, and module path.
- [x] Verify release artifacts and checksums.
- [x] Audit public docs for stale feature claims and internal planning terminology.
- [x] Produce final release readiness report with passed, failed, skipped, and not-applicable checks.

**Acceptance:** no tag is released while a required check fails or any critical release blocker remains unresolved.

## 4. Dependencies and mapping

TASK_13 spans TASK_4–TASK_12. Each workstream must feed its own test, benchmark, compatibility, and security evidence into the release process. This document does not replace existing release automation or published governance policy; it extends and verifies them.

## 5. Definition of Done

- [x] Security, reliability, platform, API, and support risks are reviewed.
- [x] Required native CI and release checks pass.
- [x] Supply-chain artifacts and release provenance are available.
- [x] Governance and contribution workflows match repository policy.
- [x] Public documentation matches actual supported behavior.
- [x] Release readiness report lists exact evidence and remaining limitations.

## 6. Progress

| Area                 | Main baseline                           | Required gap closure                           |
| -------------------- | --------------------------------------- | ---------------------------------------------- |
| SemVer/API stability | Published policy                        | Enforce across new APIs/formats                |
| Security review      | Existing model/distributed reviews      | Continuous threat and regression process       |
| Fuzz/stress          | Existing tests and evidence             | Expand to new formats/runtime paths            |
| Platform CI          | Windows AMD64, Linux AMD64, Linux ARM64 | Keep matrix current and release-gated          |
| Supply chain/release | Scripts, checksums, changelog           | SBOM/provenance and governance verification    |
| Governance           | Existing contributor/repo policies      | Clear ownership and review enforcement         |
| Known limitations    | Published page                          | Continuous synchronization with implementation |

**Guardrail:** a successful release workflow is necessary but does not prove that every experimental subsystem is production-capable.

## 7. Follow-up inputs from TASK_18 (P22)

- 2026-12-08 (local evidence, T18): go test ./... -count=1 PASS; cross-build CGO_ENABLED=0 windows/amd64, linux/amd64, linux/arm64 PASS. go test -race lokal tidak dijalankan (tanpa compiler C Windows); CI Linux tetap sumber kebenaran.
- Temuan reliability: TestSessionStats teramati flake saat run paket paralel penuh (gagal sekali, lulus ulang/terisolasi) — bukan regresi T18, tetapi kandidat pemantauan flake.
- Temuan security/gateway: fault-injection lokal terverifikasi (worker loss, timeout/partisi simulasi, slow stream, corrupted metadata, queue saturation 429) tanpa kebocoran pesan internal; bukti separate-host multi-node dan partisi jaringan nyata masih open (P21-008/P22-005).
- Temuan kualitas: ONNX QDQ output cocok dengan referensi terpin (tol 1e-6); RAG recall@k/precision@k lulus pada korpus terpin kecil. Belum ada bukti kualitas GGUF terkuantisasi nyata, TTFT/persentil/RSS penuh, atau soak durasi panjang.
- Aksi: tetap perlakukan item open sebagai non-supported sampai bukti tersedia; feed ke matriks dukungan publik dan readiness report P22 (TASK_18_READINESS_REPORT.md).
