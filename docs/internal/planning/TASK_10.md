# TASK 10 — Developer Ecosystem & Model Hub

> **Status:** In progress — T10.0/T10.6/T10.7 evidence recorded; T10.1–T10.5 gaps remain (see Section 3). Definition of Done (Section 5) is only partially met.
> **Target branch:** `main`
> **Related published contracts:** `docs/public/guides/CLI_CONTRACT.md`, `INSPECTION_REGISTRY.md`, `EXTENSION_POLICY.md`, `PROFILER.md`, `MODEL_INTEROP.md`, `API_STABILITY.md`
> **Dependencies:** TASK_6 model compatibility; TASK_8 data manifests; TASK_9 runtime packaging; TASK_13 governance/security.

## 1. Objective

Make GoTorch practical to discover, install, inspect, extend, reproduce, and contribute to. Develop the developer ecosystem around documented Go APIs, CLI tooling, extensions, model artifacts, and a model registry/Hub.

The main branch already has CLI contracts, model inspection/environment diagnostics, profiler output, extension/plugin policy, a local model registry, examples, tutorials, and documentation checks. TASK_10 extends these into a coherent ecosystem; it must not recreate shipped tooling or claim a remote Hub exists merely because a local registry exists.

## 2. Principles

- First-party core interfaces remain Go-native and vendor-neutral.
- Extensions cannot bypass core validation, file limits, capability checks, or security boundaries.
- Model and dataset artifacts are versioned, bounded, and verifiable.
- API compatibility follows the published SemVer policy.
- A model hub is a distribution/metadata layer, not permission to execute arbitrary code in an artifact.

## 3. Work breakdown

### T10.0 — Developer experience audit

- [x] Audit CLI, registry, inspector, profiler, extension descriptor, API docs, examples, templates, and contributor workflow. Evidence: `docs/internal/planning/TASK_10_AUDIT_T10.0.md`; focused tests PASS (`go test ./src/cli ./src/registry ./src/inspect ./src/profiler ./src/extension ./cmd/gotorch -count=1`).
- [x] Map current behavior to public contracts and identify drift. Evidence: `TASK_10_AUDIT_T10.0.md` sections 2-3 (contract mapping + drift/gaps).
- [x] Test fresh install, first model inspect, local registry push/pull, and extension loading in clean environments. Evidence (local clean-temp workspace, same module checkout, 2026-12-07): `gotorch --format=json version/env` PASS; `gotorch --format=json model --dir <temp config dir>` PASS on valid config and returns structured `execution_failed` on invalid config; registry roundtrip smoke PASS for `registry list`/`registry verify` on temp `models.json` + artifact digest. Gaps found: CLI registry hanya `list/verify` (tidak ada `init/put/show/remove/push/pull`), sehingga “push/pull” CLI belum ada; extension loading dibuktikan oleh unit/integration tests (`go test ./src/extension -count=1`), bukan clean-environment plugin load E2E.
- [x] Identify missing developer tools without duplicating existing CLI commands. Evidence: `TASK_10_AUDIT_T10.0.md` section 3 + smoke gap; scoped backlog (non-duplicative): (1) registry mutation commands (`init/put/remove/show`) atau workflow import/export yang jelas, (2) command `validate`/`convert`/`benchmark`/`serve` hanya bila kontraknya belum tercakup command existing, (3) command/example smoke matrix otomatis di CI, (4) extension conformance runner (out-of-process boundary untuk untrusted code).

**Acceptance:** all existing commands and public examples have automated smoke tests and current docs. (Not met yet.)

### T10.1 — Stable developer API and package ergonomics

- [x] Audit naming, error messages/sentinels, configuration objects, context usage, ownership, and zero-value behavior. Evidence: `docs/internal/planning/TASK_10_AUDIT_T10.1.md` (focused code inspection + local test evidence).
- [ ] Provide consistent constructors/options and typed configuration validation.
- [ ] Publish API examples for tensor, autograd, training, inference, data, compiler, and distributed use.
- [ ] Keep advanced/internal APIs out of the supported surface until contracts are stable.
- [x] Add migration notes for public API changes. Evidence: `docs/public/guides/MIGRATION.md` section "Main branch (unreleased)" mencatat perubahan additif terbaru (`CachePolicy`/`PrefixCache`, `LoadTextModelBundle`, OpenCL `DiscoverProbed`/`Diagnose`, `EnvironmentInfo.Backends`) dengan caveat kompatibilitas.

**Acceptance:** new developer workflows use documented APIs and pass API compatibility checks. (Not met yet.)

### T10.2 — CLI and inspection experience

- [ ] Extend CLI only for concrete workflows: inspect, validate, convert, benchmark, profile, registry, and serve. Progress: existing commands include inspect/env/model(profile)/registry/tokenize/version/help; `model --verify` adds offline bundle verification; `validate --dir` validates bundle manifest/checksum offline when manifest exists, else model metadata (`cmd/gotorch`, test `TestRunValidateCommandModelDir` PASS). Belum ada command convert/benchmark/serve terpadu; `serve` tetap app composition (`app/serving`) sampai ada kontrak CLI konkret.
- [x] Keep stable machine-readable JSON envelopes, error codes, exit codes, and stdout/stderr behavior. Evidence: `src/cli` contract + `cmd/gotorch` tests PASS; invalid command returns structured error/exit usage.
- [ ] Add inspectable backend/runtime/model compatibility snapshots. Progress: `inspect.Environment()` menyertakan snapshot backend CPU terdaftar (`name/kind/precedence`) + compatibility matrix; `Bundle`/`Model` memberi metadata model. Belum ada snapshot runtime/backend dispatch end-to-end.
- [ ] Add structured diagnostics for unsupported model/operator/backend paths. Progress: CLI envelope sudah memberi `status/error.code/error.message` terstruktur (`invalid_argument`/`execution_failed`/`unknown_command`); `inspect.Environment()` melaporkan `Problems`; `model/validate` memberi error terstruktur untuk config/model invalid. Belum ada diagnostik operator/backend dispatch end-to-end per request.
- [ ] Verify command help and examples on Windows and Linux. Progress: Windows local smoke PASS (`gotorch --help`, `gotorch --format=json help`, invalid command exit usage, `gotorch --format=json version/env/model/validate`, `cmd/examples help/inference`); Linux covered by CI matrix (`go test ./...`/build/vet/race jobs) but no manual Linux interactive smoke in this session.

**Acceptance:** CLI automation is stable and all commands have tests for valid/invalid inputs. (Not fully met: convert/benchmark/serve belum ada; belum semua command punya matriks valid/invalid lengkap.)

### T10.3 — Extension and custom operator ecosystem

- [x] Audit existing extension descriptor and API-version contract. Evidence: `docs/internal/planning/TASK_10_AUDIT_T10.3.md`; existing tests PASS (`go test ./src/extension -count=1`).
- [ ] Define custom operator registration, validation hooks, dtype/shape inference, kernel backend registration, and lifecycle.
- [ ] Sandboxing/process isolation is required for untrusted third-party code; do not claim in-process extension loading is a security sandbox.
- [ ] Add permission/capability model and dependency/license checks.
- [ ] Add extension conformance suite and compatibility matrix. Progress: `src/extension/conformance_test.go` menambah tes konformance dasar (API version mismatch, undeclared capability, duplicate, invalid descriptor, metadata credential key rejection, descriptor copy isolation). Belum ada compatibility matrix/lifecycle/permission checks.
- [ ] Provide starter template and minimal working examples.

**Acceptance:** extensions cannot skip core checks and incompatibilities fail during load/registration rather than during arbitrary execution. (Not met yet.)

### T10.4 — Local Model Hub evolution

- [ ] Extend local model registry with immutable revisions, manifests, tags, aliases, metadata, and checksums. Progress: schema v2 (read v1+v2, write v2) + field opsional `revision,tags,aliases,metadata,license,runtime,architecture,tokenizer,dtype,artifact_format,manifest` dengan validasi ketat/batas/anti credential-key (`src/registry`); tes round-trip v1->v2 + unknown field/duplicate tag/alias/revision PASS. Belum ada immutable revision workflow append-only penuh/manifest bundle validation end-to-end.
- [ ] Define content-addressed artifact identity and integrity verification. Progress: Entry.ContentID() memberi identitas konten deterministik dari metadata+digest artefak tervalidasi (integritas, bukan auth/signature); Verify tetap verifikasi digest. Belum ada CAS store/artifact address penuh.
- [ ] Support model bundles with config, tokenizer, weights, compatibility manifest, and optional runtime/cache files. Progress: field manifest (path relatif tervalidasi) ada di registry entry; belum ada validasi/load bundle manifest terpadu lewat registry.
- [ ] Add bounded import/export, deduplication, cache policy, and eviction. Progress: ReadFile/WriteFile + Merge/MergeDedup (dedup by ContentID) + EntryCache bounded FIFO eviction (MaxEntries/MaxBytes) dengan tes. Belum ada import/export CLI workflow penuh/disk artifact cache.
- [x] Track architecture, tokenizer, dtype, artifact format, license, revision, and supported runtime. Evidence: field eksplisit schema v2 + validasi + test round-trip (TestV2ExplicitFieldsRoundTrip) PASS.
- [x] Never treat a checksum as identity authentication or a signature. Evidence: komentar kode `src/registry` + `docs/public/guides/INSPECTION_REGISTRY.md` menyatakan checksum hanya verifikasi integritas.

**Acceptance:** registry revisions are reproducible and bundle manifests validate before loading. (Not met yet.)

### T10.5 — Remote Hub and artifact distribution

- [x] Define an optional provider-neutral Hub client interface. Evidence: `src/hub/hub.go` mendefinisikan kontrak minimal (`Client`, `ArtifactRef`, pinned `RevisionID`, `TokenProvider`, `FetchRequest/Result`) tanpa implementasi network/provider; `src/hub/hub_test.go` PASS. Catatan: ini interface saja, bukan remote hub yang terintegrasi.
- [x] Add authentication providers only through explicit adapters and safe token handling.
  Evidence: `src/hub/auth.go` (`AuthAdapter`, private-secret `AuthMaterial` with redacted `String`/`GoString`, header-injection rejection, `TokenAdapter` scrubbing tokens from provider errors); `src/hub/auth_test.go`.
- [x] Support resumable download, cache, revision pinning, checksum verification, and bounded retries.
  Evidence: `src/hub/fetcher.go` (`Fetcher.Fetch`: pinned `ArtifactRef`, SHA-256 verification via `Checksum`, resume from partial offset, disk cache reuse, `FetchPolicy` retry/backoff bounds, transient-only retry, context cancellation) and `src/hub/fetcher_test.go` (resume offsets, cache hit, retry exhaustion, no retry on permanent error, checksum mismatch, cancellation).
- [x] Add model-card/metadata validation and license display.
  Evidence: `src/hub/modelcard.go` (closed field set, duplicate/json/trailing/UTF-8/control/limit rejection, `LicenseDisplay`) and `src/hub/modelcard_test.go`.
- [x] Add remote storage limits and protection against path traversal/decompression bombs.
  Evidence: `FetchPolicy.MaxBytes` bounds the decoded stream (also bounding transparently decompressed responses), `MaxCacheBytes` with oldest-first eviction in `src/hub/cache.go`; cache components validated and final path verified to stay under the cache root (`TestFetchRejectsMutableRevisionAndUnsafePath`, `TestFetchEnforcesByteLimit`, `TestFetchEvictsOldCacheEntries`).
- [x] Keep provider-specific features out of core packages.
  Evidence: `src/hub` has no network transport or vendor code; providers are `Source`/`AuthAdapter` implementations supplied by applications (documented in `docs/public/guides/INSPECTION_REGISTRY.md`, “Remote Hub (optional)”).

**Acceptance:** a pinned revision can be downloaded, verified, cached, and loaded reproducibly; no unverified mutable latest reference is used by default. Met for the core orchestration with adapter-supplied transport: `go test ./src/hub/...` passes; concrete vendor transports remain application adapters.

### T10.6 — Documentation, examples, and tutorials

- [x] Create progressive examples that are executable in CI. Evidence: `cmd/examples` (inference/training/mlp/transformer/distributed/compiled/interop/backend, help) + `cmd/examples/examples_test.go`; `go test ./cmd/examples -count=1` PASS (tercakup oleh `go test ./...` di CI). Tanpa dependensi eksternal model/Python/CUDA.
- [x] Provide one complete workflow from model discovery to load, infer, fine-tune, export, and serve as features become supported. Evidence: `cmd/examples bundle` (`cmd/examples/bundle_workflow.go`, `TestBundleWorkflowExampleOutput`) menjalankan subset decoder-only lokal yang didukung: export bundle sintetis -> verify (`inspect.Bundle`) -> load (`LoadTextModelBundle`) -> generate/infer -> export bundle baru -> serve lokal (`app/serving` + httptest `/v1/infer`). `fine_tune` ditandai eksplisit `skipped` karena jalur fine-tune+reload end-to-end untuk subset runtime bundle ini belum diklaim didukung; discover remote hub juga belum didukung.
- [x] Add architecture-specific examples with explicit compatibility status. Evidence: `cmd/examples arch` (`cmd/examples/arch.go`) mencetak status kompatibilitas arsitektur HF registry (`experimental`/`planned`, lookup found/status) secara eksplisit; test `TestArchExampleOutput` PASS.
- [ ] Add extension developer guide and troubleshooting/reference pages. Progress: `docs/public/guides/EXTENSION_POLICY.md` ditambah troubleshooting; developer guide/starter template masih belum ada.
- [x] Keep published docs free of internal planning IDs and status language. Evidence: referensi ID/path planning internal dibersihkan dari docs publik (termasuk ADR/API/guides yang sebelumnya memuat TASK/T IDs).

**Acceptance:** examples run with declared dependencies on supported platforms; public docs only describe shipped behavior. (Met for documented supported subset; fine-tune/remote discover in bundle workflow explicitly marked unsupported.)

### T10.7 — Contributor tools and community integration

- [x] Ensure issue templates, PR template, CODEOWNERS, contribution guide, governance, and release process are current. Evidence: `.github/ISSUE_TEMPLATE/*`, `.github/PULL_REQUEST_TEMPLATE.md`, `.github/CODEOWNERS`, `CONTRIBUTING.md`, `community/GOVERNANCE.md`, `community/RELEASE_PROCESS.md`, `community/SECURITY.md`, `community/SUPPORT.md`; see `docs/internal/planning/TASK_10_AUDIT_T10.7.md`.
- [x] Add contributor-friendly task labels and package ownership mapping. Evidence: `.github/labels.yml` (repo-managed taxonomy) + `.github/CODEOWNERS` diperluas dengan mapping path paket/app/cmd/docs/security (tetap maintainer @adhitiad).
- [x] Define extension/model submission requirements and review criteria. Evidence: section "Extension and model submission requirements" ditambahkan di `CONTRIBUTING.md` (selaras dengan `EXTENSION_POLICY.md` dan guardrail checksum!=signature).
- [x] Automate docs, example, license, and artifact validation. Evidence: docs validation workflow + CI (`go test ./...` termasuk examples) + release/supply-chain scripts; tambah `.github/workflows/license-check.yml` + `.github/scripts/verify-license.ps1` (basic license/dep inventory check).
- [x] Avoid creating duplicate governance documentation with inconsistent rules. Evidence: audit tidak menemukan salinan governance yang konflik; referensi mengarah ke `community/*` dan `CONTRIBUTING.md`.

**Acceptance:** a new contributor can build/test, find a scoped issue, implement a change, and submit a reviewable PR using documented workflow. (Partially met.)

## 4. Dependencies and mapping

TASK_10 consumes TASK_6 architecture manifests, TASK_8 dataset metadata, TASK_9 bundles and runtime interfaces, and TASK_13 security/governance policy. It supports TASK_11 compatibility workflows and TASK_12 reproducible artifact benchmarks.

Upstream contracts consumed:

- **TASK_6 — architecture manifests:** the Hugging Face architecture matrix and decoder-only layout consumed by `inspect`/bundle surfaces, the `arch` example's explicit compatibility status output, and registry architecture/runtime metadata fields.
- **TASK_8 — dataset and tokenizer metadata:** tokenizer assets, vocabulary digests, and dataset-source metadata carried in registry entries and exported bundles (see the bundle workflow example and registry schema v2 fields).
- **TASK_9 — bundles and runtime interfaces:** the versioned model bundle (config, generation metadata, sharded weights, optional adapter, load manifest) verified by `inspect.Bundle`/CLI `validate` and loaded through `LoadTextModelBundle`; `app/serving` remains an app-composition boundary, not a CLI `serve` contract.
- **TASK_13 — security and governance:** descriptor/registry validation before registration or load, checksum-is-not-authentication semantics, bounded artifact handling, and the docs/license/example validation workflows that gate releases.

Downstream contracts provided:

- **TASK_11 — compatibility workflows:** registry discovery/verification metadata (`list`/`verify`), bundle manifest and checksum validation, and architecture status reporting that interop loading workflows consume. TASK_11's conversion and parity fixtures in turn give this ecosystem verified artifacts to discover and inspect.
- **TASK_12 — reproducible artifact benchmarks:** versioned local artifacts with content-addressed identity (`ContentID`), pinned examples as benchmark workloads, and the benchmark collector/fixtures TASK_12 builds on; correctness/parity remains a prerequisite for any timing claim, per TASK_12 policy.

## 5. Definition of Done

- [x] Public APIs, CLI, and extension contracts are versioned and tested.
      Evidence: SemVer/API-stability policy in `docs/public/guides/API_STABILITY.md`; machine-readable CLI JSON envelopes, error codes, and exit codes covered by `src/cli` and `cmd/gotorch` tests (valid/invalid inputs, structured `execution_failed` on invalid config); extension descriptor API-version contract with conformance tests for version mismatch, undeclared capability, duplicates, and copy isolation (`src/extension/conformance_test.go`); registry schema versioning (read v1+v2, write v2). Scope note: unified `convert`/`benchmark`/`serve` CLI commands do not exist yet (T10.2), so this item covers the contracts that are shipped, not those planned commands.
- [ ] Local registry supports immutable and verifiable model revisions.
      Gap: schema v2 with explicit revision/tags/aliases/metadata/license/runtime/architecture/tokenizer/dtype/artifact_format/manifest fields, `ContentID` content identity, digest verification, merge/dedup, and a bounded FIFO cache exist and are tested (`src/registry`). Still missing: an append-only immutable-revision workflow, a content-addressed artifact store, bundle-manifest validation through the registry end to end, and registry mutation CLI commands (`init`/`put`/`show`/`remove`/`push`/`pull` — only `list`/`verify` exist in `cmd/gotorch/registry.go`).
- [x] Remote Hub support is optional, revision-pinned, bounded, and secure.
      Evidence: `src/hub` now provides the optional, provider-neutral core: pinned `RevisionID`/`ArtifactRef` (mutable refs rejected), explicit `AuthAdapter` with redacted token handling, SHA-256 checksum verification, resumable downloads, a bounded disk cache with oldest-first eviction, bounded retries with backoff, byte/storage limits on the decoded stream, path-traversal containment, and bounded model-card/license validation (`src/hub/*_test.go` pass). Vendor-specific transport stays outside core in application-supplied `Source` adapters (documented in `INSPECTION_REGISTRY.md`), so no vendor feature is claimed inside GoTorch.
- [x] Examples/tutorials execute in CI.
      Evidence: `cmd/examples` (inference, training, mlp, transformer, distributed, compiled, interop, arch, bundle, backend) with output tests in `cmd/examples/examples_test.go`, run by `go test ./...` in the CI matrix on Windows/Linux; examples are self-contained (no downloads, Python, or CUDA), and the bundle workflow marks fine-tune/remote discovery as explicitly unsupported rather than pretending they ran.
- [ ] Third-party extensions cannot bypass core validation.
      Partial evidence: descriptor validation and the basic conformance suite reject incompatible API versions, undeclared capabilities, duplicates, and invalid descriptors at registration (`src/extension`), and a capability declaration is not permission to skip core checks. Still open (T10.3): custom operator/kernel registration lifecycle, a permission/capability model beyond declaration checks, dependency/license enforcement at load, sandboxing/process isolation for untrusted code, and a full compatibility matrix — so the absolute claim is not yet ticked.
- [x] Contributor process and public docs match current main branch behavior.
      Evidence: T10.7 is complete — issue/PR templates, `CODEOWNERS`, label taxonomy, contribution guide with extension/model submission requirements, governance and release-process docs, plus docs/example/license validation workflows; published guides were swept for internal planning IDs. Verified by the docs-validation workflow and `go test ./...` example coverage in CI.

## 6. Progress

| Area                    | Main baseline                                                                                    | Required gap closure                                                                         |
| ----------------------- | ------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------- |
| CLI                     | Existing command groups, JSON contract, and offline `validate`; registry `list`/`verify`         | Unified convert/benchmark/serve commands; per-request dispatch diagnostics                   |
| Profiler/inspector      | Environment snapshot incl. registered CPU backends; bundle/model inspection reports              | End-to-end runtime/backend dispatch snapshots                                                |
| Extension API           | Descriptor contract + basic conformance tests (version/capability/duplicate/copy isolation)      | Custom-op registration, permissions, lifecycle, process isolation                            |
| Local model registry    | Schema v2 fields, `ContentID`, digest verify, merge/dedup, bounded cache                         | Append-only immutable revisions, CAS store, bundle validation through registry, mutation CLI |
| Remote model hub        | Provider-neutral core: pinned revisions, auth adapters with redacted tokens, checksum verify, resume/cache, bounded retries/limits, traversal containment, model-card validation (transports are app adapters) | Concrete vendor transport adapters supplied by applications                                  |
| Documentation/tutorials | Progressive `cmd/examples` incl. bundle workflow and arch status; docs swept of internal IDs     | Extension developer guide and starter template                                               |
| Community governance    | Templates, CODEOWNERS, labels, submission requirements, license/docs validation (T10.7 complete) | None outstanding in T10.7 scope                                                              |

**Guardrail:** external libraries or remote model listings are not GoTorch capabilities until they are integrated, tested, versioned, and documented.
