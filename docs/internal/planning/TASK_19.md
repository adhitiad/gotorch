# TASK 19 — Model Registry & Artifact Supply Chain

> **Status:** Complete (T19.0–T19.8 complete; native Windows AMD64, Linux AMD64, and Linux ARM64 verification passed in Go CI run #320; hosted registry providers remain outside the implemented scope)
> **Audit:** [TASK_19_AUDIT_T19.0.md](../audit/TASK_19_AUDIT_T19.0.md)
> **Target branch:** main
> **Target implementation phase:** P23
> **Dependencies:** TASK_10 model discovery/registry contracts; TASK_13 security and supply-chain policy; TASK_14 model runtime and compatibility metadata; TASK_18 end-to-end qualification.

## 1. Objective

Provide a Go-native, local-first lifecycle for discovering, importing, verifying, versioning, selecting and retiring model artifacts. The registry must connect trusted artifact metadata to the runtime's actual executable capabilities without treating a model name or uploaded file as proof of compatibility.

## 2. Design constraints and baseline

- Audit and extend existing registry, interop, storage and CLI code before adding packages or parallel abstractions.
- A local filesystem provider is the required reference implementation. Remote/object-storage providers are optional adapters with explicit configuration.
- Model revisions are immutable. Mutable tags and aliases must resolve to immutable revision identifiers before execution.
- Registry metadata must distinguish architecture, tokenizer, tensor format, quantization types, required operators, adapter dependencies, context limits, license and source provenance.
- Verification must happen before an artifact becomes selectable. Corrupt, unsigned-when-signature-required, incompatible or policy-rejected artifacts fail closed.
- No registry feature may execute code embedded in a model artifact.

## 3. Work breakdown

### T19.0 — Registry and artifact lifecycle audit

- [x] Audit existing model registry, model hub, interop metadata, storage, cache and CLI capabilities.
- [x] Document gaps and define a migration path that reuses existing contracts.

**Acceptance:** the audit identifies existing APIs to retain, missing guarantees and a minimal reference artifact set. (Terpenuhi oleh [TASK_19_AUDIT_T19.0.md](../audit/TASK_19_AUDIT_T19.0.md).)

### T19.1 — Versioned model manifest

- [x] Define a versioned manifest for model identity, immutable revision, architecture, tokenizer, tensor files, dtypes, quantization, adapter dependencies, context limits and runtime requirements.
- [x] Define strict schema/version handling and reject unknown mandatory fields.
- [x] Include license, source, publisher and provenance metadata.

**Acceptance:** a manifest can describe supported and deliberately unsupported artifacts without ambiguous capability claims. (Terpenuhi oleh `src/registry/model_manifest.go` + test.)

### T19.2 — Registry provider and local artifact store

- [x] Define typed registry and artifact-store interfaces with context cancellation and bounded reads/writes.
- [x] Implement a local filesystem reference provider with safe path resolution and atomic publication.
- [x] Keep remote providers optional and isolate their credentials, retries and network policy.

**Acceptance:** local import, lookup and retrieval work without a network service; unsafe paths and unbounded operations are rejected. (Terpenuhi oleh `src/registry/store.go`, `src/registry/local_provider.go` + test.)

### T19.3 — Integrity, signature and provenance verification

- [x] Verify cryptographic digests for every artifact component before activation.
- [x] Define optional signature verification, trust roots, key rotation and revocation behavior.
- [x] Record origin, publisher, retrieval time, license and verification result.
- [x] Prevent secrets and private signing material from entering model manifests or logs.

**Acceptance:** modified or policy-invalid files cannot be activated, and verification decisions are reproducible and auditable. (Terpenuhi oleh `src/registry/verification.go` + test; aktivasi fail-closed lewat `AuthorizeActivation`.)

### T19.4 — Bounded import and synchronization

- [x] Implement bounded, resumable import/download with size, file-count and total-byte limits. (Local staged import + remote manifest import flow ter-wire lewat `BlobDownloader`/`HubBlobDownloader` ke unduhan resumable `src/hub`; batas size/file-count/total-byte diberlakukan.)
- [x] Stage imports separately and publish them atomically only after verification.
- [x] Handle cancellation, partial transfers, duplicate revisions and interrupted cleanup.
- [x] Enforce configured origin allowlists for remote retrieval.

**Acceptance:** interrupted imports never expose partial artifacts as ready models and retries do not corrupt existing revisions. (Terpenuhi untuk import lokal bertahap dan flow import manifest remote via `BlobDownloader`; resumable disediakan downloader hub.)

### T19.5 — Capability-aware model resolution

- [x] Resolve an immutable model revision against runtime, architecture, tokenizer, dtype, quantization and operator capabilities.
- [x] Return explicit compatible, unsupported and policy-rejected outcomes with actionable reasons.
- [x] Bind resolved manifests to the runtime session to prevent alias changes from silently changing a running request.

**Acceptance:** the resolver never selects a worker or runtime that cannot execute the exact declared artifact revision. (Terpenuhi oleh `src/registry/resolve.go` + test; binding immutable via `ResolvedModel`.)

### T19.6 — Aliases, rollback and retention

- [x] Add mutable deployment aliases that resolve to immutable revisions.
- [x] Support safe promotion, rollback and pinning without rewriting artifact history.
- [x] Implement retention and garbage collection that respect active sessions, mapped storage and explicit pins.
- [x] Define behavior when an artifact is revoked while sessions are active.

**Acceptance:** active sessions retain valid references; garbage collection cannot remove an artifact still in use. (Terpenuhi oleh src/registry/lifecycle.go + test; GC menerima active revisions, pin disimpan terpisah.)

### T19.7 — API, CLI and examples

- [x] Expose typed registry operations through stable Go APIs and the existing CLI conventions.
- [x] Add examples for local import, verification, inspection, pinning, resolution and rollback.
- [x] Document provider configuration, license handling and operational limitations.

**Acceptance:** a clean Go application can manage local model artifacts without Python or a mandatory hosted registry. (Terpenuhi oleh API Go + CLI + src/registry/example_test.go + docs/public/guides/MODEL_REGISTRY.md.)

### T19.8 — Security and compatibility qualification

- [x] Add parser/provider fuzzing, path traversal, symlink, size-limit, digest-mismatch and interrupted-import tests.
- [x] Test Windows AMD64, Linux AMD64 and Linux ARM64 filesystem behavior. (Native test/release-verification jobs passed in [Go CI run #320](https://github.com/adhitiad/gotorch/actions/runs/48252706204); run #319 also passed after the admission-test stabilization.)
- [x] Publish a model-artifact compatibility and provenance matrix.

**Acceptance:** all supported artifact paths are bounded, verified and covered by native platform tests. (Parsial: test/fuzz lokal Windows AMD64 lulus dan matrix publik diterbitkan; verifikasi native Linux AMD64/ARM64 belum dijalankan di environment ini.)

## 4. Dependencies and downstream mapping

This workstream extends existing registry and interop facilities rather than replacing them. Runtime loading consumes immutable resolved revisions; advanced scheduling uses compatibility metadata; governance applies tenant and publisher policies to registry access.

## 5. Definition of Done

- [x] Versioned manifests describe the declared model support surface.
- [x] Local artifact import, digest verification, lookup and immutable resolution work end to end.
- [x] Optional signature and provenance policy fails closed when configured.
- [x] Aliases, rollback, retention and garbage collection preserve active references.
- [x] Fuzz seed, security, platform and integration tests pass. Parser/provider fuzz targets and adversarial cases run in the Go test suite; all three native platform jobs passed in run #320. No long-duration fuzz campaign is claimed.
- [x] Public support documentation makes no compatibility claim beyond verified artifacts.

**Guardrail:** a catalog entry, successful download or matching model name is not proof that a model can execute. Compatibility is established only by the runtime capability resolver and qualified tests.
