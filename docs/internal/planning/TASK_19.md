# TASK 19 — Model Registry & Artifact Supply Chain

> **Status:** Planned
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

- [ ] Audit existing model registry, model hub, interop metadata, storage, cache and CLI capabilities.
- [ ] Document gaps and define a migration path that reuses existing contracts.

**Acceptance:** the audit identifies existing APIs to retain, missing guarantees and a minimal reference artifact set.

### T19.1 — Versioned model manifest

- [ ] Define a versioned manifest for model identity, immutable revision, architecture, tokenizer, tensor files, dtypes, quantization, adapter dependencies, context limits and runtime requirements.
- [ ] Define strict schema/version handling and reject unknown mandatory fields.
- [ ] Include license, source, publisher and provenance metadata.

**Acceptance:** a manifest can describe supported and deliberately unsupported artifacts without ambiguous capability claims.

### T19.2 — Registry provider and local artifact store

- [ ] Define typed registry and artifact-store interfaces with context cancellation and bounded reads/writes.
- [ ] Implement a local filesystem reference provider with safe path resolution and atomic publication.
- [ ] Keep remote providers optional and isolate their credentials, retries and network policy.

**Acceptance:** local import, lookup and retrieval work without a network service; unsafe paths and unbounded operations are rejected.

### T19.3 — Integrity, signature and provenance verification

- [ ] Verify cryptographic digests for every artifact component before activation.
- [ ] Define optional signature verification, trust roots, key rotation and revocation behavior.
- [ ] Record origin, publisher, retrieval time, license and verification result.
- [ ] Prevent secrets and private signing material from entering model manifests or logs.

**Acceptance:** modified or policy-invalid files cannot be activated, and verification decisions are reproducible and auditable.

### T19.4 — Bounded import and synchronization

- [ ] Implement bounded, resumable import/download with size, file-count and total-byte limits.
- [ ] Stage imports separately and publish them atomically only after verification.
- [ ] Handle cancellation, partial transfers, duplicate revisions and interrupted cleanup.
- [ ] Enforce configured origin allowlists for remote retrieval.

**Acceptance:** interrupted imports never expose partial artifacts as ready models and retries do not corrupt existing revisions.

### T19.5 — Capability-aware model resolution

- [ ] Resolve an immutable model revision against runtime, architecture, tokenizer, dtype, quantization and operator capabilities.
- [ ] Return explicit compatible, unsupported and policy-rejected outcomes with actionable reasons.
- [ ] Bind resolved manifests to the runtime session to prevent alias changes from silently changing a running request.

**Acceptance:** the resolver never selects a worker or runtime that cannot execute the exact declared artifact revision.

### T19.6 — Aliases, rollback and retention

- [ ] Add mutable deployment aliases that resolve to immutable revisions.
- [ ] Support safe promotion, rollback and pinning without rewriting artifact history.
- [ ] Implement retention and garbage collection that respect active sessions, mapped storage and explicit pins.
- [ ] Define behavior when an artifact is revoked while sessions are active.

**Acceptance:** active sessions retain valid references; garbage collection cannot remove an artifact still in use.

### T19.7 — API, CLI and examples

- [ ] Expose typed registry operations through stable Go APIs and the existing CLI conventions.
- [ ] Add examples for local import, verification, inspection, pinning, resolution and rollback.
- [ ] Document provider configuration, license handling and operational limitations.

**Acceptance:** a clean Go application can manage local model artifacts without Python or a mandatory hosted registry.

### T19.8 — Security and compatibility qualification

- [ ] Add parser/provider fuzzing, path traversal, symlink, size-limit, digest-mismatch and interrupted-import tests.
- [ ] Test Windows AMD64, Linux AMD64 and Linux ARM64 filesystem behavior.
- [ ] Publish a model-artifact compatibility and provenance matrix.

**Acceptance:** all supported artifact paths are bounded, verified and covered by native platform tests.

## 4. Dependencies and downstream mapping

This workstream extends existing registry and interop facilities rather than replacing them. Runtime loading consumes immutable resolved revisions; advanced scheduling uses compatibility metadata; governance applies tenant and publisher policies to registry access.

## 5. Definition of Done

- [ ] Versioned manifests describe the declared model support surface.
- [ ] Local artifact import, digest verification, lookup and immutable resolution work end to end.
- [ ] Optional signature and provenance policy fails closed when configured.
- [ ] Aliases, rollback, retention and garbage collection preserve active references.
- [ ] Fuzz, security, platform and integration tests pass.
- [ ] Public support documentation makes no compatibility claim beyond verified artifacts.

**Guardrail:** a catalog entry, successful download or matching model name is not proof that a model can execute. Compatibility is established only by the runtime capability resolver and qualified tests.
