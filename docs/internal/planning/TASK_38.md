# TASK 38 — Universal Model Artifact Contract & Adapter Registry

> **Status:** In progress — T38.0–T38.3 contract implemented in `src/interop` with the SafeTensors adapter as the first built-in consumer (see [T38.0 audit](../audit/TASK_38_AUDIT_T38.0.md) and ADR-0021); T38.4–T38.5 remain open. No universal adapter coverage is claimed: GGUF/ONNX/native migration onto the contract is T38.5 work.
> **Target branch:** main
> **Proposed release checkpoint:** v1.1.0 (provisional; see RELEASE_CHECKPOINTS.md).
> **Priority:** P0 — architecture prerequisite for TASK_32 and TASK_39–TASK_43.
> **Dependencies:** TASK_11 compatibility policy; TASK_14 model runtime; TASK_19 artifact registry; TASK_24 polyglot contracts; TASK_25 release/security policy.

## 1. Problem statement

GoTorch already contains SafeTensors, GGUF, native-container and ONNX paths, plus model manifests and compatibility metadata. These paths were developed for different workflows. Adding each new extension or quantization scheme as an unrelated loader would create duplicated parsers, incompatible lifecycles and inconsistent support claims.

TASK_38 defines the shared contracts consumed by format-specific adapters. It does not claim that every format is supported and does not replace existing parsers.

## 2. Artifact taxonomy

The system must distinguish:

1. **Storage/container formats:** SafeTensors, GGUF, GoTorch-native containers, NPY/NPZ and future specification-backed tensor containers.
2. **Graph/model exchange formats:** ONNX and other explicitly versioned graph formats.
3. **Checkpoint/state formats:** PyTorch state dictionaries, TensorFlow checkpoints, Flax/JAX/Orbax and MLX artifacts. Some require a conversion workflow rather than direct parsing.
4. **Quantization encodings:** GPTQ, AWQ, EXL2, GGUF/GGML block formats and future schemes. Quantization may be embedded in SafeTensors or another container; it is not necessarily a filename extension.
5. **Associated assets:** architecture config, tokenizer, vocabulary, generation config, adapter weights, external tensor data, license and provenance.

## 3. Architecture rules

- Identify formats from validated structure, magic/signature, metadata and producer/version context. Extensions are hints, never sufficient identity.
- Use bounded typed parsers. Validate offsets, lengths, dimensions, counts, dtypes, quantization parameters and allocation arithmetic before allocating.
- Keep container decoding, architecture mapping, quantization decoding and runtime kernel execution as separate capabilities.
- Preserve packed/lazy/mapped weights where possible; do not silently expand all quantized weights to FP32.
- A model may be readable but not assemblable or executable. Report these as separate capabilities.
- Register adapters by explicit format ID and version range. Do not use reflection-driven arbitrary plugin loading.
- Unknown or ambiguous formats return stable unsupported-format diagnostics; never guess from suffix alone.
- Keep Pure Go as the required correctness reference. Optional converters must not become core runtime dependencies.

## 4. Work breakdown

### T38.0 — Existing artifact and loader audit

- [x] Inventory current SafeTensors, GGUF, native, ONNX, registry, manifest, mapped-storage and quantization code.
- [x] Record duplicate responsibilities, format-specific behavior, size limits, ownership/lifecycle and security assumptions.
- [x] Map TASK_14, TASK_19, TASK_24, TASK_32, TASK_36 and public compatibility claims to source/tests.
- [x] Identify reusable types without changing existing public semantics.

**Acceptance:** source-backed inventory distinguishes parser/read support from model assembly and execution. No support is inferred from file extension or registry presence. (Evidence: [T38.0 audit](../audit/TASK_38_AUDIT_T38.0.md) §§2–4.)

### T38.1 — Canonical artifact identity and detection contract

- [x] Define stable artifact/container/graph/checkpoint/quantization identifiers and version semantics.
- [x] Define content-first detection, explicit override policy, ambiguous detection and unsupported-format diagnostics.
- [x] Define a typed manifest for artifact kind, producer, format/version, immutable revision, files/shards, sizes, checksums, architecture, tokenizer, dtype, quantization, license and provenance.
- [x] Define how quantization is nested inside storage containers without confusing the two layers.
- [x] Define deterministic resolution when multiple adapters advertise overlapping format versions.

**Acceptance:** table-driven tests cover valid, malformed, ambiguous, spoofed-extension and unknown-format inputs. Manifest validation rejects invalid bounds and missing mandatory semantics. (Evidence: `ArtifactKind`/`ArtifactFormatID`/`ArtifactVersionRange` and `DetectArtifactHeader`/`DetectArtifactFile` in `src/interop/artifact_contract.go`/`artifact_detect.go`; overlapping registrations are rejected atomically so version selection is deterministic. Tests: `TestDetectArtifactHeader`, `TestDetectArtifactFileIgnoresExtension`, `TestArtifactManifestRejections`.)

### T38.2 — Adapter lifecycle and capability contract

- [x] Define adapter operations for inspect, validate, open, read tensor/read graph, close and structured diagnostics, appropriate to adapter kind.
- [x] Define ownership, close semantics, cancellation, concurrency behavior and partial-failure rollback.
- [x] Define lazy/eager loading capabilities and resource declarations.
- [x] Define adapter registration, version matching, priority and deterministic selection.
- [x] Report artifact-readable, tensor-readable, model-assemblable, executable and trainable states separately.

**Acceptance:** contract tests prove deterministic selection, lifecycle safety, cancellation, resource-limit rejection and atomic registration. (Evidence: `ArtifactAdapter`/`StorageArtifactHandle`/`GraphArtifactHandle`, `OpenArtifact` rollback, and `ArtifactAdapterRegistry` in `src/interop/artifact_adapter.go`; SafeTensors handle in `artifact_safetensors_adapter.go` is eager-copy and reports assemblable/executable/trainable false. Tests: `TestArtifactAdapterRegistrySelectionAndAtomicRegistration`, `TestArtifactAdapterRegistryValidationAndConcurrency`, `TestSafetensorsArtifactAdapterOpenReadAndLifecycle`, `TestOpenArtifactCancellationTruncationAndLimits`.)

### T38.3 — Canonical model and tensor manifest

- [x] Define canonical tensor metadata: name, shape, dtype, byte order, layout/strides where meaningful, storage encoding, byte range, quantization metadata and tied/alias identity.
- [x] Define model-level architecture/config/tokenizer/generation/adapters and external-data references without framework-specific assumptions in core schema.
- [x] Version the schema and define compatibility/migration policy.
- [x] Reuse TASK_19 identity/integrity semantics; do not create a second model registry.

**Acceptance:** manifests round-trip deterministically and reject overflow, duplicate IDs, invalid offsets, conflicting aliases and unsupported mandatory fields. (Evidence: `CanonicalTensorManifest`/`CanonicalTensor` in `src/interop/artifact_tensor_manifest.go`/`artifact_tensor.go`, schema version 1 strict-parse/deterministic-marshal in `artifact_json.go`; digest and provenance field semantics mirror TASK_19 without a second registry. Tests: `TestCanonicalTensorManifestValidateAndRoundTrip`, `TestCanonicalTensorManifestRejections`, `TestCanonicalTensorManifestParseStrictJSON`.)

### T38.4 — Security, resource budgets and extension boundary

- [ ] Define limits for files, tensors, rank, dimensions, elements, bytes, decompression, parser depth, metadata size and read time per adapter.
- [ ] Treat remote artifacts and all model/checkpoint files as untrusted.
- [ ] Prohibit arbitrary pickle deserialization in GoTorch core.
- [ ] Require explicit trust and operator action for external converters; do not claim process separation is an OS sandbox.
- [ ] Define safe diagnostic redaction and provenance/integrity semantics.

**Acceptance:** adversarial fixtures, fuzzing and limit tests demonstrate rejection before unbounded allocation or partial state mutation.

### T38.5 — Adapter conformance and migration

- [ ] Add reusable conformance tests for adapter lifecycle, malformed input and repeated open/read/close cycles.
- [ ] Define compatibility status and evidence links for every registered adapter/version.
- [ ] Migrate existing SafeTensors/GGUF/native/ONNX paths incrementally without a flag-day rewrite.
- [ ] Update TASK.md, public support matrix and agent instructions to match the implemented contracts.

**Acceptance:** existing format tests remain green; the first SafeTensors vertical slice can consume the shared contract; no existing supported path regresses.

## 5. Non-goals

- Implementing every format in this task.
- Rewriting existing SafeTensors, GGUF or ONNX parsers.
- Executing arbitrary Python/PyTorch pickle objects in core.
- Promising GPTQ/AWQ/EXL2 kernel execution without separate decoder and kernel evidence.
- Claiming GPU/TPU/NPU because an adapter interface exists.

## 6. Definition of Done

- [ ] Artifact kinds and nested quantization are unambiguous.
- [ ] Content-first detection and deterministic adapter selection are tested.
- [ ] Manifest, resource, ownership and security contracts are versioned.
- [ ] Existing format paths are mapped to shared contracts without regression.
- [ ] SafeTensors can implement the shared adapter contract.
- [ ] Docs and support claims match source/tests.

## 7. Downstream mapping

- TASK_32 consumes T38.0–T38.3 before T32.1 implementation. T38.0–T38.3 are now implemented (SafeTensors adapter first); TASK_32 T32.1 may proceed against this contract, while T38.4–T38.5 security/conformance expansion and adapter migration continue separately.
- TASK_39 implements storage/container adapters.
- TASK_40 defines safe checkpoint conversion/import workflows.
- TASK_41 implements quantized encoding adapters.
- TASK_42 implements graph/framework exchange.
- TASK_43 owns combined conformance and evidence matrix.
