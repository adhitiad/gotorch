# TASK 39 — Tensor Storage, Container & Shard Format Adapters

> **Status:** Planned — specification only; no additional format adapter is claimed.
> **Target branch:** main
> **Proposed release checkpoint:** v1.2.0 (provisional).
> **Priority:** P1.
> **Dependencies:** TASK_38; TASK_14; TASK_15; TASK_19; TASK_32; TASK_36.

## 1. Objective

Integrate concrete tensor-storage and model-container formats through TASK_38 without duplicating existing SafeTensors, GGUF, native-container or ONNX implementations.

A suffix is not a format contract. A new adapter requires a published specification, exact producer/version scope, limits and conformance fixtures.

## 2. Candidate format scope

| Format                  | Required treatment                                                                                                 |
| ----------------------- | ------------------------------------------------------------------------------------------------------------------ |
| SafeTensors             | Reuse current parser; qualify single-file, indexed shards, metadata and lazy/mapped lifecycle with TASK_32/TASK_15 |
| GGUF                    | Reuse current reader/registry; integrate via TASK_38; GGUF K-quant extension remains in TASK_36                    |
| GoTorch native artifact | Reuse/version the native container; define schema and migration behavior                                           |
| NPY / NPZ               | Add a documented NumPy subset with bounded headers, dtype, shape, endian and archive limits                        |
| Raw tensor payload      | Accept only with explicit versioned manifest for dtype, shape, byte order, layout, offset, length and checksum     |
| .bin / .ckpt / .tensor  | Treat as ambiguous suffixes. Require known producer/specification and validated content                            |

ONNX protobuf and external tensor data remain graph/model exchange concerns owned by TASK_42, with existing behavior governed by TASK_11.

## 3. Work breakdown

### T39.0 — Format inventory and selection

- [ ] Map existing parsers, registries, manifest schemas, shard indexes and mapped-storage paths.
- [ ] Select exact specifications and versions for new adapters; document why each is needed.
- [ ] Identify overlap with TASK_32 SafeTensors, TASK_36 GGUF K-quants and TASK_11 ONNX.

**Acceptance:** every selected adapter has a named specification, pinned fixtures, license review and non-overlapping ownership.

### T39.1 — Common storage adapter integration

- [ ] Integrate existing SafeTensors, GGUF and GoTorch-native paths with TASK_38 contracts.
- [ ] Preserve parser limits and diagnostics.
- [ ] Define single-file, multi-file and indexed-shard resolution with deterministic ordering and duplicate rejection.
- [ ] Preserve tensor metadata and aliases without unnecessary materialization.
- [ ] Extend GGUF tensor decoding to BF16 as a distinct GGML type (pinned upstream ggml enumeration and block layout): register the type, decode BF16 bits to Float32 reference values with golden fixtures covering NaN/Inf/signed zero, and keep it separate from F16. This is storage decoding only; it does not add BF16 as a model compute target and does not absorb TASK_36 K-quant work.

**Acceptance:** current format regression tests and common adapter conformance pass.

### T39.2 — NPY / NPZ tensor adapters

- [ ] Implement only explicitly selected NPY versions, dtypes, byte orders, ranks and shape semantics.
- [ ] Add bounded NPZ extraction with path-traversal rejection, compressed/uncompressed size limits, entry limits and decompression budgets.
- [ ] Reject object/pickle arrays and unsupported dtype descriptors.
- [ ] Map arrays into canonical tensor metadata without silent dtype conversion.

**Acceptance:** pinned NumPy fixtures match shape, dtype, byte order and values; malformed archives fail safely.

### T39.3 — Explicit raw-tensor manifest adapter

- [ ] Define versioned raw-tensor schema including offsets, alignment, layout, endianness, checksums and shard identity.
- [ ] Validate offset/length overflow and file-range containment before mapping or reading.
- [ ] Reuse TASK_15 mapped-storage handles where safe.
- [ ] Require explicit manifest; never infer dimensions or dtype from .tensor or .bin suffix.

**Acceptance:** deterministic round-trip and adversarial offset/length tests pass on supported platforms.

### T39.4 — Large-model and shard lifecycle

- [ ] Add bounded lazy reads and deterministic multi-shard loading.
- [ ] Test concurrent reads, cancellation, close/reopen, handle accounting and partial-shard rollback.
- [ ] Verify integrity before publishing a model revision to TASK_19.
- [ ] Keep memory accounting/residency consistent with TASK_15.

**Acceptance:** repeated load/close and failed loads leave no leaked handles, stale indexes or partially published model state.

### T39.5 — Adapter compatibility documentation

- [ ] Publish a matrix of format version, producer, dtype, tensor semantics, sharding, memory mode and platform.
- [ ] Document ambiguous suffixes and conversion routes.
- [ ] Extend CLI only where it fits TASK_10's existing inspection/validation/conversion contracts.

**Acceptance:** documentation matches parser behavior and formats are versioned separately.

## 4. Non-goals

- Arbitrary .bin, .ckpt or .tensor parsing without producer specification.
- Rewriting SafeTensors or GGUF readers.
- Graph execution/operator conversion (TASK_42).
- Legacy Python pickle loading (TASK_40).
- Quantization kernel implementation (TASK_41).

## 5. Definition of Done

- [ ] Selected adapters implement TASK_38 and pass conformance.
- [ ] SafeTensors/GGUF/native regressions remain green.
- [ ] NPY/NPZ and raw tensor scope is explicit, bounded and pinned.
- [ ] Mapped-storage and multi-shard lifecycles pass resource/race tests.
- [ ] Compatibility and migration docs are published.
