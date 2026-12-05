# TASK 11 — PyTorch Compatibility & Migration

> **Status:** Planned
> **Target branch:** `main`
> **Related published contracts:** `docs/public/guides/MODEL_INTEROP.md`, `MIGRATION.md`, `API_STABILITY.md`, `docs/public/api/TENSOR_API.md`, `NEURAL_NETWORKS.md`
> **Dependencies:** TASK_4 numerical semantics; TASK_6 model architecture workflows; TASK_9 inference; TASK_10 model registry.

## 1. Objective

Provide a safe and clearly scoped migration path for users bringing PyTorch models, weights, and workflows into GoTorch. Compatibility means artifact and semantic compatibility for an explicitly supported subset; it does not mean reimplementing the Python PyTorch API or making GoTorch a LibTorch wrapper.

The current main branch supports bounded Safetensors/native model formats and a restricted ONNX import/export subset. Hugging Face config/generation metadata mappings are experimental. The repository explicitly does not read arbitrary `.pt`, `.pth`, `.pkl`, or `pytorch_model.bin` pickle artifacts. Keep that security boundary unless a reviewed, safe conversion design exists.

## 2. Compatibility levels

Use separate labels:

- **Artifact-readable:** parser can read metadata/weights safely.
- **Architecture-mappable:** config/keys map to a GoTorch architecture.
- **Executable:** model constructs and runs.
- **Numerically-parity-verified:** selected outputs match reference within declared tolerances.
- **Training-compatible:** optimizer/autograd/training state can be imported or reconstructed correctly.

A lower level does not imply a higher one.

## 3. Work breakdown

### T11.0 — Compatibility audit and support matrix

- [ ] Audit `src/interop`, ONNX, Safetensors, native container, Hugging Face config/weight mapping, model manifests, and operation registry.
- [ ] Document existing supported/experimental/planned/unsupported mappings by format, opset, dtype, architecture, tokenizer, and runtime.
- [ ] Build a compatibility taxonomy using the five levels above.
- [ ] Identify semantics that differ between PyTorch and GoTorch: indexing, broadcasting, dtype promotion, reduction precision, layout, padding, optimizer, and RNG.
- [ ] Preserve existing bounded parsing and security guarantees.

**Acceptance:** support claims are granular and backed by files, tests, and compatibility fixtures.

### T11.1 — Tensor and operator semantic compatibility

- [ ] Create a mapping for PyTorch tensor dtype, shape, stride, layout, broadcasting, view, mutation, and device semantics.
- [ ] Map supported operators to GoTorch operations with explicit differences.
- [ ] Add golden fixtures for forward results and gradients.
- [ ] Define numeric tolerances per dtype/operation and reduction behavior.
- [ ] Reject unsupported custom ops and dynamic/control-flow graphs with actionable diagnostics.
- [ ] Add migration guide for unsupported or behaviorally different operations.

**Acceptance:** every mapped operator has forward parity and gradient parity where training compatibility is claimed.

### T11.2 — Safe tensor and model artifact migration

- [ ] Expand Safetensors reader/writer compatibility only with bounded parsing, dtype/shape validation, and shard tests.
- [ ] Implement deterministic parameter-name/key mapping for selected architectures.
- [ ] Add support for selected PyTorch model artifacts via safe formats such as Safetensors and restricted ONNX graph import.
- [ ] Support only explicit metadata/schema fields; reject unknown unsafe serialization constructs.
- [ ] Validate tied weights, buffers, shard index, missing/unexpected keys, and metadata limits.
- [ ] Add round-trip tests for model bundles.

**Acceptance:** migrated weights reconstruct the selected GoTorch model and pass inference parity.

### T11.3 — ONNX compatibility

- [ ] Maintain explicit ONNX IR/opset/domain/dtype/operator matrix.
- [ ] Add importer/exporter parity for the selected operator subset.
- [ ] Add shape inference and graph validation before execution planning.
- [ ] Reject control flow, custom domains, dynamic shapes, quantized ops, and unsupported operators until implemented.
- [ ] Test malformed protobuf, excessive graph size, invalid tensor metadata, and resource exhaustion.

**Acceptance:** ONNX support is claimed only for operators and versions with import/export/execute parity, not merely successful parsing.

### T11.4 — PyTorch checkpoint conversion strategy

- [ ] Do not deserialize arbitrary pickle in core GoTorch.
- [ ] Define safe conversion pathways: export state dict as Safetensors, export computation as supported ONNX, or use a separate, audited conversion utility that emits a bounded GoTorch-native artifact.
- [ ] If an optional Python conversion helper is considered, keep it outside core runtime, pin versions, validate produced artifacts in Go, document trusted execution, and never make Python a model runtime dependency.
- [ ] Document how to convert optimizer/scheduler/RNG state when full compatibility is unavailable.
- [ ] Explicitly reject unsupported pickle or custom-object checkpoint payloads.

**Acceptance:** conversion path does not execute untrusted pickle payloads; resulting artifacts are independently validated by GoTorch.

### T11.5 — Training and optimizer migration

- [ ] Define subset mappings for SGD, Adam, AdamW and scheduler state.
- [ ] Map parameter naming, momentum, moments, step count, epsilon, weight decay, and bias correction semantics.
- [ ] Validate optimizer updates against PyTorch reference fixtures.
- [ ] Document unsupported optimizer variants, hooks, distributed state, and custom schedules.
- [ ] Add training checkpoint conversion only after model-state conversion is stable.

**Acceptance:** migrated optimizer state produces matching updates for declared supported cases; otherwise importer rejects or warns with precise limitation.

### T11.6 — Python API and runtime boundary

- [ ] Keep GoTorch public API Go-native.
- [ ] Evaluate optional minimal Python interoperability only if it provides a concrete migration benefit without coupling core builds to Python.
- [ ] Do not promise source-level compatibility with `torch.Tensor`, `torch.nn.Module`, `torch.autograd`, `torch.compile`, or `torch.distributed`.
- [ ] Provide Go examples translating common PyTorch workflows to GoTorch concepts.
- [ ] Keep Python bridge failures isolated from Go runtime correctness.

**Acceptance:** compatibility documentation explicitly distinguishes artifact migration, API translation, and runtime binding.

### T11.7 — Compatibility and regression suite

- [ ] Maintain reference model fixtures with pinned PyTorch version, model config, weights, input, output, and expected tolerance.
- [ ] Test import/export round trips and corrupted artifacts.
- [ ] Test representative CPU and optional backend parity.
- [ ] Add upgrade tests across GoTorch model/container schema versions.
- [ ] Publish unsupported-operation and architecture lists.

**Acceptance:** compatibility claims are reproducible on clean CI and version-pinned references.

## 4. Dependencies and downstream mapping

TASK_11 consumes numerical semantics from TASK_4, model execution from TASK_6, runtime from TASK_9, and distribution/versioning from TASK_10/TASK_13. It provides conversion and parity fixtures for TASK_12.

## 5. Definition of Done

- [ ] Artifact-readable, architecture-mappable, executable, parity-verified, and training-compatible statuses are separate.
- [ ] Safe formats are bounded and validated.
- [ ] Arbitrary pickle deserialization is not introduced into core.
- [ ] Operator/architecture compatibility has pinned fixtures and tolerances.
- [ ] Migration guide covers supported and unsupported workflows.
- [ ] No PyTorch API parity claim exceeds actual tested scope.

## 6. Progress

| Area                     | Main baseline                          | Required gap closure                             |
| ------------------------ | -------------------------------------- | ------------------------------------------------ |
| Safetensors/native       | Bounded formats and integrity metadata | Architecture-bound execution tests               |
| ONNX                     | Restricted import/export subset        | Operator execution and expanded parity           |
| HF config                | Experimental metadata mappings         | Complete architecture/weight/tokenizer workflows |
| PyTorch .pt/.pth/pickle  | Not supported                          | Safe conversion pathway; no unsafe core unpickle |
| Operator parity          | Partial                                | Version-pinned forward/gradient fixtures         |
| Optimizer state          | GoTorch formats exist                  | Explicit compatible conversion subset            |
| Python API compatibility | Not a target                           | Documented Go-native migration recipes           |

**Guardrail:** a PyTorch artifact being readable does not establish API parity, model execution, training compatibility, or numerical equivalence.
