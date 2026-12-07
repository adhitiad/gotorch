# TASK 11 — PyTorch Compatibility & Migration

> **Status:** Implemented for the T11.0–T11.7 scope (see Section 3 evidence); expansion beyond declared subsets requires new pinned fixtures.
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

- [x] Audit `src/interop`, ONNX, Safetensors, native container, Hugging Face config/weight mapping, model manifests, and operation registry.
- [x] Document existing supported/experimental/planned/unsupported mappings by format, opset, dtype, architecture, tokenizer, and runtime.
- [x] Build a compatibility taxonomy using the five levels above.
- [x] Identify semantics that differ between PyTorch and GoTorch: indexing, broadcasting, dtype promotion, reduction precision, layout, padding, optimizer, and RNG.
- [x] Preserve existing bounded parsing and security guarantees.

**Acceptance:** support claims are granular and backed by files, tests, and compatibility fixtures.

**Evidence:** `docs/internal/planning/TASK_11_COMPATIBILITY_AUDIT.md` (audit record), `src/interop/compatibility_audit_test.go` (verification tests), all `go test ./src/interop/...`, `go vet`, `gofmt`, and `CGO_ENABLED=0` cross-builds for Windows AMD64, Linux AMD64 and Linux ARM64 pass.

### T11.1 — Tensor and operator semantic compatibility

- [x] Create a mapping for PyTorch tensor dtype, shape, stride, layout, broadcasting, view, mutation, and device semantics.
- [x] Map supported operators to GoTorch operations with explicit differences.
- [x] Add golden fixtures for forward results and gradients.
- [x] Define numeric tolerances per dtype/operation and reduction behavior.
- [x] Reject unsupported custom ops and dynamic/control-flow graphs with actionable diagnostics.
- [x] Add migration guide for unsupported or behaviorally different operations.

**Acceptance:** every mapped operator has forward parity and gradient parity where training compatibility is claimed.

**Evidence:** `src/interop/pytorch_semantics.go` (dtype/layout/device/view/broadcast semantics, operator mapping with differences and tolerance refs, rejected ops list), `src/interop/pytorch_golden_test.go` (pinned PyTorch 2.4.0 forward and gradient golden fixtures with tolerances), and `docs/public/guides/MODEL_INTEROP.md` (“Migrating PyTorch operations: differences and workarounds” — per-operation migration actions for dtype promotion, in-place updates, indexing/strides, `channels_last`, batched matmul, linear weight layout, conv/pool padding and `count_include_pad`, arbitrary-axis softmax/cat, reshape `-1` inference, permute, exact-vs-tanh GELU, axis reductions, embedding `padding_idx`, dropout/RNG portability, dynamic/control-flow/custom ops, and checkpointing/hooks; presence pinned by `TestT117PublishedUnsupportedListsMatchRegistries`). All `go test ./src/interop/...`, `go vet`, `gofmt` pass.

### T11.2 — Safe tensor and model artifact migration

- [x] Expand Safetensors reader/writer compatibility only with bounded parsing, dtype/shape validation, and shard tests.
- [x] Implement deterministic parameter-name/key mapping for selected architectures.
- [x] Add support for selected PyTorch model artifacts via safe formats such as Safetensors and restricted ONNX graph import.
- [x] Support only explicit metadata/schema fields; reject unknown unsafe serialization constructs.
- [x] Validate tied weights, buffers, shard index, missing/unexpected keys, and metadata limits.
- [x] Add round-trip tests for model bundles.

**Acceptance:** migrated weights reconstruct the selected GoTorch model and pass inference parity.

**Evidence:** `src/interop/t11_2_migration_test.go` (tied-weights duplicate-target detection, buffer validation, metadata limits, round-trip bundle weights-only parity, deterministic key mapping bijection, no-arbitrary-pt rejection). Existing `src/interop/safetensors_loader_test.go`, `src/interop/model_export_test.go`, `src/interop/model_build_test.go` cover shard loading, missing/unexpected keys, strict mode, bundle export/load round-trip with adapter, and tied-weights build rules. All `go test ./src/interop/...`, `go vet`, `gofmt` pass.

### T11.3 — ONNX compatibility

- [x] Maintain explicit ONNX IR/opset/domain/dtype/operator matrix.
- [x] Add importer/exporter parity for the selected operator subset.
- [x] Add shape inference and graph validation before execution planning.
- [x] Reject control flow, custom domains, dynamic shapes, quantized ops, and unsupported operators until implemented.
- [x] Test malformed protobuf, excessive graph size, invalid tensor metadata, and resource exhaustion.

**Acceptance:** ONNX support is claimed only for operators and versions with import/export/execute parity, not merely successful parsing.

**Evidence:** `src/interop/onnx_compatibility_test.go` (shape inference, control-flow/custom-domain/dynamic-shape/quantized/string rejection, import/export/execute parity via compute backend, malformed protobuf, excessive graph size, invalid tensor metadata, resource exhaustion, version range boundaries, operator parity matrix). Existing `onnx_test.go`, `onnx_export_test.go`, `parity_golden_test.go`, `parity_limits_test.go` cover round-trip, export, golden bytes, and limit enforcement. All `go test ./src/interop/...`, `go vet`, `gofmt` pass.

### T11.4 — PyTorch checkpoint conversion strategy

- [x] Do not deserialize arbitrary pickle in core GoTorch.
- [x] Define safe conversion pathways: export state dict as Safetensors, export computation as supported ONNX, or use a separate, audited conversion utility that emits a bounded GoTorch-native artifact.
- [x] If an optional Python conversion helper is considered, keep it outside core runtime, pin versions, validate produced artifacts in Go, document trusted execution, and never make Python a model runtime dependency.
- [x] Document how to convert optimizer/scheduler/RNG state when full compatibility is unavailable.
- [x] Explicitly reject unsupported pickle or custom-object checkpoint payloads.

**Acceptance:** conversion path does not execute untrusted pickle payloads; resulting artifacts are independently validated by GoTorch.

**Evidence:** `src/interop/pytorch_conversion.go` (`PyTorchConversionPath`, `PyTorchConverterRuntime`, `PyTorchConversionPlan.Validate`, `PyTorchConversionPathways`, `ValidateConvertedPyTorchArtifact`, `MarshalStateDictSafetensors`, `WriteStateDictSafetensorsFile`), `src/interop/pytorch_conversion_test.go` (direct pickle rejection, pinned external-converter and trusted-execution requirements, no-Python-runtime rule, external output validation without opening the pickle source, ONNX artifact validation, StateDict-to-Safetensors round trip), `docs/public/guides/MODEL_INTEROP.md` (“PyTorch checkpoint conversion strategy”, including optimizer/scheduler/RNG fallback). Existing `CheckWeightSourceSupported` remains the extension boundary for `.pt`, `.pth`, `.bin`, `.pkl`, `.pickle`, and `.ckpt`. All `go test ./...`, `go vet ./...`, `gofmt -l .`, and `CGO_ENABLED=0` cross-builds for Windows AMD64, Linux AMD64, and Linux ARM64 pass.

### T11.5 — Training and optimizer migration

- [x] Define subset mappings for SGD, Adam, AdamW and scheduler state.
- [x] Map parameter naming, momentum, moments, step count, epsilon, weight decay, and bias correction semantics.
- [x] Validate optimizer updates against PyTorch reference fixtures.
- [x] Document unsupported optimizer variants, hooks, distributed state, and custom schedules.
- [x] Add training checkpoint conversion only after model-state conversion is stable.

**Acceptance:** migrated optimizer state produces matching updates for declared supported cases; otherwise importer rejects or warns with precise limitation.

**Evidence:** `src/interop/pytorch_optimizer.go` (`PyTorchSGDState`, `PyTorchAdamState`, `PyTorchOptimizerSupportMatrix`, `NewSGDFromPyTorchState`, `NewAdamFromPyTorchState`; sanitized-name mapping, coupled SGD/Adam decay versus decoupled AdamW decay, raw moments, per-parameter completed steps, epsilon outside the square root, and bias correction on the next step), `src/interop/pytorch_scheduler.go` (`PyTorchSchedulerState`, supported constant/exponential/step/linear/cosine/warmup kinds, schedule-formula current-LR validation, native scheduler state emission), `src/interop/pytorch_training_checkpoint.go` (`NewTrainingCheckpointFromPyTorchStates`), `src/optim/sgd.go`/`adam.go` (`NewSGDWithState`, `AdamStateSnapshot`, `NewAdamWithState`), `src/interop/pytorch_training_test.go` (pinned PyTorch-formula SGD, coupled Adam, and decoupled AdamW step fixtures; scheduler next-step fixtures; unsupported dampening/Nesterov/maximize/AMSGrad rejection; checkpoint round trip), `src/optim/state_constructor_test.go` (defensive-copy and invalid-snapshot tests), and `docs/public/guides/MODEL_INTEROP.md` (“Training and optimizer migration”). All `go test ./...`, `go vet ./...`, `gofmt -l .`, and `CGO_ENABLED=0` cross-builds for Windows AMD64, Linux AMD64, and Linux ARM64 pass. Local `-race` could not run because this Windows host has no C compiler (`zig` not found); Linux CI remains the race source of truth.

### T11.6 — Python API and runtime boundary

- [x] Keep GoTorch public API Go-native.
- [x] Evaluate optional minimal Python interoperability only if it provides a concrete migration benefit without coupling core builds to Python.
- [x] Do not promise source-level compatibility with `torch.Tensor`, `torch.nn.Module`, `torch.autograd`, `torch.compile`, or `torch.distributed`.
- [x] Provide Go examples translating common PyTorch workflows to GoTorch concepts.
- [x] Keep Python bridge failures isolated from Go runtime correctness.

**Acceptance:** compatibility documentation explicitly distinguishes artifact migration, API translation, and runtime binding.

**Evidence:** `src/interop/pytorch_boundary.go` (`PyTorchCompatibilityKind`, `PyTorchCompatibilityBoundary`, `PyTorchCompatibilityBoundaries`, `LookupPyTorchCompatibilityBoundary`, `ValidatePyTorchCompatibilityBoundaries`; three-kind taxonomy, explicit non-source-compatible rows for `torch.Tensor`, `torch.nn.Module`, `torch.autograd`, `torch.compile`, and `torch.distributed`, and no core Python/PyTorch runtime binding), `src/interop/pytorch_boundary_test.go` (matrix consistency, named-API non-compatibility, defensive copies, external-converter isolation), `src/interop/workflow_example_test.go` (`ExamplePyTorchCompatibilityBoundaries_tensorAutograd`, `ExamplePyTorchCompatibilityBoundaries_moduleLinear`), `docs/public/guides/MODEL_INTEROP.md` (“Python API and runtime boundary”, including the embedding/LibTorch/subprocess evaluation and failure-isolation contract), and `docs/public/guides/KNOWN_LIMITATIONS.md` (public limitation bullet). All `go test ./...`, `go vet ./...`, `gofmt -l .`, `go test -race ./src/interop/...`, and `CGO_ENABLED=0` cross-builds for Windows AMD64, Linux AMD64, and Linux ARM64 pass.

### T11.7 — Compatibility and regression suite

- [x] Maintain reference model fixtures with pinned PyTorch version, model config, weights, input, output, and expected tolerance.
- [x] Test import/export round trips and corrupted artifacts.
- [x] Test representative CPU and optional backend parity.
- [x] Add upgrade tests across GoTorch model/container schema versions.
- [x] Publish unsupported-operation and architecture lists.

**Acceptance:** compatibility claims are reproducible on clean CI and version-pinned references.

**Evidence:** `src/interop/regression_suite_test.go` (pinned PyTorch 2.4.0 forward/gradient fixture versions and tolerances; pinned schema-contract versions for the compatibility matrix, manifest, Hugging Face metadata, Safetensors index, native container, and PyTorch conversion/training/boundary/semantics contracts; deterministic reference-model fixture — llama plan, synthetic deterministic weights, pinned input tokens — with forward-repeat parity and weights-only bundle export/load parity at 1e-5; Safetensors/native/ONNX round trips with truncation/corruption rejection; default CPU registry versus Pure Go reference parity for Add and MatMul; manifest/native/index/HF-config upgrade boundaries; unsupported operator, dtype, architecture, and PyTorch-op lists cross-checked against the published guide), `docs/public/guides/MODEL_INTEROP.md` (explicit Architectures unsupported list and regression-suite versioning bullet). All `go test ./...`, `go vet ./...`, `gofmt -l .`, `go test -race ./src/interop/...`, and `CGO_ENABLED=0` cross-builds for Windows AMD64, Linux AMD64, and Linux ARM64 pass.

## 4. Dependencies and downstream mapping

TASK_11 consumes numerical semantics from TASK_4, model execution from TASK_6, runtime from TASK_9, and distribution/versioning from TASK_10/TASK_13. It provides conversion and parity fixtures for TASK_12.

Upstream contracts consumed:

- **TASK_4 — numerical semantics:** dtype, shape, layout, broadcasting, and operator semantics, exposed here through `src/interop/pytorch_semantics.go` tolerance references to `compute.DefaultTolerance`; pinned forward/gradient fixtures in `src/interop/pytorch_golden_test.go` are expressed against those tolerances.
- **TASK_6 — model execution:** `nn.Module`/`StateDict`/`Context` composition and the transformer decoder-only architecture, parameter-name map, and eager forward path consumed by `BuildAndLoadDecoderOnlyModel`/`LoadModelBundle` and retained as the executable level of the T11.0 taxonomy.
- **TASK_9 — inference runtime:** bundle/session lifecycle boundaries; this workstream claims only the eager load-and-forward subset actually tested and records that the compiler `Session` does not execute `nn` models.
- **TASK_10 — distribution/versioning:** model-hub and manifest versioning discipline, consumed through the versioned compatibility/load manifests, bundle checksums, and shard-index contracts in `src/interop`.
- **TASK_13 — hardening and governance:** bounded parsing before allocation, digest-is-not-authentication semantics, no-pickle core boundary, and release-gate evidence rules applied across every format in this workstream.

Downstream contracts provided:

- **TASK_12 — competitive benchmarks:** conversion and parity fixtures as the correctness prerequisite TASK_12 requires before timing comparisons — PyTorch 2.4.0 forward/gradient golden fixtures, SGD/Adam/AdamW reference-step fixtures, ONNX import/export/execute parity, and the pinned-version regression suite in `src/interop/regression_suite_test.go`. TASK_12's isolated-harness rule for Python is compatible with the T11.4/T11.6 boundary: PyTorch appears only as an external reference, never as a GoTorch runtime dependency.
- **TASK_14 — Go-native model runtime:** the declared Safetensors/native/ONNX/Hugging Face format subsets and compatibility manifests as the model-format compatibility input it depends on.
- **TASK_24 — polyglot interoperability:** the artifact-migration vs API-translation vs runtime-binding taxonomy, the no-core-pickle rule, and the trusted-external-converter contract as the compatibility policy its artifact/protocol work builds on.

## 5. Definition of Done

- [x] Artifact-readable, architecture-mappable, executable, parity-verified, and training-compatible statuses are separate.
  Evidence: the five-level taxonomy in Section 2 and `docs/internal/planning/TASK_11_COMPATIBILITY_AUDIT.md` §1; `SupportStatus` registry semantics in `src/interop/compatibility.go`; the five independent manifest parity dimensions (`config`, `tokenizer`, `weights`, `dtype`, `inference`) in `src/interop/manifest.go`; no registry entry is promoted by a lower-level fixture.
- [x] Safe formats are bounded and validated.
  Evidence: per-format limit types and validated parsers (`onnx.go`, `safetensors.go`, `safetensors_index.go`, `native.go`, `manifest.go`, `huggingface.go`); limit and corruption coverage in `src/interop/parity_limits_test.go`, `parity_golden_test.go`, and `regression_suite_test.go`; digests documented as corruption detection, not authentication, in `MODEL_INTEROP.md`.
- [x] Arbitrary pickle deserialization is not introduced into core.
  Evidence: `CheckWeightSourceSupported` rejection of `.pt`/`.pth`/`.bin`/`.pkl`/`.pickle`/`.ckpt` in `src/interop/model_build.go`; conversion-plan rejection in `src/interop/pytorch_conversion.go`; source-scan guard `TestCompatibilityAuditNoPickleUnpickleInCore` in `src/interop/compatibility_audit_test.go`.
- [x] Operator/architecture compatibility has pinned fixtures and tolerances.
  Evidence: PyTorch 2.4.0 forward/gradient golden fixtures with per-operation tolerances in `src/interop/pytorch_golden_test.go`; SGD/Adam/AdamW reference-step fixtures in `src/interop/pytorch_training_test.go`; ONNX execute-parity fixtures in `src/interop/onnx_compatibility_test.go`; schema-version and fixture-version pins in `src/interop/regression_suite_test.go`.
- [x] Migration guide covers supported and unsupported workflows.
  Evidence: `docs/public/guides/MODEL_INTEROP.md` — supported format/operator/dtype/architecture matrices, conversion strategy (T11.4), training and optimizer migration subset with explicit unsupported variants (T11.5), Python API/runtime boundary (T11.6), and the unsupported-scope lists; format-upgrade rules in `docs/public/guides/MIGRATION.md`.
- [x] No PyTorch API parity claim exceeds actual tested scope.
  Evidence: `src/interop/pytorch_boundary.go` records every named PyTorch API as non-source-compatible manual translation with no core runtime binding, enforced by `src/interop/pytorch_boundary_test.go`; published matrices keep implemented mappings at `experimental` until acceptance parity exists.

## 6. Progress

| Area                     | Main baseline                                                                 | Required gap closure                             |
| ------------------------ | ----------------------------------------------------------------------------- | ------------------------------------------------ |
| Safetensors/native       | Bounded formats and integrity metadata; T11.0 audit complete; T11.7 regression suite complete (reference-model bundle parity, corruption rejection) | Real-checkpoint parity beyond synthetic fixtures |
| ONNX                     | Restricted import/export subset; T11.0 audit complete; T11.3 ONNX compatibility complete; T11.7 regression suite complete | Expanded operator parity only with new pinned fixtures |
| HF config                | Experimental metadata mappings; T11.0 compatibility audit complete            | Complete architecture/weight/tokenizer workflows |
| PyTorch .pt/.pth/pickle  | Not supported in core; T11.0 audit complete; T11.4 conversion strategy complete (direct pickle rejected, safe pathways defined, converted artifacts validated in Go) | Separate audited converter execution remains operator responsibility |
| Operator parity          | Partial; T11.0 audit complete; T11.1 PyTorch semantic mapping + golden fixtures complete; T11.7 regression suite complete (pinned versions/tolerances, CPU-registry vs reference parity) | Expanded fixtures only with new pinned references |
| Optimizer state          | GoTorch formats exist; T11.0 audit complete; T11.5 training/optimizer migration complete (supported SGD/Adam/AdamW + scheduler subset, reference-step parity, native checkpoint assembly) | Expanded optimizer/scheduler variants only with new parity fixtures |
| Python API compatibility | Not a target; T11.0 audit complete; T11.6 boundary complete (artifact migration vs manual API translation vs no core runtime binding; Go examples for tensor/autograd and module translation) | Revisit runtime binding only for a named capability meeting the documented evaluation bar |

**Guardrail:** a PyTorch artifact being readable does not establish API parity, model execution, training compatibility, or numerical equivalence.
