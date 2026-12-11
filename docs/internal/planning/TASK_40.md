# TASK 40 — PyTorch & External-Framework Checkpoint Import

> **Status:** Planned — safe conversion/import specification only; arbitrary pickle loading is not supported or claimed.
> **Target branch:** main
> **Proposed release checkpoint:** v1.2.0 (provisional).
> **Priority:** P1.
> **Dependencies:** TASK_11; TASK_24; TASK_32; TASK_38; TASK_39; TASK_13.

## 1. Objective

Provide controlled migration paths for checkpoints produced by PyTorch and other frameworks while preserving the rule that GoTorch core must not execute arbitrary Python or deserialize untrusted pickle payloads.

Extensions .pt, .pth, .bin and .ckpt do not uniquely identify serialization. A file named pytorch_model.bin may be pickle-backed; .ckpt is used by unrelated producers. Detect by verified structure and producer context.

## 2. Supported migration boundary

- GoTorch core accepts only bounded, explicitly specified output formats such as SafeTensors or versioned GoTorch-native artifacts.
- A separate conversion workflow may use a pinned external framework tool for trusted input. It must be operator-invoked, documented, reproducible and independent from GoTorch runtime.
- Never auto-run conversion when a model loader encounters an unfamiliar extension.
- Do not describe weights_only mode, a separate process or a container by itself as a complete security sandbox. Trust and isolation requirements must remain explicit.
- Untrusted pickle remains rejected. Prefer trusted-source, non-executable interchange artifacts.

## 3. Candidate sources

| Source                | Policy                                                                                     |
| --------------------- | ------------------------------------------------------------------------------------------ |
| PyTorch .pt / .pth    | No direct core pickle deserialization; trusted-source conversion followed by Go validation |
| pytorch_model.bin     | Ambiguous/potentially pickle-backed; conversion workflow, not suffix-based loading         |
| .ckpt                 | Identify producer and serialization schema; reject unknown dialects                        |
| TensorFlow checkpoint | Pinned export to supported tensor container or separately audited non-executable reader    |
| Flax/JAX/Orbax        | Exact checkpoint schema and array types; version-pinned export or dedicated safe adapter   |
| MLX artifacts         | Exact model package and weight schema; explicit export or dedicated adapter                |

## 4. Work breakdown

### T40.0 — Checkpoint threat model and producer inventory

- [ ] Inventory real checkpoint samples, serialization versions and producer metadata.
- [ ] Classify binary formats as safe tensor containers, structured archives, graph packages or executable serialization.
- [ ] Reconfirm TASK_11 no-pickle rule and TASK_24 external-tool boundary.
- [ ] Document trust levels and conversion dependency risks.

**Acceptance:** each candidate has named producer/version, threat model and permitted import path.

### T40.1 — Conversion artifact contract

- [ ] Define command/API for source, explicit trust acknowledgement, converter identity/version and output destination.
- [ ] Emit TASK_38 manifest with source provenance, conversion parameters, checksums, architecture, tensor list and skipped/unsupported keys.
- [ ] Make output deterministic where source permits; report nondeterministic metadata separately.
- [ ] Never execute converter automatically from core loader.

**Acceptance:** converted artifacts can be independently validated in Go without importing the source framework.

### T40.2 — PyTorch checkpoint conversion

- [ ] Pin supported PyTorch/exporter versions and state-dict schemas.
- [ ] Convert trusted input to SafeTensors or GoTorch-native artifact.
- [ ] Preserve tied weights, aliases, tensor names, dtype and architecture config.
- [ ] Reject arbitrary Python objects, custom classes, optimizer objects and unsupported storage variants.
- [ ] Emit actionable failure diagnostics and conversion report.

**Acceptance:** pinned golden checkpoints match tensor keys, shapes, dtypes and values; model parity remains a separate TASK_43 gate.

### T40.3 — TensorFlow, Flax/JAX and MLX migration

- [ ] Select exact versions and schemas for each framework.
- [ ] Prefer non-executable exported arrays/tensors.
- [ ] Define variable/parameter-name mapping and layout conversion.
- [ ] Keep optional framework libraries outside core/runtime dependencies.

**Acceptance:** each framework adapter has independent fixtures, licensing review and value/shape/dtype parity.

### T40.4 — Converter supply chain and operations

- [ ] Pin converter source, toolchain and dependencies; record license and checksums.
- [ ] Require explicit source trust and operator invocation; process separation alone is not a sandbox.
- [ ] Bound input/output size, runtime, disk usage and file count.
- [ ] Validate output with GoTorch readers, manifest verifier and resource limits.
- [ ] Keep credentials and model payloads out of logs.

**Acceptance:** reproducible conversion evidence and security review exist for every published workflow.

### T40.5 — Migration guide and support matrix

- [ ] Document direct-load, conversion-required and unsupported states per producer/version.
- [ ] Publish exact commands, trust warnings, output formats and parity limitations.
- [ ] Add migration tests to TASK_43 matrix.

**Acceptance:** no blanket .pt/.pth/.bin/.ckpt support claim.

## 5. Non-goals

- Arbitrary pickle execution/deserialization in GoTorch core.
- Requiring Python for inference/training after conversion.
- Every historical framework checkpoint dialect.
- Treating weight conversion as architecture or forward compatibility.

## 6. Definition of Done

- [ ] Every supported source has a pinned schema and safe import procedure.
- [ ] Core rejects arbitrary pickle-backed and unknown checkpoint dialects.
- [ ] Converted outputs pass TASK_38/TASK_39 validation.
- [ ] Tensor, architecture and model parity have independent evidence.
- [ ] Converter supply chain and trust boundaries are documented.
