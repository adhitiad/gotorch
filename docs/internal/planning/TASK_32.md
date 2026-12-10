# TASK 32 — Native Model Checkpoint Assembly & Loading

> **Status:** In progress — T32.0 source/test audit and fixture selection complete (see [audit report](../audit/TASK_32_AUDIT_T32.0.md)); T32.1–T32.5 remain open. No real Hugging Face checkpoint is qualified yet.
> **Target branch:** `main` (subject to the repository's current branch and review policy).
> **Stable baseline:** `v0.2.7`.
> **Proposed release target:** `v1.1.0` (provisional; not locked).
> **Versioning note:** The repository currently records `VERSION=1.0.1-dev`. This backlog does not change `VERSION`, `gotorch.Version`, `Makefile`, `BASE_REF`, tags, or release metadata. If `v1.1.0` is formally selected, perform that version-target transition under `docs/release/VERSIONING.md` as a separate reviewed change.

> **Priority:** P0
> **Architecture prerequisite:** [TASK_38](TASK_38.md), especially T38.0–T38.3. T32.1 must consume the shared artifact and adapter contract, not create a SafeTensors-only universal abstraction.
> **Related:** [TASK.md](TASK.md) §3.2; [TASK_6.md](TASK_6.md); [TASK_14.md](TASK_14.md); [TASK_15.md](TASK_15.md); [TASK_19.md](TASK_19.md) (registry); [TASK_30.md](TASK_30.md); [MODEL_INTEROP.md](../../public/guides/MODEL_INTEROP.md); [KNOWN_LIMITATIONS.md](../../public/guides/KNOWN_LIMITATIONS.md)

## 1. Problem statement

GoTorch already has bounded model-format readers, tokenizer/model metadata paths, GGUF inference work, mapped storage, and model-registry foundations. Those components must not be mistaken for a general Hugging Face checkpoint assembly pipeline. A usable loader must bind a declared architecture configuration, tokenizer, weight index, tensor files, parameter names, shapes, dtypes, and model implementation into one validated model instance.

This workstream closes the gap for a deliberately small, source-backed model support matrix. It extends TASK_6 and TASK_14; it does not replace them or claim universal Hugging Face compatibility.

### Repository baseline observed on 2026-12-10

The current `main` snapshot already contains SafeTensors parsing/index/loader code (`src/interop/safetensors.go`, `safetensors_index.go`, `safetensors_loader.go`), Hugging Face metadata/planning/mapping/build components (`huggingface_config.go`, `huggingface_arch.go`, `huggingface_plan.go`, `model_mapping.go`, `model_build.go`), and GGUF model loading/runtime code under `src/inference/`. These are existing building blocks, **not proof** that a selected SafeTensors checkpoint is assembled into a complete executable decoder model. T32.0 must trace source and tests before adding code.

## 2. Goals

- Audit existing config, tokenizer, SafeTensors, GGUF, registry, weight-mapping, and model-construction code before adding implementations.
- First SafeTensors target: llama / LlamaForCausalLM using HuggingFaceTB/SmolLM2-135M-Instruct pinned in the T32.0 audit. Qwen2.5 SafeTensors remains a later target because its attention-bias mapping is not yet wired through the Hugging Face builder.
- Make checkpoint assembly strict, bounded, deterministic, and memory-budget aware.
- Prove the loaded parameters are actually consumed by the selected model's forward path.
- Publish an architecture/format/dtype/platform support matrix based on tests and real fixtures.

## 3. Checklist

### T32.0 — Existing capability and gap audit

- [x] Inventory model configuration parsing, tokenizer loading, SafeTensors/GGUF readers, shard-index handling, model registry, parameter naming, and model builders. (Evidence: [T32.0 audit](../audit/TASK_32_AUDIT_T32.0.md) §§2–4.)
- [x] Trace the existing serialized SafeTensors test fixture from file bytes through shard index, tensor loading, StateDict, model parameter binding, and forward execution; separately trace the real Qwen2.5 GGUF path from TASK_30. The HF test fixture is synthetic, not a real external checkpoint. (Evidence: audit §3.)
- [x] Separate metadata parsing, tensor-file/index decoding, parameter assembly, tokenizer loading, and executable-model support in the audit. (Evidence: audit §§2–5.)
- [x] Reuse existing SafeTensors, HF config/mapping/build, tokenizer, and GGUF implementations; record actual gaps and explicitly prohibit a duplicate loader. (Evidence: audit §§4–6.)
- [x] Select llama / LlamaForCausalLM and pin HuggingFaceTB/SmolLM2-135M-Instruct to the exact revision, artifact, Apache-2.0 license, and SHA-256 recorded in the audit. Selection is complete; execution and qualification remain open under T32.1–T32.5. (Evidence: audit §5.)

### T32.1 — Model and checkpoint assembly contract

- [ ] Define the supported model-config schema and versioning behavior.
- [ ] Define checkpoint manifest/index semantics, shard resolution, duplicate names, and deterministic parameter ordering.
- [ ] Define the mapping from checkpoint names to model parameters, including documented aliases and tied weights.
- [ ] Define dtype conversion policy, shape validation, unsupported tensor handling, and strict-versus-explicitly-permissive modes.
- [ ] Ensure missing, unexpected, duplicated, or incompatible tensors produce actionable errors; never silently initialize a missing pretrained parameter.

### T32.2 — Tensor-file and shard loading

- [ ] Add a bounded single-file SafeTensors entry path for standard Hugging Face model.safetensors checkpoints that currently have no shard index; reuse the existing reader and strict key validation rather than inventing a second parser.
- [ ] Audit the current SafeTensors implementation before extending it; support only the format revision and dtype set covered by tests.
- [ ] Load single-file and indexed multi-shard checkpoints for the selected architecture.
- [ ] Validate header sizes, offsets, tensor byte ranges, overlap, dimensions, dtype, and integer overflow before allocation or slicing.
- [ ] Bound file size, tensor count, metadata size, shard count, and total materialized bytes.
- [ ] Ensure file-backed or mapped storage lifetimes remain valid for the lifetime of tensors that depend on them.
- [ ] Reject unsupported formats explicitly; do not add `.pt`, `.pth`, `.ckpt`, pickle, or arbitrary Python deserialization to the Go core.

### T32.3 — Parameter binding and model construction

- [ ] Implement or complete the selected architecture's parameter-name mapping.
- [ ] Verify every required model parameter is bound exactly once, except explicitly documented tied/shared parameters.
- [ ] Verify tensor shape and dtype against the model configuration before publishing the model instance.
- [ ] Integrate tokenizer vocabulary size, special-token IDs, embedding dimensions, and output-head dimensions. Require exact token-ID parity against the pinned Hugging Face tokenizer before declaring the model executable.
- [ ] Ensure a failed load leaves no partially published model and releases all temporary handles.
- [ ] Provide a deterministic model summary listing architecture, parameter count, tensor count, dtype, storage mode, and source revision.

### T32.4 — Memory, lifecycle, and security

- [ ] Integrate loading with the existing allocator, mapped-storage lifecycle, residency policy, and memory budgets.
- [ ] Measure peak resident memory during index parsing, shard reads, tensor mapping, conversion, and final binding.
- [ ] Support context cancellation at safe boundaries and guarantee rollback/cleanup on cancellation.
- [ ] Treat model files and manifests as untrusted input; enforce bounds before allocation and reject path traversal in shard references.
- [ ] Keep secrets, local paths, and sensitive environment data out of logs and returned errors.
- [ ] Verify repeated load/close cycles and concurrent loads do not leak handles or corrupt shared state.

### T32.5 — Real-checkpoint qualification and documentation

- [ ] Pin the selected model repository revision, exact file names, license, and SHA-256 digests.
- [ ] Verify tensor counts, selected parameter values, tokenizer IDs, model dimensions, and deterministic forward outputs.
- [ ] Run malformed/truncated/oversized/duplicate-shard fixtures and memory-budget exhaustion tests.
- [ ] Run package tests, race tests where applicable, vet, and the supported native CI matrix.
- [ ] Update MODEL_INTEROP, KNOWN_LIMITATIONS, model-loading API docs, and the canonical support matrix.
- [ ] State exactly which architecture, tokenizer, checkpoint format, tensor types, and platforms are verified.

## 4. Non-goals

- Supporting every Hugging Face architecture or every SafeTensors dtype.
- Implementing Python pickle or direct `torch.load` compatibility.
- Treating config parsing, tokenizer parsing, or successful tensor-file parsing as proof of executable model loading.
- Claiming complete GPTQ/AWQ/EXL2 checkpoint assembly or QLoRA support through isolated dequantization primitives.
- Replacing the existing bounded GGUF path without a migration and parity plan.

## 5. Dependencies

- TASK_38 T38.0–T38.3: canonical artifact identity/detection, adapter lifecycle/capability and model/tensor manifest contracts. Complete this contract before implementing T32.1.

- Existing tensor/storage and memory lifecycle contracts.
- TASK_6 model/tokenizer design and TASK_14 model runtime work.
- TASK_15 mapped storage and residency budgets.
- TASK_19 registry/manifest integrity where applicable.
- TASK_30 real-checkpoint and inference evidence.

## 6. Exit criteria

- One explicitly named model architecture loads from a pinned, redistributable checkpoint through a Go-native path.
- Required parameter coverage is strict and auditable; missing or incompatible weights fail before the model is exposed.
- The loaded model executes a deterministic forward/inference fixture using those loaded weights.
- Loading is bounded, cancellable, leak-tested, and protected against malformed file metadata.
- Documentation states the exact tested subset and preserves all unsupported boundaries.

A passing parser test alone does not satisfy this task.