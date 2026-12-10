# TASK 35 — Native LoRA Adapter Training & Lifecycle

> **Status:** Planned — specification only; no implementation or qualification is claimed.
> **Target branch:** `main` (subject to the repository's current branch and review policy).
> **Stable baseline:** `v0.2.7`.
> **Proposed release target:** `v1.1.0` (provisional; not locked).
> **Versioning note:** The repository currently records `VERSION=1.0.1-dev`. This backlog does not change `VERSION`, `gotorch.Version`, `Makefile`, `BASE_REF`, tags, or release metadata. If `v1.1.0` is formally selected, perform that version-target transition under `docs/release/VERSIONING.md` as a separate reviewed change.

> **Priority:** P1
> **Dependencies:** TASK_32, TASK_34
> **Related:** [TASK.md](TASK.md) §3.2; [TASK_6.md](TASK_6.md); [TASK_7.md](TASK_7.md); [TASK_14.md](TASK_14.md); [TASK_34.md](TASK_34.md); [KNOWN_LIMITATIONS.md](../../public/guides/KNOWN_LIMITATIONS.md)

## 1. Problem statement

GoTorch contains fine-tuning-related primitives and a LoRA command path, but the presence of adapter APIs, parameter targeting, or a CLI does not prove model-backed LoRA training is complete. This task qualifies adapter injection, gradient isolation, serialization, recovery, and merge behavior for the first architecture supported by TASK_32 and the SFT workflow in TASK_34.

The initial scope is conventional LoRA on selected linear projections. The repository already has `src/peft/` (including LoRA, injection, targeting, and other adapter families), `cmd/lora/`, and a separate quantization-side `QLoRALayer`. The current CLI example demonstrates a small Linear layer, not a loaded decoder checkpoint. TASK_35 must qualify the existing `src/peft` path against the TASK_32 model; it must not introduce a second PEFT package or reimplement LoRA. QLoRA and other PEFT families remain outside this task unless separately specified and tested.

## 2. Goals

- Audit and reuse existing adapter and fine-tuning code.
- Complete one model-backed LoRA training path with the base model frozen.
- Make adapter identity, base-model revision, target modules, rank, alpha, scaling, and dtype explicit.
- Persist and restore adapters independently of the base checkpoint.
- Prove merge/unmerge numerical parity and checkpoint lifecycle correctness.

## 3. Checklist

### T35.0 — Adapter implementation audit

- [ ] Audit existing LoRA layers, parameter targeting, `cmd/lora`, optimizer integration, and TASK_6/TASK_7 coverage.
- [ ] Identify what is already implemented, what is only an interface/CLI, and what is missing for real model training.
- [ ] Select the first supported target projections for the TASK_32 model; keep the initial matrix narrow and explicit.
- [ ] Avoid duplicate adapter abstractions or a second LoRA implementation.

### T35.1 — Injection and configuration contract

- [ ] Define rank, alpha, scaling, dropout behavior if supported, initialization, dtype, and target-module naming.
- [ ] Inject adapters into the selected linear projections without changing unrelated model parameters.
- [ ] Validate target-module existence and shape compatibility before mutating the model.
- [ ] Provide deterministic initialization with explicit RNG input.
- [ ] Make adapter enable/disable and model train/eval semantics explicit.

### T35.2 — Gradient and optimizer isolation

- [ ] Freeze the base model by default for LoRA training.
- [ ] Verify gradients are present only for selected adapter parameters.
- [ ] Verify the optimizer updates adapter parameters and does not update frozen base parameters.
- [ ] Test zero-grad, repeated steps, cancellation, and failure atomicity.
- [ ] Compare gradient values against analytic or finite-difference references where applicable.

### T35.3 — Adapter persistence and compatibility

- [ ] Define a versioned adapter manifest with base-model identity/revision, architecture, target modules, rank, alpha, scaling, dtype, and tensor digests.
- [ ] Save and load adapter tensors using a supported safe format.
- [ ] Reject adapters bound to incompatible model revisions, shapes, or target-module configurations.
- [ ] Ensure adapter loading validates the complete manifest before changing the live model.
- [ ] Test repeated load/unload and cleanup.

### T35.4 — Merge, unmerge, and inference

- [ ] Implement or complete merge/unmerge for the supported target projections.
- [ ] Verify unmerged adapter execution against merged-weight execution within declared numerical tolerances.
- [ ] Verify disabling an adapter restores the base-model output.
- [ ] Ensure merge/unmerge is transactional and safe across repeated calls.
- [ ] Verify inference uses the intended adapter revision and does not leak state between requests.

### T35.5 — End-to-end LoRA qualification

- [ ] Run a bounded LoRA SFT job using the TASK_34 data/training path.
- [ ] Verify a training step changes adapter parameters and preserves frozen base parameters.
- [ ] Save and reload an adapter, then reproduce the same output within tolerance.
- [ ] Record memory, trainable parameter count, adapter size, step time, and inference overhead.
- [ ] Run tests, race tests where applicable, vet, and supported native CI.
- [ ] Update LoRA API documentation, examples, compatibility matrix, and known limitations.

## 4. Non-goals

- QLoRA, NF4/FP4 optimizer states, DoRA, IA3, prompt tuning, or prefix tuning.
- Claiming full PEFT parity with the Python ecosystem.
- Training every transformer architecture or arbitrary module type.
- Treating adapter serialization as proof of model-backed fine-tuning.

## 5. Exit criteria

- LoRA adapters train against one supported checkpoint and selected target projections.
- Base weights remain unchanged while frozen; adapter gradients and updates are independently tested.
- Save/load, revision compatibility, merge/unmerge, and inference behavior pass conformance tests.
- The declared model-backed workflow is reproducible and documented with its exact limitations.