# TASK 34 — End-to-End Native Supervised Fine-Tuning

> **Status:** Planned — specification only; no implementation or qualification is claimed.
> **Target branch:** `main` (subject to the repository's current branch and review policy).
> **Stable baseline:** `v0.2.7`.
> **Proposed release target:** `v1.1.0` (provisional; not locked).
> **Versioning note:** The repository currently records `VERSION=1.0.1-dev`. This backlog does not change `VERSION`, `gotorch.Version`, `Makefile`, `BASE_REF`, tags, or release metadata. If `v1.1.0` is formally selected, perform that version-target transition under `docs/release/VERSIONING.md` as a separate reviewed change.

> **Priority:** P0
> **Dependencies:** TASK_27, TASK_32; reuse TASK_7 and TASK_8
> **Related:** [TASK.md](TASK.md) §3.2; [TASK_6.md](TASK_6.md); [TASK_7.md](TASK_7.md); [TASK_8.md](TASK_8.md); [NEURAL_NETWORKS.md](../../public/api/NEURAL_NETWORKS.md); [AUTOGRAD_API.md](../../public/api/AUTOGRAD_API.md)

## 1. Problem statement

GoTorch already has training-related packages, CLI entry points, data infrastructure, optimizers, autograd, and training work recorded in TASK_7. Those components do not automatically prove that a loaded decoder language model can complete a supervised fine-tuning (SFT) step end to end. The missing proof is the integrated path from chat/instruction examples through tokenization, batching, forward execution, masked loss, backward propagation, optimizer update, checkpoint persistence, and resume.

TASK_34 is an integration and gap-closure workstream. It must audit and reuse existing trainer, data, loss, optimizer, and checkpoint implementations rather than duplicating them. The current `cmd/sft` example trains a small MLP, while `src/training/sft_trainer.go`, `src/data/sft_collate.go`, and `src/data/chat_template.go` already provide SFT-related foundations. The uncovered proof is specifically model-backed causal-language-model SFT, not the existence of an SFT command or trainer API.

## 2. Goals

- Establish a small, reproducible native-Go SFT workflow for one model architecture with checkpoint loading qualified by TASK_32.
- Validate that gradients reach the intended trainable parameters and that an optimizer step changes them correctly.
- Preserve deterministic behavior and explicit memory limits on the CPU reference path.
- Prove checkpoint save/load and training resume for the declared model and optimizer state.
- Keep the first training fixture small enough to run in CI or a documented bounded test environment.

## 3. Checklist

### T34.0 — Existing training-path audit

- [ ] Audit `cmd/sft`, `src/training`, `src/data`, `src/nn`, `src/optim`, loss functions, autograd, and checkpoint code.
- [ ] Map existing TASK_7 acceptance evidence to the selected model-backed SFT workflow.
- [ ] Identify missing integration points rather than reimplementing an existing trainer or DataLoader.
- [ ] Choose a deterministic small model/config and a tiny redistributable instruction fixture.

### T34.1 — Instruction data and tokenization

- [ ] Define the supported instruction/chat record schema and template version.
- [ ] Verify tokenizer revision, special-token IDs, BOS/EOS policy, truncation, and padding behavior.
- [ ] Implement or complete batching/collation using existing data-engine contracts.
- [ ] Define label construction and ignore-index semantics so prompt tokens and padding are not accidentally trained as target text.
- [ ] Reject malformed examples and over-limit sequences before creating unbounded tensors.

### T34.2 — Model-backed forward, loss, and backward

- [ ] Connect the TASK_32 loaded model to the existing training forward interface.
- [ ] Use the eager model forward/backward path for training and prove gradient flow through every selected trainable decoder operation. TASK_33 is an inference/compiler workstream and is not a prerequisite for SFT; do not imply compiled backward/training support.
- [ ] Implement or complete causal language-model loss over valid target tokens.
- [ ] Verify attention masks, padding masks, and loss masks independently.
- [ ] Prove gradients propagate through the selected decoder operations to intended parameters.
- [ ] Reject unsupported differentiable operations explicitly; do not silently detach or substitute gradients.

### T34.3 — Optimizer and training-step behavior

- [ ] Reuse supported optimizers and their state semantics from TASK_7.
- [ ] Verify zero-grad, accumulation, clipping, optimizer-step ordering, and parameter ownership.
- [ ] Verify frozen/non-trainable parameters remain unchanged.
- [ ] Verify finite loss and gradients for the deterministic fixture; test NaN/Inf failure behavior.
- [ ] Record step-level memory and allocation behavior.

### T34.4 — Checkpoint, resume, and reproducibility

- [ ] Save model weights, optimizer state, scheduler state when used, RNG state where supported, tokenizer/template identity, and training-step metadata.
- [ ] Validate checkpoint schema, integrity, bounds, and compatibility before mutating live training state.
- [ ] Resume from a checkpoint and compare the next-step result with an uninterrupted reference run within declared tolerances.
- [ ] Verify failed save/load and cancellation do not expose partial checkpoint or training state.
- [ ] Document which state elements are and are not reproducibly restored.

### T34.5 — End-to-end qualification

- [ ] Run a complete small SFT job using Go tooling only on the declared CPU baseline.
- [ ] Verify loss decreases on a deterministic overfit fixture without using that result as a general model-quality claim.
- [ ] Verify checkpoint reload and inference from the resulting model.
- [ ] Record command, model/config, dataset digest, tokenizer/template revision, optimizer, hyperparameters, hardware, OS, Go version, and memory measurements.
- [ ] Run tests, race tests where applicable, vet, and supported native CI.
- [ ] Update training docs, examples, CLI help, known limitations, and model/training support matrix.

## 4. Non-goals

- Claiming competitive large-model training throughput from a tiny fixture.
- Requiring a 0.5B or larger model to train fully on every CI runner.
- Adding a second training engine where TASK_7 already owns the trainer lifecycle.
- Claiming distributed training from local or single-process tests; TASK_31 remains the separate-host qualification workstream.
- Claiming compiled training/backward support from inference-only compiler lowering.

## 5. Exit criteria

- A Go-native end-to-end SFT job completes for a declared small decoder model and dataset.
- Loss masking, gradient propagation, optimizer updates, and frozen-parameter behavior are covered by tests.
- Checkpoint save/load/resume is validated against an uninterrupted reference.
- The workflow builds and runs without invoking a Python interpreter or foreign-language runtime in the core path.
- The public support matrix states the exact model, data template, dtype, optimizer, and platform boundary.

A CLI command that parses arguments or writes a checkpoint without completing the integrated training step does not satisfy this task.