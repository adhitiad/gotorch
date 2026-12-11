# TASK 35 — Native LoRA Adapter Training & Lifecycle

> **Status:** Implemented and locally qualified — T35.0–T35.5 complete on the working tree (audit dan qualification record di `docs/internal/audit/TASK_35_AUDIT_T35.0.md` dan `TASK_35_QUALIFICATION_T35.5.md`): tier CI tiny tied Llama selalu jalan, tier SmolLM2-135M terpin env-gated lulus lokal 2026-12-11 (eval 1.8833→1.7860, reload/restore identik). Native CI belum dikonfirmasi untuk perubahan ini karena tidak ada commit/push yang diinstruksikan; klaim tersebut tidak dibuat di sini.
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

- [x] Audit existing LoRA layers, parameter targeting, `cmd/lora`, optimizer integration, and TASK_6/TASK_7 coverage. (Evidence: [T35.0 audit](../audit/TASK_35_AUDIT_T35.0.md) §§1–2 — `src/peft` LoRA/injection/targeting/merge + bundle interop; `cmd/lora` is a manual single-Linear example; TASK_34 `SFTTrainer`/`LoadedModelRecipe` has zero `peft` references.)
- [x] Identify what is already implemented, what is only an interface/CLI, and what is missing for real model training. (Evidence: audit §3 gaps G1–G7 — the load-bearing gap is G1: `SFTTrainer.getParameters()` reads only the model tree, so adapter A/B in the separate `Adapter` tree can never be stepped or checkpointed today.)
- [x] Select the first supported target projections for the TASK_32 model; keep the initial matrix narrow and explicit. (Evidence: audit §4.2 — query+value attention on every layer (`DefaultLoRATargets`) for the pinned llama/SmolLM2-135M architecture.)
- [x] Avoid duplicate adapter abstractions or a second LoRA implementation. (Evidence: audit §4.1/§4.3 — all work reuses `src/peft`; extra trainable parameters are injected explicitly into the existing `SFTTrainer` instead of a new trainer or model-tree registration.)

### T35.1 — Injection and configuration contract

- [x] Define rank, alpha, scaling, dropout behavior if supported, initialization, dtype, and target-module naming. (Evidence: `LoRAConfig` contract documented in `src/peft/lora.go` — alpha 0 resolves to rank and is stored explicitly via `LoRALinear.Alpha()`/`Rank()`/`Scale`, negative/NaN/Inf alpha rejected, A∼N(0,1/fan_in) and B=0, logical target names `layers.{i}.*`; dropout is explicitly unsupported (no adapter dropout path; wrapped module's own dropout is unaffected). Tests: `TestLoRAAlphaValidationAndEffectiveConfig`, `TestInjectLoRAStoresLogicalTargetAndDerivedDType`.)
- [x] Inject adapters into the selected linear projections without changing unrelated model parameters. (Evidence: pre-existing atomic `InjectLoRAIntoDecoderOnly` retained; `TestInjectLoRAIntoDecoderOnly` proves init parity, frozen model tree, and unrelated projectors untouched.)
- [x] Validate target-module existence and shape compatibility before mutating the model. (Evidence: glob-miss/shape/projector-type rejections retained plus new base↔adapter dtype equality precheck in the preparation phase; `TestInjectLoRARejectsDTypeMismatchBeforeSwap` proves the model is untouched on rejection.)
- [x] Provide deterministic initialization with explicit RNG input. (Evidence: `NewLoRALinear` requires non-nil RNG (A deterministic per seed, B zero — `TestLoRAConstructionValidationAndDeterministicInit`); injection defaults only to the documented `nn.NewRNG(1)` when RNG is nil.)
- [x] Make adapter enable/disable and model train/eval semantics explicit. (Evidence: `LoRALinear.SetEnabled`/`Adapter.SetEnabled` — disabled forward is exactly base-only and binds no A/B gradient; merge state is independent. LoRA forward does not branch on train/eval mode (no adapter dropout), so mode affects only the wrapped module. Tests: `TestLoRALinearEnabledRestoresBaseOutput`, `TestAdapterSetEnabledAppliesToAllWrappers`.)

### T35.2 — Gradient and optimizer isolation

- [x] Freeze the base model by default for LoRA training. (Evidence: injection default freezes the whole model tree; `NewLoadedModelRecipeWithAdapter` additionally rejects any recipe whose model tree has a trainable parameter — `TestT35LoRARecipeValidation`.)
- [x] Verify gradients are present only for selected adapter parameters. (Evidence: `TestLoRAForwardFrozenBaseAndGradients` (no base gradient, A/B gradients pinned) and `TestT35LoRATrainingUpdatesOnlyAdapter` through the real `SFTTrainer`.)
- [x] Verify the optimizer updates adapter parameters and does not update frozen base parameters. (Evidence: `SFTTrainer` gained the additive `WithExtraTrainableParameters` option; recipe variant binds `peft.TrainableParameters(adapter)`; the training test proves B changes while every model parameter stays bit-identical, and checkpoint optimizer state is keyed to adapter parameters (`checkpointParams`). Note B is the parameter that moves first because B=0 at init makes dL/dA=0 on step one.)
- [x] Test zero-grad, repeated steps, cancellation, and failure atomicity. (Evidence: second `Train` call succeeds with finite losses (trainer zero-grad between steps, TASK_34 evidence reused); pre-cancelled context leaves B bit-unchanged; constructor rejections (disabled/merged/unfrozen) publish no recipe — `TestT35LoRATrainingUpdatesOnlyAdapter`, `TestT35LoRARecipeValidation`, `TestSFTTrainerExtraParametersValidation`.)
- [x] Compare gradient values against analytic or finite-difference references where applicable. (Evidence: pre-existing analytic A/B gradients plus new central finite-difference check `TestLoRAGradientFiniteDifference` (eps 1e-6, tol 1e-5 abs+rel) over every A/B element.)

### T35.3 — Adapter persistence and compatibility

- [x] Define a versioned adapter manifest with base-model identity/revision, architecture, target modules, rank, alpha, scaling, dtype, and tensor digests. (Evidence: `AdapterFileManifest` v1 in `src/peft/adapter_file.go` — identity (model ID/revision/architecture), sorted targets (logical, rank, alpha, scaling, dtype, dims), sorted tensors (name, shape, dtype, SHA-256 over canonical float64 values), payload SHA-256, merged/enabled flags; strict JSON parse with per-field bounds in `adapter_file_parse.go`.)
- [x] Save and load adapter tensors using a supported safe format. (Evidence: container magic + length-prefixed manifest/payload + SHA-256 trailer, payload is the existing `StateDict` binary, atomic temp+sync+rename write, bounded reads (2 GiB file / 16 MiB manifest); the legacy `MarshalState` format is unchanged for the interop bundle path. Tests: `TestAdapterFileRoundTrip`, `TestAdapterFileRejectsTamperedAndTruncated`.)
- [x] Reject adapters bound to incompatible model revisions, shapes, or target-module configurations. (Evidence: exact identity equality (no skip mode), live target/tensor shape-dtype equality, payload digest and per-tensor digest checks — `TestAdapterFileRejectsWrongRevisionAndRankWithoutMutation` proves rejection leaves live B bit-unchanged.)
- [x] Ensure adapter loading validates the complete manifest before changing the live model. (Evidence: `LoadAdapterFile` validates container checksum, manifest schema, payload digests, and live compatibility before calling `LoadState`; enabled state applies last — tamper/truncation/wrong-revision tests assert no mutation.)
- [x] Test repeated load/unload and cleanup. (Evidence: round-trip load into a fresh model/adapter reproduces forward output; merged and disabled adapters round-trip (`TestAdapterFileMergedAndDisabledRoundTrip`); removal restores the exact pre-injection model, is terminal for that adapter, rejects a second removal, and a new adapter can re-inject the same model (`TestRemoveLoRAFromDecoderOnly`, `TestRemoveLoRARejectsAdapterNotInjectedIntoModel`).)

### T35.4 — Merge, unmerge, and inference

- [x] Implement or complete merge/unmerge for the supported target projections. (Evidence: pre-existing per-wrapper and per-adapter merge/unmerge retained unchanged; rollback tests `TestAdapterMergeRollbackWhenSecondWrapperFails`/`TestAdapterUnmergeRollbackWhenSecondWrapperFails` still govern.)
- [x] Verify unmerged adapter execution against merged-weight execution within declared numerical tolerances. (Evidence: declared tolerance 1e-5 abs on the Float32 decoder fixture — `TestInjectLoRAIntoDecoderOnly` merged parity plus `TestAdapterMergeCycleAndInterleavedInference`; single-linear Float64 fixture pins merged weights exactly at 1e-12.)
- [x] Verify disabling an adapter restores the base-model output. (Evidence: `SetEnabled(false)` returns exactly the pre-injection base output — `TestLoRALinearEnabledRestoresBaseOutput` (exact, Float64) and merge-cycle test (Float32 decoder).)
- [x] Ensure merge/unmerge is transactional and safe across repeated calls. (Evidence: adapter-level rollback on any wrapper failure (pre-existing tests) plus idempotent double Merge/Unmerge across two cycles with parity at every stage (`TestAdapterMergeCycleAndInterleavedInference`); merged+disabled interaction is independent flags, documented on `SetEnabled`.)
- [x] Verify inference uses the intended adapter revision and does not leak state between requests. (Evidence: file loading binds adapter to base model ID/revision/architecture and rejects mismatches before mutation (T35.3 tests); interleaved inference on two models with different adapters is deterministic and cross-talk-free over 3 rounds (`TestAdapterMergeCycleAndInterleavedInference`).)

### T35.5 — End-to-end LoRA qualification

- [x] Run a bounded LoRA SFT job using the TASK_34 data/training path. (Evidence: [T35.5 qualification record](../audit/TASK_35_QUALIFICATION_T35.5.md) §2–§3 — tiny tied Llama via the real TASK_32 SafeTensors loader (100 Adam steps) and pinned SmolLM2-135M (2 SGD steps, digest-verified snapshot), both through `NewLoadedModelRecipeWithAdapter`/`SFTTrainer`.)
- [x] Verify a training step changes adapter parameters and preserves frozen base parameters. (Evidence: tier CI compares every base parameter bit-exact before/after (unchanged) while B changes (max|B| 19.69 from zero); SmolLM2 tier checks sampled embedding values bit-exact and first-wrapper B changed — record §§2–3.)
- [x] Save and reload an adapter, then reproduce the same output within tolerance. (Evidence: standalone adapter file reload and checkpoint-v4 restore both reproduce eval loss within 1e-6 on tiny tier (diff 0 on the SmolLM2 tier: evalLoaded=evalRestored=1.7859634966201152) — record §§2–3.)
- [x] Record memory, trainable parameter count, adapter size, step time, and inference overhead. (Evidence: record §§2–3 — tiny: 8 tensors/112 elems, 3012-byte adapter, ~1.0–1.2 s/100 epochs, tape-retained allocation ≈1.77 GB over the run (known TASK_34 tape retention, not a T35 regression), LoRA forward overhead 98452 vs 30682 ns/op at batch32/in16/rank4; SmolLM2: 230400 elems, 954686-byte adapter, 23.74 s for 2 steps.)
- [x] Run tests, race tests where applicable, vet, and supported native CI. (Evidence: record §5 — full `go test ./...`, race for `peft`/`training` with gcc, `go vet ./...`, CGO_ENABLED=0 cross-builds (Windows/Linux AMD64, Linux ARM64), benchmark smoke, docs validator all pass locally. Native CI is explicitly **not** claimed: no commit/push was instructed in this conversation, so CI confirmation remains for the owner-directed push.)
- [x] Update LoRA API documentation, examples, compatibility matrix, and known limitations. (Evidence: PEFT contracts in `NEURAL_NETWORKS.md` (including the corrected `LoadState` merged semantics and the training/checkpoint-v4 contract), `KNOWN_LIMITATIONS.md` LoRA bullet with exact boundaries, usage pages `peft`/`cmd-lora` updated in en/id/jp/zh stating `cmd/lora` stays a minimal example while the qualified path is the recipe API; docs validator passes.)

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