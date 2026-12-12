# TASK 32 — Native Model Checkpoint Assembly & Loading

> **Status:** Complete — T32.0–T32.5 implemented and verified: local env-gated qualification against the pinned SmolLM2 snapshot passed (all digests/values/forward checks), and the native CI matrix ran green on commit `066ef30` ([Go CI 48575007263](https://github.com/adhitiad/gotorch/actions/runs/48575007263), [docs validation 48575007231](https://github.com/adhitiad/gotorch/actions/runs/48575007231)). The qualified subset is exactly one pinned llama checkpoint — see §3 T32.5 and MODEL_INTEROP for its boundaries.
> **Target branch:** `main` (subject to the repository's current branch and review policy).
> **Stable baseline:** `v0.2.7`.
> **Proposed release target:** `v1.1.0` (provisional; not locked).
> **Versioning note:** The repository currently records `VERSION=1.0.1-dev`. This backlog does not change `VERSION`, `gotorch.Version`, `Makefile`, `BASE_REF`, tags, or release metadata. If `v1.1.0` is formally selected, perform that version-target transition under `docs/release/VERSIONING.md` as a separate reviewed change.

> **Priority:** P0
> **Architecture prerequisite:** [TASK_38](TASK_38.md), especially T38.0–T38.5. T32.1 must consume the shared artifact and adapter contract, not create a SafeTensors-only universal abstraction.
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

- [x] Define the supported model-config schema and versioning behavior. (Evidence: additive `HuggingFaceMetadataVersion = 1` field policy in `huggingface_config.go` for the pinned SmolLM2 fields — `attention_bias`/`mlp_bias`/`attention_dropout`/`rope_interleaved` validated and stored, non-null `rope_scaling` and interleaved RoPE rejected, non-graph metadata accepted explicitly, unknown fields still rejected; plan/builder reject true bias variants. Tests: `TestHuggingFaceConfigPinnedSmolLM2Schema`, `TestHuggingFaceConfigSchemaPolicyRejections`.)
- [x] Define checkpoint manifest/index semantics, shard resolution, duplicate names, and deterministic parameter ordering. (Evidence: `ResolveCheckpointIndex` in `hf_checkpoint.go` — index-authoritative sharded layout with exact per-shard header/index name-set equality, header-built single-file layout, both-layouts ambiguity, neither-layout missing-weights, sorted shards/names; `CanonicalTensorManifest` conversion onto the TASK_38 contract. Tests: `TestResolveCheckpointIndexSingleFile`, `TestResolveCheckpointIndexShardedAndAmbiguousLayouts`, `TestResolveCheckpointIndexMissingAndDuplicates`.)
- [x] Define the mapping from checkpoint names to model parameters, including documented aliases and tied weights. (Evidence: existing `MapDecoderOnlyKey`/`HFKeyForLogical` alias rules plus extracted `ResolveCheckpointTiedWeights` precedence and `ExpectedCheckpointKeys` in `hf_checkpoint_contract.go`, now used by the builder. Tests: `TestCheckpointTieExpectedKeysAndDTypePolicy`.)
- [x] Define dtype conversion policy, shape validation, unsupported tensor handling, and strict-versus-explicitly-permissive modes. (Evidence: closed `CheckpointDTypeConversionAllowed` table wired into `convertWeightTensor`; exact shape/dtype validation before mutation by `nn.LoadStateDict`; `CheckpointLoadMode` strict (zero value) vs permissive-ignores-extras-only in `ModelBuildOptions`/`ModelLoadReport`. Tests: `TestCheckpointTieExpectedKeysAndDTypePolicy`, `TestBuildAndLoadDecoderOnlyPermissiveMode`.)
- [x] Ensure missing, unexpected, duplicated, or incompatible tensors produce actionable errors; never silently initialize a missing pretrained parameter. (Evidence: strict `WeightKeyError` diagnostics unchanged; permissive mode still fails missing (naming the missing checkpoint keys), duplicates, and incompatible tensors, and the builder publishes no model on failure — the partially built model is closed. Tests: `TestBuildAndLoadDecoderOnlyPermissiveMode`, existing `TestBuildAndLoadDecoderOnlyErrors`.)

### T32.2 — Tensor-file and shard loading

- [x] Add a bounded single-file SafeTensors entry path for standard Hugging Face model.safetensors checkpoints that currently have no shard index; reuse the existing reader and strict key validation rather than inventing a second parser. (Evidence: `BuildAndLoadDecoderOnlyModelFromDirectory` in `hf_checkpoint.go` resolves via `ResolveCheckpointIndex` (shared header reader) and delegates to the existing builder/loader; tests `TestBuildAndLoadFromDirectorySingleFileForwardParity`, `TestBuildAndLoadFromDirectoryShardedAndF16`.)
- [x] Audit the current SafeTensors implementation before extending it; support only the format revision and dtype set covered by tests. (Evidence: T32.0 audit §2/§4.5 and TASK_38 audit §2.2 re-verified against HEAD — header-JSON-plus-offsets file subset with no version field, index subset `SafetensorsIndexVersion = 1`, dtype tokens `BOOL`/integers/`F16`/`BF16`/`F32`/`F64` from `dtype_matrix.go`; float8 stays unsupported.)
- [x] Load single-file and indexed multi-shard checkpoints for the selected architecture. (Evidence: same entry point loads both layouts for the llama decoder layout with forward parity on synthetic fixtures; real-checkpoint qualification remains T32.5.)
- [x] Validate header sizes, offsets, tensor byte ranges, overlap, dimensions, dtype, and integer overflow before allocation or slicing. (Evidence: shared `readSafetensorsHeaderFile` bounds header/file and requires exact offset coverage during resolution; full parser revalidates during load; canonical tensor conversion checked-adds ranges. Tests: truncated payload and duplicate/missing shard cases in `hf_checkpoint_load_test.go`/`hf_checkpoint_resolve_test.go`.)
- [x] Bound file size, tensor count, metadata size, shard count, and total materialized bytes. (Evidence: configurable `IndexLimits`/`FileLimits`/`LoadLimits` on `ModelBuildOptions` with zero-means-default normalization, file-vs-load consistency validation, loader cumulative bounds, and the `MaxMaterializedBytes` source+converted preflight. Tests: `TestBuildAndLoadFromDirectoryBounds`.)
- [x] Ensure file-backed or mapped storage lifetimes remain valid for the lifetime of tensors that depend on them. (Evidence: parser copies payload, `StateDict` put/get and `LoadStateDict` copy into owning parameters, and the builder now always closes its converted snapshot state after the copy; test deletes the source file after build and forward output is unchanged.)
- [x] Reject unsupported formats explicitly; do not add `.pt`, `.pth`, `.ckpt`, pickle, or arbitrary Python deserialization to the Go core. (Evidence: resolver layouts recognize only SafeTensors files, index shard names must end in `.safetensors`, and directories with only PyTorch binaries fail as missing weights. Tests: `TestBuildAndLoadFromDirectoryLayoutAndFormatRejections`.)

### T32.3 — Parameter binding and model construction

- [x] Implement or complete the selected architecture's parameter-name mapping. (Evidence: existing shared llama/mistral/qwen2 weight-only mapping retained; bias variants remain rejected at plan/builder per T32.1 because the selected SmolLM2 config declares them false.)
- [x] Verify every required model parameter is bound exactly once, except explicitly documented tied/shared parameters. (Evidence: builder now verifies the converted actual-parameter set exactly equals the deduplicated expected set (tied alias counted once) before `LoadStateDict`, on top of strict/permissive loader diagnostics; tied summary counts the shared parameter once in tests.)
- [x] Verify tensor shape and dtype against the model configuration before publishing the model instance. (Evidence: per-tensor converted shape/dtype checked against the target parameter with the checkpoint key named in the error, then `nn.LoadStateDict` revalidates exact shape/dtype before any mutation; no model is returned on failure.)
- [x] Integrate tokenizer vocabulary size, special-token IDs, embedding dimensions, and output-head dimensions. Require exact token-ID parity against the pinned Hugging Face tokenizer before declaring the model executable. (Evidence: `data.LoadHuggingFaceByteLevelTokenizerFile/JSON` implements the pinned ByteLevel+Digits pipeline subset with strict rejections outside it; `LoadExecutableHuggingFaceCheckpoint` requires that tokenizer type and validates vocab size, plan BOS/EOS/PAD special ids, and embedding/head dimensions before/after assembly. Parity: always-run synthetic fixtures plus env-gated `TestHuggingFaceByteLevelTokenizerPinnedParity` comparing ID/decode output against reference-library golden vectors from the pinned tokenizer.json, run locally with the pinned file present. Tests: `TestLoadExecutableHuggingFaceCheckpoint`, `TestLoadExecutableHuggingFaceCheckpointRejections`.)
- [x] Ensure a failed load leaves no partially published model and releases all temporary handles. (Evidence: builder closes the partially built model and its converted snapshot state on every failure path; the executable wrapper closes the assembled model on post-assembly validation/summary failure and publishes nothing. Tests: permissive-missing and rejection cases assert nil model.)
- [x] Provide a deterministic model summary listing architecture, parameter count, tensor count, dtype, storage mode, and source revision. (Evidence: `CheckpointModelSummary` + deterministic `String()` via `LoadExecutableHuggingFaceCheckpoint`; tied parameter counted once. Tests: exact summary string and tied count assertions in `TestLoadExecutableHuggingFaceCheckpoint`.)

### T32.4 — Memory, lifecycle, and security

- [x] Integrate loading with the existing allocator, mapped-storage lifecycle, residency policy, and memory budgets. (Evidence: `ModelBuildOptions.MemoryBudget` (`memory.Budget`, category heap) — builder reserves the skeleton estimate before allocating the model and the directory entry additionally reserves the T32.2 materialized estimate, full-or-fail with release on every exit; SafeTensors remains eager-copy (no borrowed mmap claim) with owning-copy lifetimes. Tests: `TestCheckpointMemoryBudgetAdmission`.)
- [x] Measure peak resident memory during index parsing, shard reads, tensor mapping, conversion, and final binding. (Evidence: opt-in `CollectLoadMetrics` records `index_parse`/`tensor_mapping`/`shard_reads`/`conversion`/`binding` phase metrics (duration, heap-after, resident-after via `storage.ResidentBytes`, alloc delta) on `ModelLoadReport.Metrics`, fed by the loader `OnPhaseStart` hook; samples are at phase boundaries. Tests: `TestCheckpointLoadMetricsFromDirectory`, `TestLoadSafetensorsWeightsPhaseHook`.)
- [x] Support context cancellation at safe boundaries and guarantee rollback/cleanup on cancellation. (Evidence: cancellation checked before/after resolution, per shard/tensor in the loader, per tensor in the builder conversion loop, and before binding; failed/cancelled builds publish no model and close loader state, converted snapshot, and partial model. Tests: `TestCheckpointCancellationDuringConversion` plus pre-cancelled context cases.)
- [x] Treat model files and manifests as untrusted input; enforce bounds before allocation and reject path traversal in shard references. (Evidence: existing bounded header/index/loader validation plus plain-basename shard rules; textual traversal and absolute shard references are rejected by the index parser. Tests: `TestCheckpointResolutionErrorSanitizationAndTraversal`, existing index/loader suites.)
- [x] Keep secrets, local paths, and sensitive environment data out of logs and returned errors. (Evidence: resolver and shared header-reader errors are sanitized to generic sentinel messages without local paths; the pre-existing shard loader retains its tested `os` error wrapping for missing-shard compatibility, documented in MODEL_INTEROP. Tests: path-absence assertions in `TestCheckpointResolutionErrorSanitizationAndTraversal`.)
- [x] Verify repeated load/close cycles and concurrent loads do not leak handles or corrupt shared state. (Evidence: sequential cycles and four concurrent loads of one directory produce identical embedding values with no shared per-load state. Tests: `TestCheckpointRepeatedAndConcurrentLoads`, race-verified with `CC=gcc`.)

### T32.5 — Real-checkpoint qualification and documentation

- [x] Pin the selected model repository revision, exact file names, license, and SHA-256 digests. (Evidence: env-gated qualification test pins revision `83212e1e2b3cfd6958f3707877bb878945dea8ee` and SHA-256 digests for all eight snapshot files, verified locally against the downloaded snapshot in the T32.5 session — `model.safetensors` is `5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c`. License Apache-2.0 per the T32.0 audit's upstream model-card check.)
- [x] Verify tensor counts, selected parameter values, tokenizer IDs, model dimensions, and deterministic forward outputs. (Evidence: `TestSmolLM2PinnedCheckpointQualification` against the pinned snapshot — 272 tensors, tied embeddings, 134,515,008 unique parameters, sampled parameter values matching an independent safetensors parse, prompt token IDs, bit-identical repeated forward, next-token argmax and top logit matching an independent PyTorch/transformers Float32 run (15.965481 Go vs 15.965490 reference), and identical 4-token greedy continuation.)
- [x] Run malformed/truncated/oversized/duplicate-shard fixtures and memory-budget exhaustion tests. (Evidence: existing T32.2/T32.4 synthetic suites cover truncated payload, duplicate/missing shard tensors, ambiguous layouts, unsupported `.pt` references, materialized-budget and loader-total exhaustion; the real-checkpoint test additionally runs at the exact estimated heap budget.)
- [x] Run package tests, race tests where applicable, vet, and the supported native CI matrix. (Local equivalents run in the T32.5 session: full `go test ./...`, race subsets with `CC=gcc`, `go vet ./...`, cross-builds, docs validation, plus the env-gated real qualification locally. Native CI then ran green on commit `066ef30`: [Go CI run 48575007263](https://github.com/adhitiad/gotorch/actions/runs/48575007263) — test jobs on Windows AMD64, Linux AMD64, and Linux ARM64, SIMD experiment on all three, accelerator contracts, Rust worker, OpenBLAS benchmark, and version consistency all succeeded (API-compatibility gate skipped by design on push events); [Documentation validation run 48575007231](https://github.com/adhitiad/gotorch/actions/runs/48575007231) also succeeded. The env-gated real-checkpoint qualification skips in CI without the fixture while synthetic suites execute on every platform.)
- [x] Update MODEL_INTEROP, KNOWN_LIMITATIONS, model-loading API docs, and the canonical support matrix. (Evidence: MODEL_INTEROP model support matrix row, decoder-build limits paragraph, T32.5 qualification paragraph, and checkpoint assembly/tokenizer/budget sections updated; KNOWN_LIMITATIONS HF/Safetensors bullets rewritten; ARCHITECTURE and CORE_CONTRACTS HF statements aligned.)
- [x] State exactly which architecture, tokenizer, checkpoint format, tensor types, and platforms are verified. (Evidence: MODEL_INTEROP T32.5 paragraph and KNOWN_LIMITATIONS state the exact subset — llama/LlamaForCausalLM, pinned SmolLM2-135M-Instruct single-file BF16→Float32, pinned ByteLevel+Digits tokenizer, local Windows AMD64 qualification — and explicitly list what is not qualified.)

## 4. Non-goals

- Supporting every Hugging Face architecture or every SafeTensors dtype.
- Implementing Python pickle or direct `torch.load` compatibility.
- Treating config parsing, tokenizer parsing, or successful tensor-file parsing as proof of executable model loading.
- Claiming complete GPTQ/AWQ/EXL2 checkpoint assembly or QLoRA support through isolated dequantization primitives.
- Replacing the existing bounded GGUF path without a migration and parity plan.

## 5. Dependencies

- TASK_38 T38.0–T38.5: canonical artifact identity/detection, adapter lifecycle/capability, model/tensor manifest contracts, security/resource budgets, reusable conformance and thin built-in adapters for all four existing parsers. Complete this contract before implementing T32.1.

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