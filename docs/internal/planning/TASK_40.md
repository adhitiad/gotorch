# TASK 40 — PyTorch & External-Framework Checkpoint Import

> **Status:** In progress — T40.0–T40.5 complete: threat-model/producer audit ([T40.0 audit](../audit/TASK_40_AUDIT_T40.0.md)), strict Go conversion-record contract with independent verification (`src/interop/pytorch_conversion_record*.go`, `pytorch_conversion_verify.go`), pinned operator converter (`tools/pytorch-checkpoint-converter/`, lock `requirements.lock`: CPython 3.14.5, torch 2.12.0+cpu, safetensors 0.7.0) and golden fixtures (`src/interop/testdata/pytorch-checkpoint/`, verified by `TestT402*` without Python), supply-chain/operations security review with runtime/disk/log-hygiene enforcement ([T40.4 audit](../audit/TASK_40_AUDIT_T40.4.md)), TensorFlow/JAX-Flax-Orbax/MLX migration via a shared framework conversion record (`src/interop/framework_conversion_record*.go`) with three pinned converters and golden fixtures verified by `TestT403*` ([T40.3 audit](../audit/TASK_40_AUDIT_T40.3.md); MLX is a documented data-only SafeTensors-package adapter), and the public migration guide/support matrix in `docs/public/guides/MODEL_INTEROP.md` with the TASK_43 handoff (T40.5). Definition of Done is fully evidenced, including probe-level model parity (`TestT40ParityProbesMatchSourceFrameworkReferences`); full real-model architecture parity remains TASK_43 promotion work and is not claimed. Arbitrary pickle loading remains unsupported and unclaimed.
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

- [x] Inventory real checkpoint samples, serialization versions and producer metadata. (Evidence: [T40.0 audit](../audit/TASK_40_AUDIT_T40.0.md) — measured zip state dict, legacy pickle, full-module and Lightning-shaped artifacts on pinned torch 2.12.0+cpu.)
- [x] Classify binary formats as safe tensor containers, structured archives, graph packages or executable serialization. (Evidence: audit classification buckets and dialect vocabulary in `PyTorchSourceDialect`.)
- [x] Reconfirm TASK_11 no-pickle rule and TASK_24 external-tool boundary. (Evidence: audit §threat model; `PyTorchConversionPathwayDefinition` keeps `CoreParsesSource=false` for the external-converter pathway.)
- [x] Document trust levels and conversion dependency risks. (Evidence: audit trust levels `trusted_local`/`trusted_isolated` with untrusted rejected; `weights_only` measured to accept optimizer state, so it is defence in depth only, never a sandbox.)

**Acceptance:** each candidate has named producer/version, threat model and permitted import path. (Evidence: audit producer/schema inventory with per-dialect permitted paths; only the three verified PyTorch dialects are convertible.)

### T40.1 — Conversion artifact contract

- [x] Define command/API for source, explicit trust acknowledgement, converter identity/version and output destination. (Evidence: `PyTorchConversionRecord` schema v1 in `src/interop/pytorch_conversion_record*.go`; operator CLI `tools/pytorch-checkpoint-converter/convert_checkpoint.py` requires `--trust-level`, `--acknowledge-untrusted-input`, pinned converter identity and lock digest.)
- [x] Emit TASK_38 manifest with source provenance, conversion parameters, checksums, architecture, tensor list and skipped/unsupported keys. (Evidence: record embeds validated `ArtifactManifest` + `CanonicalTensorManifest` plus source provenance/digest, conversion parameters, budgets, alias groups and closed-vocabulary skipped-key reasons; strict-JSON marshal/parse with canonical ordering.)
- [x] Make output deterministic where source permits; report nondeterministic metadata separately. (Evidence: `deterministic` flag with mandatory `nondeterministic_metadata` reporting; pinned converter writes sorted SafeTensors and locked record JSON with no wall-clock values.)
- [x] Never execute converter automatically from core loader. (Evidence: no Go loader references the converter; `VerifyPyTorchConversionRecord` only hashes source bytes and parses the SafeTensors output.)

**Acceptance:** converted artifacts can be independently validated in Go without importing the source framework. (Evidence: `TestT401*` round-trip/tamper/mismatch tests and `TestT402*` golden-fixture verification in pure Go.)

### T40.2 — PyTorch checkpoint conversion

- [x] Pin supported PyTorch/exporter versions and state-dict schemas. (Evidence: `tools/pytorch-checkpoint-converter/requirements.lock` — CPython 3.14.5, torch 2.12.0+cpu, safetensors 0.7.0, numpy 2.4.6, packaging 25.0; converter refuses lock/environment drift.)
- [x] Convert trusted input to SafeTensors or GoTorch-native artifact. (Evidence: `convert_checkpoint.py` writes one bounded SafeTensors container via a `.partial` file + atomic replace, then re-reads its header for absolute offsets.)
- [x] Preserve tied weights, aliases, tensor names, dtype and architecture config. (Evidence: tied storage duplicated as payload entries with record-level alias groups; names/dtypes preserved verbatim; architecture taken only from explicit operator flags.)
- [x] Reject arbitrary Python objects, custom classes, optimizer objects and unsupported storage variants. (Evidence: `test_convert_checkpoint.py` — module objects, arbitrary objects, non-tensor leaves, optimizer state dicts, sparse storage, float8 dtype, unrecognized training-checkpoint keys and lock drift all fail without writing output.)
- [x] Emit actionable failure diagnostics and conversion report. (Evidence: converter exits 2 with a named diagnostic and writes no output on rejection; successful runs emit the strict record plus a stdout summary; Go `PyTorchConversionVerificationReport` re-verifies independently.)

**Acceptance:** pinned golden checkpoints match tensor keys, shapes, dtypes and values; model parity remains a separate TASK_43 gate. (Evidence: `src/interop/testdata/pytorch-checkpoint/` state-dict + Lightning-shaped fixtures; `TestT402GoldenPyTorchCheckpointsMatchPinnedValues` pins payload SHA-256 per tensor. No model-parity claim is made here.)

### T40.3 — TensorFlow, Flax/JAX and MLX migration

- [x] Select exact versions and schemas for each framework. (Evidence: [T40.3 audit](../audit/TASK_40_AUDIT_T40.3.md) §1 — tensorflow 2.22.0 TF V2 checkpoint bundle; jax 0.12.1 + orbax-checkpoint 0.12.13 standard checkpoint, flax 0.12.12 params pytree; mlx 0.32.5-declared SafeTensors package dialect, all pinned in per-tool `requirements.lock` files.)
- [x] Prefer non-executable exported arrays/tensors. (Evidence: TF read via data-only `tf.train.load_checkpoint`, Orbax via standard restore with pickle-based Flax serialization rejected, MLX via its SafeTensors interchange package; every dialect is verified by structure and recorded in the strict record, never by suffix.)
- [x] Define variable/parameter-name mapping and layout conversion. (Evidence: recorded `name_mappings` in `FrameworkConversionRecord` — TF suffix-strip + `/`→`.`, JAX `params/` strip + `/`→`.`, MLX verbatim; uniform `contiguous_copy_v1` layout materialization; skipped internal/optimizer keys use the closed reason vocabulary.)
- [x] Keep optional framework libraries outside core/runtime dependencies. (Evidence: three operator-invoked CLIs under `tools/*-checkpoint-converter/` with gitignored venvs; no Go code imports a TF/JAX/MLX runtime; Go only verifies records and SafeTensors.)

**Acceptance:** each framework adapter has independent fixtures, licensing review and value/shape/dtype parity. (Evidence: audit §§1–5 — licenses read from installed metadata; golden fixtures for all three frameworks verified in pure Go by `TestT403GoldenFrameworkCheckpointsMatchPinnedValues` with pinned payload digests. Documented asymmetry: the MLX adapter is data-only (`framework_runtime=false`) because the MLX Windows wheel cannot load on the reference host, and its fixture is synthetic by construction — audit §3. Model parity remains a TASK_43 gate.)

### T40.4 — Converter supply chain and operations

- [x] Pin converter source, toolchain and dependencies; record license and checksums. (Evidence: [T40.4 audit](../audit/TASK_40_AUDIT_T40.4.md) §1 — converter SHA-256 over source files and `requirements.lock` digest recorded per conversion; per-dependency versions/licenses inventoried in the tools README.)
- [x] Require explicit source trust and operator invocation; process separation alone is not a sandbox. (Evidence: CLI-only entry point requiring `--trust-level` + `--acknowledge-untrusted-input`; audit §5 residual-risk checklist; README trust boundary.)
- [x] Bound input/output size, runtime, disk usage and file count. (Evidence: audit §2 enforcement matrix — converter enforces runtime at safe boundaries (monotonic clock) and pre-checks output-directory free space before writing; Go re-enforces size/count budgets on the record.)
- [x] Validate output with GoTorch readers, manifest verifier and resource limits. (Evidence: `VerifyPyTorchConversionRecord` re-hashes output/source, parses SafeTensors under `DefaultSafetensorsLimits`, and cross-checks both TASK_38 manifests; `TestT401*`/`TestT402*`.)
- [x] Keep credentials and model payloads out of logs. (Evidence: audit §3 log-site audit — diagnostics carry names/dtypes/counts/digests only, load failures report exception type only; sentinel tests `test_diagnostics_never_print_leaf_values` and `test_success_report_never_prints_tensor_payload`.)

**Acceptance:** reproducible conversion evidence and security review exist for every published workflow. (Evidence: [T40.4 audit](../audit/TASK_40_AUDIT_T40.4.md) §§4–6 — byte-identical regeneration of all six golden files, unchanged source/output digests across the T40.4 change, 24-test Python suite + Go suites green; the audited converter is the only published workflow.)

### T40.5 — Migration guide and support matrix

- [x] Document direct-load, conversion-required and unsupported states per producer/version. (Evidence: `docs/public/guides/MODEL_INTEROP.md` migration section support matrix — pinned producer versions, verified dialects, and per-dialect state for PyTorch, TensorFlow, JAX/Flax/Orbax and MLX, including the unsupported rows.)
- [x] Publish exact commands, trust warnings, output formats and parity limitations. (Evidence: guide contains copy-paste converter commands per framework, explicit trust warnings (no sandbox equivalence), output/record formats with independent Go verification APIs, and a parity-limitations subsection covering mapping, layout, tied weights, dropped state and the TASK_43 model-parity gate.)
- [x] Add migration tests to TASK_43 matrix. (Evidence: `TASK_43.md` T43.1 corpus bullet extended and a TASK_40 handoff table added under T43.2 mapping each converted fixture to its existing L2 test evidence and the L3+ parity still owed; no TASK_43 item was ticked by TASK_40.)

**Acceptance:** no blanket .pt/.pth/.bin/.ckpt support claim. (Evidence: guide states suffixes never identify a format and core loaders reject those sources; self-audit grep of the guide finds no suffix-support claim — every row names a verified dialect and pinned producer version.)

## 5. Non-goals

- Arbitrary pickle execution/deserialization in GoTorch core.
- Requiring Python for inference/training after conversion.
- Every historical framework checkpoint dialect.
- Treating weight conversion as architecture or forward compatibility.

## 6. Definition of Done

- [x] Every supported source has a pinned schema and safe import procedure. (Evidence: T40.2/T40.3 pinned dialects, locks and converters; guide support matrix.)
- [x] Core rejects arbitrary pickle-backed and unknown checkpoint dialects. (Evidence: core loaders reject `.pt/.pth/.bin/.ckpt` sources; strict record/adapter validation rejects unknown dialects, module objects and unrecognized training keys.)
- [x] Converted outputs pass TASK_38/TASK_39 validation. (Evidence: records embed validated TASK_38 manifests and single-file SafeTensors verified through TASK_39-era readers; `VerifyPyTorchConversionRecord` / `VerifyFrameworkConversionRecord`.)
- [x] Tensor, architecture and model parity have independent evidence. (Evidence: tensor payload parity pinned by `TestT402*`/`TestT403*`; architecture references recorded and verified as record metadata; probe-level model forward parity — `TestT40ParityProbesMatchSourceFrameworkReferences` recomputes exactly defined fixture probes in Go from converted artifacts and matches source-framework float64 references within 1e-12, with scripts in each `tools/*-checkpoint-converter/parity_probe.py`. Scope: defined fixture computations only — full architecture realization and parity on real checkpoints remain TASK_43 promotion work, not claimed here.)
- [x] Converter supply chain and trust boundaries are documented. (Evidence: [T40.4 audit](../audit/TASK_40_AUDIT_T40.4.md), [T40.3 audit](../audit/TASK_40_AUDIT_T40.3.md), per-tool READMEs and the guide's trust-warnings section.)
