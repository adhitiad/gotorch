# TASK 43 — Universal Interoperability Conformance & Competitive Validation

> **Status:** In progress — T43.0 matrix schema and evidence model complete (`src/interop/compatibility_matrix.go`, TASK_41 records in `compatibility_matrix_t41.go`); T43.1–T43.4 remain planned. No universal compatibility or superiority claim is made.
> **Target branch:** main
> **Proposed release checkpoint:** v1.2.0 (provisional).
> **Priority:** P0 — final interoperability release gate.
> **Dependencies:** TASK_12; TASK_13; TASK_25; TASK_37–TASK_42; TASK_19; TASK_24.

## 1. Objective

Prove which combinations of artifact format, architecture, tokenizer, dtype, quantization, backend and platform actually work. TASK_43 is an evidence/conformance layer, not another parser or benchmark implementation.

The comparison targets are PyTorch, TensorFlow, Candle and Burn. Competitive claims must use equivalent supported workloads and reproducible evidence, not the number of adapter names or file suffixes recognized.

## 2. Compatibility dimensions

Every matrix entry records:

- Artifact/container/checkpoint/graph format and producer/version.
- Model architecture/configuration and immutable model revision.
- Tokenizer implementation/version and exact token-ID parity.
- Tensor dtype, layout, tied-weight/alias semantics and conversion behavior.
- Quantization encoding, bit width, group/block size and producer variant.
- Runtime/backend, kernel path, fallback behavior and memory mode.
- OS, CPU architecture, Go toolchain, optional native library and device/driver.
- Support level, known limitation, evidence links and last verified source revision.

## 3. Support levels

| Level | Meaning             | Minimum evidence                                                                     |
| ----- | ------------------- | ------------------------------------------------------------------------------------ |
| L0    | Detected            | Content-first format detection and stable diagnostics                                |
| L1    | Metadata validated  | Schema/version, bounds and manifest tests                                            |
| L2    | Tensor data loaded  | Tensor keys, values, shapes, dtypes and integrity parity                             |
| L3    | Model assembled     | Architecture/config/tokenizer mapping and complete parameter coverage                |
| L4    | Inference executed  | Pinned end-to-end forward/generation fixture                                         |
| L5    | Reference parity    | Logits/task outputs within declared tolerances; required tokenizer IDs match exactly |
| L6    | Optimized execution | Measured backend/kernel path, performance and memory evidence                        |
| L7    | Training compatible | Forward/backward/optimizer/checkpoint/resume parity for declared recipe              |

No format receives one blanket support level if only certain architectures, producers, dtypes or backends pass. Record support per matrix combination. L1 parseability is not L4 model execution.

## 4. Work breakdown

### T43.0 — Matrix schema and evidence model

- [x] Define a machine-readable compatibility record with stable schema version. (Evidence: `CompatibilityMatrix`/`CompatibilityRecord` schema v1 in `src/interop/compatibility_matrix.go` with sorted-key deterministic JSON round-trip, clone, and validation; tests `TestTask41CompatibilityMatrixValidates`, `TestCompatibilityMatrixRejections`.)
- [x] Link entries to TASK_38 adapter identity and exact source/fixture revisions. (Evidence: records carry the TASK_38 `ArtifactFormatID` (validated against the known format registry) plus producer version and immutable model/artifact revision — TASK_41 rows pin HF revisions in `compatibility_matrix_t41.go`.)
- [x] Record support level, evidence, unsupported reason, limitations and review date. (Evidence: `InteropSupportLevel` L0–L7, sorted-unique local evidence references (≤16, no URLs, same rules as TASK_38 adapter status), mandatory unsupported reason for projection/untested kinds, limitations text, `YYYY-MM-DD` review date, and verified-at source revision on every record.)
- [x] Separate measured facts, reference parity, projections and untested combinations. (Evidence: `CompatibilityEvidenceKind` (measured/reference-parity/projection/untested) — elevated levels require measured or reference-parity evidence; projection/untested records are capped at L0 with a mandatory unsupported reason, enforced by `CompatibilityRecord.Validate`.)

**Acceptance:** each entry is traceable to tests and immutable artifacts; missing evidence cannot be interpreted as support. (Evidence: elevated-level records without evidence, URL evidence, and unsorted/duplicate evidence are rejected by validation tests. Scope note: the built-in matrix currently contains the TASK_41 rows below; rows for the remaining adapters/formats are T43.1/T43.2 work and are not claimed here.)

#### Matrix rows landed with T43.0 (TASK_41 evidence link)

| Producer/version | Architecture | Quantization | Level | Kind | Evidence anchor |
|---|---|---|---|---|---|
| `gptq-int4-qwen` @ `c34a4a91…` | qwen2 | GPTQ 4-bit g128 sym, qzeros output-packed | L4 | reference-parity | `TestPinnedGPTQFixtureQualification`, `TestPinnedQuantizedAssemblyForwardParity`, T41.2 audit |
| `awq-gemm-qwen` @ `db09cd27…` | qwen2 | AWQ GEMM 4-bit g128 | L4 | reference-parity | `TestPinnedAWQFixtureQualification`, assembly parity, T41.2 audit |
| `exl2-0.2.4-cgus` @ `65876023…` | qwen2 | EXL2 variable-bit (q_groups-derived) | L4 | reference-parity | `TestPinnedEXL2FixtureQualification`, assembly parity, T41.2 audit |
| `fp8-e4m3fn-ocp` | any (tensor-level) | FP8 E4M3FN scalar scale | L2 | reference-parity | `TestDecodeFP8AgainstTorchGolden`, T41.6 audit |
| `fp8-e5m2-ocp` | any (tensor-level) | FP8 E5M2 scalar scale | L2 | reference-parity | `TestDecodeFP8AgainstTorchGolden`, T41.6 audit |
| `mxfp4-ocp` | any (tensor-level) | MXFP4 E2M1+E8M0/32 | L2 | measured | `TestDequantizeMXFP4WeightGolden`, T41.6 audit |
| `nvfp4-nvidia` | any (tensor-level) | NVFP4 E2M1+E4M3/16+global | L2 | measured | `TestDequantizeNVFP4WeightGolden`, T41.6 audit |

Machine-readable source: `Task41CompatibilityMatrix()` in `src/interop/compatibility_matrix_t41.go` (schema v1, platform `windows/amd64`, review date 2026-12-12, verified at source revision `dcb5ae1`). This also closes the last Definition-of-Done item of TASK_41 ("TASK_43 matrix links to exact evidence"). L5 is deliberately not claimed for the assembled rows: Qwen tokenizer ID parity has not been tested by the GoTorch tokenizer subset.

### T43.1 — Cross-format fixture corpus

- [ ] Build a license-reviewed, pinned fixture set for SafeTensors, GGUF, selected NPY/NPZ/raw manifests, converted PyTorch checkpoints, converted TensorFlow/JAX-Flax-Orbax/MLX checkpoints (TASK_40 T40.5 handoff below), selected ONNX graphs and selected GPTQ/AWQ/EXL2 models.
- [ ] Include malformed, adversarial, truncated, oversized, ambiguous and unsupported variants.
- [ ] Keep large-model fixtures optional/downloadable and small deterministic fixtures in regular CI.
- [ ] Record hashes, producer versions, licenses and source revisions.

**Acceptance:** fixtures are reproducible while regular CI stays bounded in storage and runtime.

### T43.2 — Adapter and model conformance

- [ ] Run TASK_38 adapter lifecycle/security conformance for every registered adapter.
- [ ] Verify tensor key/name/shape/dtype/value parity and tied-weight behavior.
- [ ] Verify tokenizer ID parity, model assembly, inference and training only at levels actually claimed.
- [ ] Run cross-format round-trip tests with explicit lossless/lossy classification and tolerances.

**Acceptance:** each support-level promotion is backed by the corresponding level's tests; failures and unsupported cases are retained.

#### TASK_40 migration handoff (added by TASK_40 T40.5)

TASK_40 delivers converted artifacts at tensor-parity evidence level, plus probe-level forward parity for exactly defined tiny computations on the fixtures (see L2 evidence column). The matrix entries below are handed to TASK_43 as L2 inputs with probe-level L4-style checks on synthetic fixtures only; no L3+ (model assembled / inference / reference parity) claim is made by TASK_40 for real models, and promotion requires this task's own equivalent-model runs (§3: one blanket level per format is forbidden, L1 parseability is not L4 execution).

| Converted artifact (fixture dir) | Producer/version pinned | L2 evidence already in repo | Still owed by TASK_43 (L3+) |
|---|---|---|---|
| `src/interop/testdata/pytorch-checkpoint/` (state dict + Lightning-shaped training checkpoint) | torch 2.12.0+cpu converter | `TestT402*`: record + source/output re-hash, keys/shapes/dtypes/payload digests, tied-weight alias group, skipped optimizer/scheduler/RNG keys. Probe-level forward parity: `TestT40ParityProbesMatchSourceFrameworkReferences/pytorch` (embed→norm→q_proj→lm_head probe vs torch float64 reference, 1e-12) | Full equivalent-model assembly from real converted checkpoints and forward/logit parity vs PyTorch reference at L3–L5 |
| `src/interop/testdata/tensorflow-checkpoint/` | tensorflow 2.22.0 converter | `TestT403*`: TF V2 bundle re-hash, suffix-strip/slash mapping, skipped object-graph + save_counter. Probe-level forward parity vs TF float64 reference, 1e-12 (`TestT40ParityProbes*`) | Equivalent Keras/tf.Module assembly on real converted checkpoints and forward parity vs TF reference at L3–L5 |
| `src/interop/testdata/jax-checkpoint/` | jax 0.12.1 / orbax 0.12.13 / flax 0.12.12 | `TestT403*`: Orbax dir re-hash (per-instance pinned source), `params/` prefix mapping, skipped step. Probe-level forward parity (Dense+LayerNorm+q probe) vs JAX float64 reference, 1e-12 (`TestT40ParityProbes*`) | Flax module assembly from real converted params and forward parity vs JAX reference at L3–L5 |
| `src/interop/testdata/mlx-checkpoint/` | mlx declared 0.32.5, data-only adapter | `TestT403*`: package re-hash, verbatim names, config-derived architecture/version. Fixture is synthetic-by-construction (MLX runtime wheel does not load on the Windows reference host — TASK_40 T40.3 audit §3). Probe-level forward parity vs NumPy float64 package reference, 1e-12 (`TestT40ParityProbes*`) | Regenerate a runtime-produced MLX package when a loadable MLX runtime exists, then equivalent-model assembly and forward parity vs MLX reference at L3–L5 |

Migration conformance tests to carry into this matrix: `TestT401*` (record contract, tamper/mismatch, unsafe-record rejection), `TestT402*` and `TestT403*` (golden payload parity), plus the per-tool Python negative suites under `tools/*-checkpoint-converter/test_convert_checkpoint.py` (dialect detection by structure, trust gates, optimizer/custom-class/object rejection, runtime/disk/log-hygiene bounds). Record these entries per §2 dimensions (producer/version, architecture/config and revision, dtype/layout/alias semantics, support level, limitations, evidence links) rather than as one blanket framework level.

### T43.3 — Competitive benchmarks and performance evidence

- [ ] Reuse TASK_12 harness, schema, environment metadata and regression policy.
- [ ] Reuse TASK_37's comparison protocol for PyTorch, TensorFlow, Candle and Burn.
- [ ] Match model, weights, precision, tokenizer, batch, sequence, hardware, OS, threads and warm-up.
- [ ] Report conversion, load, compile, prefill, decode, steady-state, memory and quality separately.
- [ ] Publish raw results and failed/unsupported comparisons.
- [ ] Avoid global ranking when only narrow workload/model coverage exists.

**Acceptance:** all public comparisons are reproducible and limited to the exact tested configurations.

### T43.4 — Security, release and documentation gate

- [ ] Verify arbitrary pickle execution has not entered GoTorch core.
- [ ] Run fuzz, resource-limit, corruption, path-traversal and lifecycle regression suites.
- [ ] Run native platform CI and optional backend tests for the exact claimed scope.
- [ ] Update MODEL_INTEROP, KNOWN_LIMITATIONS, registry compatibility metadata and release notes.
- [ ] Require owner/reviewer sign-off for every support-level promotion.

**Acceptance:** TASK_39–TASK_42 claims match the matrix and no unverified format/operator/framework/backend is labelled fully supported.

## 5. Non-goals

- Building another benchmark system or model Hub.
- Ranking GoTorch above PyTorch, TensorFlow, Candle or Burn from incomparable tests.
- Claiming compatibility because a parser opened a file.
- Making external framework runtimes mandatory GoTorch dependencies.

## 6. Definition of Done

- [ ] Versioned evidence-linked matrix covers every claimed adapter/model/backend combination.
- [ ] L0–L7 statuses are independently proven and accurately published.
- [ ] Cross-format value and model parity are tested.
- [ ] Security and resource gates pass.
- [ ] TASK_12/TASK_13/TASK_25 release gates pass for claimed support.
- [ ] Competitive reports include raw data, environment and explicit limitations.
