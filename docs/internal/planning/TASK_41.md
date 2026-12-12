# TASK 41 — GPTQ, AWQ & EXL2 Quantized Artifact Interoperability

> **Status:** Complete — T41.0–T41.6 implemented and verified (see [T41.2–T41.4 audit](../audit/TASK_41_AUDIT_T41.2.md), [T41.5 audit](../audit/TASK_41_AUDIT_T41.5.md), and [T41.6 audit](../audit/TASK_41_AUDIT_T41.6.md)); the TASK_43 matrix now links these rows to exact evidence (`Task41CompatibilityMatrix`, T43.0). Executable claims remain limited to the pinned single-file qwen2 GPTQ/AWQ/EXL2 checkpoints via the dequantized-fallback entry; FP8/MXFP4/NVFP4 are reference-decode only with no generic FP8 dtype and no execution claim.
> **Target branch:** main
> **Proposed release checkpoint:** v1.2.0 (provisional).
> **Priority:** P1.
> **Dependencies:** TASK_4; TASK_14/T14.8; TASK_28; TASK_30; TASK_32; TASK_36; TASK_38; TASK_39.

## 1. Objective

Extend GoTorch from existing GGUF/GGML and native quantization subsets to additional quantized artifacts, starting with GPTQ, AWQ and EXL2. These require independent metadata, packing, tensor mapping, scale/zero-point semantics and execution compatibility.

GPTQ/AWQ tensors may be stored inside SafeTensors. Storage container and quantization encoding are separate adapter layers. Readable packed tensors do not prove model assembly or execution.

## 2. Ownership and non-duplication

- Reuse src/quantization, src/interop, src/inference and TASK_14 T14.8 components.
- TASK_36 owns GGUF K-quant expansion and direct CPU qualification. Do not recreate Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q8_1 or move GGUF K-quant work into this task.
- Separate format parsing, packed-weight storage, reference dequantization, model assembly, optimized kernels and model-quality qualification.
- Pure Go CPU is the mandatory correctness reference. Physical GPU support is not implied.

## 3. Format-specific requirements

| Format          | Metadata and semantics to validate                                                                                                                                                                                                                    |
| --------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GPTQ            | Bit width, group size, qweight packing/layout, scales, zero points, g_idx/act-order, symmetry and producer variants                                                                                                                                   |
| AWQ             | Bit width, group size, packed weights, scales, zero-point convention, tensor permutation/layout and producer variants                                                                                                                                 |
| EXL2            | Variable-bit allocation, group/block layout, packed data, scales, quantization metadata and producer variants                                                                                                                                         |
| FP8 (E4M3/E5M2) | Distinct formats only (no generic FP8 promise, per TASK_4 policy): variant, per-tensor/block scaling metadata where the producer requires it, saturation and NaN/Inf rules, and storage token (`F8_E4M3`/`F8_E5M2` in SafeTensors, `FLOAT8*` in ONNX) |
| MXFP4           | OCP microscaling format: E2M1 elements, 32-element groups, shared power-of-two scale per group, exact packed layout and producer variant (e.g. gpt-oss class checkpoints)                                                                             |
| NVFP4           | Two-level scaling (16-element groups with FP8 E4M3 micro-scales): specification and reference dequantization only until the optional hardware track provides real execution evidence                                                                  |
| Other methods   | Add only with exact specification, reference implementation, fixtures and separate subtask                                                                                                                                                            |

## 4. Work breakdown

### T41.0 — Existing quantization and checkpoint audit

- [x] Audit TASK_14 T14.8, TASK_36, packed-weight paths and src/quantization. (Evidence: [T41.0 audit](../audit/TASK_41_AUDIT_T41.0.md) §2 — existing Pure Go GPTQ/AWQ-GEMM/EXL2 decoder subsets and per-Linear interop bindings inventoried file:line; no production caller, no TASK_38 registry integration, strict HF loader still rejects quantized keys.)
- [x] Select pinned GPTQ, AWQ and EXL2 fixture revisions with license/provenance. (Evidence: audit §3 — Qwen2.5-0.5B-Instruct-GPTQ-Int4 @ `c34a4a91…`, Qwen2.5-0.5B-Instruct-AWQ @ `db09cd27…`, cgus/Qwen2.5-0.5B-Instruct-exl2 @ `65876023…`, all Apache-2.0 with LFS SHA-256 pins from the HF tree API at the pinned revisions; weight bytes not yet downloaded — census + SHA verification are the T41.2/T41.3 entry gate in audit §6.)
- [x] Record architectures, dtypes, group sizes, bit widths and producer conventions in scope. (Evidence: audit §4 — qwen2 base dimensions, per-format bits/group sizes/dtypes/producer variants from the pinned `config.json` files, explicit out-of-scope variants, and the qwen2 assembly risk carried from TASK_32.)
- [x] Separate shared primitives from format-specific decoding. (Evidence: audit §5 — shared scale reading, overflow-checked counts, prefix lookup, and rejection contracts versus format-specific packing axes, zero-point conventions, permutations, and metadata sources.)

**Acceptance:** plan does not duplicate existing decoders or claim every producer variant. (Evidence: audit §§2, 5, 6 — decoders are reused as-is; GO is conditional per format on a downloaded-byte census and independent differential references, with NO-GO triggers recorded in audit §6.)

### T41.1 — Quantized metadata and packed tensor contract

- [x] Define schema-versioned quantization metadata independent of storage container. (Evidence: `QuantizedLinearMetadataVersion = 1` with `GPTQLinearMetadata`/`AWQLinearMetadata`/`EXL2LinearMetadata` in `src/interop/quantized_metadata.go`, layered above the TASK_38 `ArtifactQuantization` summary via `ArtifactQuantization()` bridges — no second manifest schema; Hugging Face `quantization_config` extraction in `quantized_metadata_hf.go`.)
- [x] Validate bit width, group/block dimensions, scales, zero points, permutation/index tensors, padding and packed byte lengths. (Evidence: metadata `Validate()` per format plus tensor-set validation in `quantized_metadata_tensors.go` — shape/dtype checks for qweight/qzeros/scales/g_idx (GPTQ), qweight/qzeros/scales (AWQ), and q_weight/q_scale/q_scale_max/q_groups/q_invperm with padded-output, per-group bits/start-row, and total packed-row checks (EXL2) — all before any dequantized allocation; the only tensor values read are EXL2 `q_groups`.)
- [x] Define axis, group mapping, symmetric/asymmetric behavior and rounding. (Evidence: typed `QuantizedPackedAxis` (input/output/column-bitstream), `QuantizedZeroPointConvention` (stored-plus-one/stored-as-is/symmetric-midpoint), and `QuantizedRounding` (exact/half-steps) constants are required fields validated against each format's semantics in `quantized_metadata.go`; group mapping is `group = row/groupSize` (or `g_idx` under desc_act) for GPTQ/AWQ and per-group `GroupSizes` for EXL2.)
- [x] Preserve packed weights and explicit ownership/memory semantics. (Evidence: validation never dequantizes and never closes inputs; decoder doc comments in `src/quantization/{gptq,awq,exl2}.go` now declare owned-result/borrowed-input ownership and no-partial-commit on error; `Decode*WithMetadata` entry points document the same classes; tests pin that inputs remain open/readable after successful decode, after result close, and after rejected validation.)

**Acceptance:** golden metadata/packing fixtures reject incompatible or malformed variants before allocation. (Evidence: pinned T41.0 config goldens parse to the exact metadata/decoder configs (`TestQuantizedMetadataPinnedConfigGolden`); rejection tables cover unsupported bits/packing/methods, fractional EXL2 bits, foreign fields, wrong shapes/dtypes, symmetric/asymmetric tensor mismatches, and malformed EXL2 group metadata in `quantized_metadata_test.go`/`quantized_metadata_tensors_test.go`; full `src/interop` and `src/quantization` suites, vet, race subset, and CGO-disabled cross-builds pass.)

### T41.2 — GPTQ and AWQ reference decoding

- [x] Implement bounded Pure Go unpack/dequantization for selected GPTQ/AWQ variants. (Evidence: [T41.2–T41.4 audit](../audit/TASK_41_AUDIT_T41.2.md) §2–§3 — GPTQ decoder extended with the explicit `QzerosPackedAlongOutput` producer variant found by pinned census; AWQ GEMM subset unchanged.)
- [x] Differential-test against pinned independent references. (Evidence: audit §§2–3 — all 168 GPTQ linears dequantize with corr 0.985–0.991 vs the pinned BF16 base; AWQ folded channel-scale parity corr 0.968/0.995 with the norm-ratio semantics proven from checkpoint data, env-gated `TestPinnedGPTQFixtureQualification`/`TestPinnedAWQFixtureQualification`.)
- [x] Cover edge groups, partial blocks, non-contiguous layouts, zero scales, invalid indices and overflow. (Evidence: non-contiguous transposed-view GPTQ decode, AWQ zero scales, GPTQ disjoint gidx/symmetric-constant rejections, metadata overflow rejections, and pre-existing golden/rejection suites in `quantized_metadata*_test.go` and `src/quantization`.)
- [x] Integrate selected variants with canonical adapter registry. (Evidence: SafeTensors adapter attaches sibling-config quantization metadata to canonical tensors at Inspect/Open (`artifact_safetensors_quantization.go`, test `TestSafetensorsAdapterAttachesQuantizationFromSiblingConfig`); adapter capabilities honestly remain artifact/tensor-readable only.)

**Acceptance:** packed-byte fixtures and declared numerical tolerances pass; optimized kernel support is not inferred. (Evidence: audit §8 — SHA-256-verified pinned fixtures decode fully; no optimized kernel is claimed or inferred.)

### T41.3 — EXL2 reference decoding

- [x] Implement selected EXL2 variable-bit/group metadata and packed decoding. (Evidence: audit §4 — `DeriveEXL2LinearMetadata` derives per-group row counts exactly from checkpoint `q_groups` pairs; decoder unchanged.)
- [x] Prove layout/scale/index semantics against pinned reference. (Evidence: audit §4 — all 169 linears decode; parity vs pinned BF16 base corr 0.995–0.999, relL2 0.03–0.10 on samples including `lm_head`.)
- [x] Reject unsupported EXL2 variants explicitly. (Evidence: sparse/bits outside {2,3,4,5,6,8}, non-divisible derivation, start-row and packed-row mismatches rejected in decoder, metadata validation, and derivation — existing plus new tests.)
- [x] Test partial blocks, corruption, memory limits and cancellation. (Evidence: partial final group golden at decoder level (20 rows @5bit), packed-row corruption rejections, metadata overflow rejections; cancellation is enforced per-Linear in the T41.4 assembly entry (decoders are synchronous per-tensor CPU work with no context parameter).)

**Acceptance:** declared EXL2 subset loads/dequantizes with parity; unsupported variants are enumerated. (Evidence: audit §4/§7 — enumerated unsupported set includes sparse, bits 7, non-exact derivations, and sharded assembly.)

### T41.4 — Model assembly and execution

- [x] Bind selected GPTQ/AWQ/EXL2 tensors to explicitly supported model architectures. (Evidence: `BuildAndLoadQuantizedDecoderOnlyModel` in `hf_checkpoint_quantized.go` binds all three pinned qwen2 checkpoints through the shared dense binding gate; supporting qwen2 bias wiring landed in mapping, HF config fields, plan, and builder — audit §6.)
- [x] Separate artifact-readable, packed-weight-loaded, model-assembled and forward-executable statuses. (Evidence: audit §5 — registry adapter reports readable only; packed-loaded proven by full-decode env tests; assembled/executable proven by assembly env test; trainable remains unclaimed.)
- [x] Implement only CPU kernels justified by target workload; retain Pure Go correctness reference. (Evidence: no new kernels were justified or added; execution uses the existing Pure Go dequantizers and dense F32 model path — audit §7.)
- [x] Keep dequantized fallback explicit and report memory/performance trade-offs. (Evidence: assembly entry doc comment states the explicit dequantization fallback, single-file limitation, incremental materialized-bytes budget, and ownership; peak-memory shape (multiple F32 copies during load) and measured env-test durations recorded in audit §§6–8, full benchmarking remains T41.5.)

**Acceptance:** at least one pinned model per claimed format passes end-to-end load and forward parity before being labelled executable. (Evidence: audit §6/§8 — all three pinned formats assemble (LoadedKeys=290) and match the pinned BF16 base argmax with last-position logit correlation 0.971–0.976 in `TestPinnedQuantizedAssemblyForwardParity`.)

### T41.5 — Performance, security and compatibility

- [x] Add bounded fuzz/regression suites for metadata, packing and checkpoint loading. (Evidence: [T41.5 audit](../audit/TASK_41_AUDIT_T41.5.md) §1 — four bounded fuzz targets (decoder packing, config parsing/raw extraction, metadata JSON validation, tensor-set validation) clean on recorded durations plus always-on layout/security rejection regressions for the assembly entry and JSON depth limits.)
- [x] Benchmark load/decode/matmul via TASK_12; record memory, allocations and model quality. (Evidence: audit §2 — decode benchmarks 320–550 MB/s output F32 with `B/op`, allocs, and peak-heap sampling recorded with full method/caveats; load, validation, parse, and decode+Linear-forward benchmarks for the interop path; model quality summarized in audit §3 from T41.2–T41.4 measurements.)
- [x] Compare pinned reference runtimes using equivalent weights/precision/workloads. (Evidence: audit §4 — numerical comparison against the pinned BF16 reference weights and assembled base model is the recorded evidence; wall-clock comparison against external inference runtimes was not performed because none (transformers/auto_gptq/awq/ExLlama) exists in the qualification environment, and no such timing claim is made anywhere.)
- [x] Publish format × architecture × dtype × backend matrix. (Evidence: audit §5 — matrix published in MODEL_INTEROP "Quantized checkpoint interoperability (TASK_41)" with exactly the three verified pinned combinations and enumerated unsupported scope.)

**Acceptance:** no blanket GPTQ/AWQ/EXL2 claim; only verified combinations are published. (Evidence: matrix rows are the three pinned single-file qwen2 combinations only; all other variants/architectures/backends are listed as rejected or unsupported.)

### T41.6 — FP8 and MXFP4 quantized variants (reference decoding; no execution claimed)

- [x] Pin the exact specifications and fixtures before coding: OCP FP8 (E4M3/E5M2) semantics with scaling/saturation rules, and the OCP microscaling (MX) specification for MXFP4 group layout and shared-scale encoding, each with license/provenance and at least one pinned redistributable checkpoint or fixture per variant. (Evidence: [T41.6 audit](../audit/TASK_41_AUDIT_T41.6.md) §1 — OCP MX v1.0 specification PDF pinned by URL + SHA-256 (downloaded 2026-12-12), Microsoft OCP reference parameters, transformers gpt-oss MXFP4 layout; per-variant fixtures are specification-derived golden bytes (FP8 tables generated from PyTorch float8 conversion).)
- [x] Implement bounded Pure Go reference dequantization for the selected FP8 variants and for MXFP4 as distinct formats (no generic FP8 dtype, no reinterpretation of MXFP4 as the existing blocked FP4 quantization from TASK_4, whose per-block scales are not microscaling exponents). (Evidence: `src/quantization/fp8.go` (`FP8E4M3FN`/`FP8E5M2` distinct formats, scalar scale contract), `mxfp4.go` (OCP E2M1 LUT deliberately separate from TASK_4 `FP4E2M1Values`, E8M0 shared scales, forbidden-0xFF rejection, partial-group support via explicit `InFeatures`), `nvfp4.go` (reference only).)
- [x] Differential-test decoding against independent references, covering saturation, NaN/Inf encodings, subnormals, scale edge cases, partial groups and malformed metadata; storage-token admission (SafeTensors `F8_*`, ONNX `FLOAT8*`) lands only together with this decoding evidence and the TASK_39 storage layer. (Evidence: audit §3 — all-256-value FP8 differential vs PyTorch float8 (bit-exact, NaN by class), MXFP4/NVFP4 spec golden fixtures incl. partial groups and malformed metadata, decoder fuzz 20s/1.7M execs clean; SafeTensors `F8_*` and ONNX elem_type 17/19 admitted as uint8 storage in `dtype_matrix.go`/`onnx_types.go` with storage-admission tests, variant distinction remaining at the format-declaring caller.)
- [x] Treat NVFP4 as specification/reference-dequantization work only; any execution claim waits for the optional hardware track with real device evidence. (Evidence: `DequantizeNVFP4Weight` reference decoder only in `nvfp4.go` with doc comment stating no hardware execution claim; MODEL_INTEROP matrix lists it as reference-decode only.)

**Acceptance:** pinned specification fixtures decode with declared tolerances before allocation, unsupported variants fail explicitly, and no FP8/MXFP4 support is published in matrices until the corresponding decoding (and, for execution claims, T41.4-style assembly) evidence exists. Until then FP8 and MXFP4 remain unsupported/not declared, consistent with `TASK_4_DTYPE_MATRIX.md` section 5. (Evidence: audit §3/§5 — decoding evidence now exists and is published at reference-decode level only in MODEL_INTEROP; no assembly/execution row is claimed for FP8/MXFP4/NVFP4, no generic FP8 dtype was added, and `TASK_4_DTYPE_MATRIX.md` §5 now records the distinct-format contract with the same no-generic-dtype rule.)

## 5. Non-goals

- Replacing GGUF or TASK_36 K-quant code.
- Claiming CUDA or another physical accelerator without real kernels/hardware.
- Expanding all quantized models to FP32 by default.
- Treating metadata parsing or dequantization primitives as end-to-end model execution.

## 6. Definition of Done

- [x] Selected format variants have pinned fixtures and documented specifications. (Evidence: T41.0 audit §3 selections verified byte-exact in the T41.2–T41.4 audit §1; specifications recorded per format in audit §§2–4.)
- [x] Packed tensors and quantization metadata validate safely. (Evidence: T41.1 contract plus T41.2/T41.3 tensor-set validation and rejection suites; adapter inspection fails on unknown declared quantization.)
- [x] Reference decoding and model assembly are independently tested. (Evidence: parity/decode env-gated tests against the pinned BF16 base and synthetic always-on assembly test; audit §8.)
- [x] Forward execution/performance are claimed only for qualified combinations. (Evidence: forward claimed only for the three pinned qwen2 single-file checkpoints via the dequantized fallback entry; performance claims await T41.5.)
- [x] TASK_43 matrix links to exact evidence. (Evidence: machine-readable `Task41CompatibilityMatrix` records (schema v1, L4 for GPTQ/AWQ/EXL2, L2 for FP8/MXFP4/NVFP4) in `src/interop/compatibility_matrix_t41.go`, mirrored in the TASK_43.md T43.0 matrix table and the MODEL_INTEROP TASK_41 matrix; each record links TASK_38 safetensors adapter identity, pinned HF revisions, and sorted local test/audit evidence, validated by `TestTask41CompatibilityMatrixValidates`.)
