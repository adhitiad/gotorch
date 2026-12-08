# TASK 11 — PyTorch Compatibility & Migration: Audit Record (T11.0)

> **Task ID:** T11.0 — Compatibility audit and support matrix
> **Status:** Complete
> **Date:** 2026-12-07
> **Owner:** coding agent
> **Branch:** `main`
> **Scope:** Audit `src/interop`, ONNX, Safetensors, native container, Hugging Face config/weight mapping, model manifests, and operation registry. Document existing mappings and build the compatibility taxonomy.

## 1. Compatibility taxonomy (five levels, from TASK_11.md §2)

A lower level never implies a higher one. Support claims must be reported separately per level:

| Level | Meaning | Evidence required |
|---|---|---|
| **Artifact-readable** | Parser can safely read metadata/weights. | Bounded parser, limit tests, malformed-file tests. |
| **Architecture-mappable** | Config/keys map to a GoTorch architecture. | Architecture matrix entry, `ValidateHuggingFaceArchitecture` tests. |
| **Executable** | Model constructs and runs. | `BuildAndLoadDecoderOnlyModel`, forward tests, golden fixtures. |
| **Numerically-parity-verified** | Selected outputs match reference within declared tolerances. | Golden fixtures, differential tests, pinned PyTorch version. |
| **Training-compatible** | Optimizer/autograd/training state can be imported or reconstructed. | Optimizer state fixtures, gradient parity tests. |

## 2. Audit results by format

### ONNX (`src/interop/onnx.*`)

- **Status:** `experimental` for every declared operator; no operator is `supported`.
- **IR version:** `7..10` accepted; outside range → `errs.ErrUnsupportedSerializationVersion`.
- **Default-domain opset:** `7..22` accepted; outside range → version/opset error.
- **Domains:** only default domain (`""`) accepted; non-default/custom domains → `errs.ErrUnsupportedOperation`.
- **Operator count:** 22 declared in `operator_matrix.go`, all `StatusExperimental`, dtypes `float32`/`float64` only.
- **Execution:** importer produces a validated graph description only; it does **not** execute, fold, or lower to kernels. Export serializes a validated graph only.
- **Security:** bounded file/message/node/tensor/attribute/dim/element/string/depth/input/output counts; `ResourceLimitError` on breach; duplicate field rejection; trailing bytes rejected.
- **Tests:** `onnx_test.go`, `onnx_export_test.go`, `parity_golden_test.go`, `parity_limits_test.go`, `parity_manifest_test.go`, `parity_onnx_dtypes_test.go`.

Operator matrix (from `operator_matrix.go`):

| ONNX op | Min opset | GoTorch op | Dtypes | Notes |
|---|---:|---|---|---|
| Add | 7 | `add` | f32, f64 | |
| Sub | 7 | `sub` | f32, f64 | |
| Mul | 7 | `mul` | f32, f64 | |
| Div | 7 | `div` | f32, f64 | |
| Neg | 6 | `neg` | f32, f64 | |
| Exp | 6 | `exp` | f32, f64 | |
| Log | 6 | `log` | f32, f64 | |
| Relu | 6 | `nn.relu` | f32, f64 | |
| Sigmoid | 6 | `nn.sigmoid` | f32, f64 | |
| Tanh | 6 | `nn.tanh` | f32, f64 | |
| ReduceSum | 11 | `sum` | f32, f64 | constant `axes` |
| ReduceMean | 11 | `mean` | f32, f64 | constant `axes` |
| MatMul | 9 | `matmul` | f32, f64 | rank-2 only |
| Gemm | 11 | `nn.linear` | f32, f64 | rank-2; transA=false |
| Reshape | 13 | `nn.reshape` | f32, f64 | allowzero unsupported |
| Transpose | 13 | `nn.transpose` | f32, f64 | |
| Softmax | 11 | `nn.softmax` | f32, f64 | |
| LogSoftmax | 11 | `nn.logsoftmax` | f32, f64 | |
| Concat | 11 | `nn.concat_time` | f32, f64 | time axis only |
| Conv | 11 | `nn.conv2d` | f32, f64 | 2D spatial only |
| MaxPool | 11 | `nn.max_pool2d` | f32, f64 | 2D spatial only |
| AveragePool | 11 | `nn.avgpool2d` | f32, f64 | count_include_pad unsupported |
| LayerNorm | 17 | `nn.layer_norm` | f32, f64 | |
| Gelu | 20 | `nn.gelu` | f32, f64 | approximate=none only |

Unsupported ONNX dtypes: `COMPLEX64`, `COMPLEX128`, `STRING`, `FLOAT8E4M3FN`, `FLOAT8E5M2`.

### Safetensors (`src/interop/safetensors.*`)

- **Status:** `experimental` for all dtype tokens (`BOOL`, `U8`/`I8`/`I16`/`U16`/`I32`/`U32`/`I64`/`U64`, `F16`, `BF16`, `F32`, `F64`); `F8_E4M3`, `F8_E5M2` unsupported.
- **Reader:** `ParseSafetensors`/`ReadSafetensorsFile` validates 8-byte header length, dtype/shape/offset/payload, no gaps/overlaps, copies data out of input buffer.
- **Writer:** `MarshalSafetensors`/`WriteSafetensorsFile` writes deterministic sorted headers via temp file + rename.
- **Sharded index:** `ParseSafetensorsIndex`/`ReadSafetensorsIndexFile` accepts `metadata.total_size` + `weight_map`; shard names must be safe ASCII basenames ending `.safetensors`; no `..`, absolute paths, or separators.
- **Weight loading:** `LoadSafetensorsWeights` materializes into `nn.StateDict` with strict/missing/unexpected/duplicate diagnostics (`WeightKeyError`), per-shard processing in sorted order, context checks between shards/tensors, partial state closed on error.
- **Limits:** `DefaultSafetensorsLimits` (1 GiB file, 1 MiB header, 4096 tensors, rank 8, 2^26 elements, 4 KiB strings); `SafetensorsLoadLimits` for cumulative shard bytes.
- **Tests:** `safetensors_test.go`, `safetensors_reader.go`, `safetensors_writer.go`, `safetensors_index_test.go`, `safetensors_loader_test.go`, `parity_golden_test.go`.

### Native container (`src/interop/native.*`)

- **Status:** `experimental` for `bool`, integers, `float16`, `bfloat16`, `float32`, `float64`; `complex64`, `complex128` unsupported.
- **Layout:** magic `GOTMODEL` (8 bytes), container version `uint32` LE (currently 1), header length `uint32` LE, header SHA-256, canonical JSON header, payload.
- **Payload kinds:** `NativeKindState` (`nn.StateDict`, payload version 1), `NativeKindCheckpoint` (`training.Checkpoint`, payload version 2).
- **Verification:** magic, container version, duplicate/unknown header fields, limits, both digests; mismatch → `ErrIntegrityMismatch` (corruption detection, not authentication/signature).
- **Tests:** `native_test.go`, `parity_golden_test.go`.

### Hugging Face config/generation metadata (`src/interop/huggingface.*`)

- **Status:** `llama`, `mistral`, `qwen2` → `experimental`; `bert`, `gpt2` → `planned` (rejected by `ValidateHuggingFaceArchitecture`).
- **Config fields accepted:** `_name_or_path`, `architectures`, `bos_token_id`, `eos_token_id`, `hidden_act`, `hidden_size`, `intermediate_size`, `layer_norm_eps`, `max_position_embeddings`, `model_type`, `num_attention_heads`, `num_hidden_layers`, `num_key_value_heads`, `pad_token_id`, `rms_norm_eps`, `rope_theta`, `tie_word_embeddings`, `torch_dtype`, `torchscript`, `transformers_version`, `use_cache`, `vocab_size`.
- **Required:** `model_type`, `architectures`, `torch_dtype`, `hidden_act`, `vocab_size`, `hidden_size`, `intermediate_size`, `num_hidden_layers`, `num_attention_heads`, `max_position_embeddings`.
- **Generation fields accepted:** `_from_model_config`, `bos_token_id`, `do_sample`, `eos_token_id`, `max_length`, `max_new_tokens`, `num_return_sequences`, `pad_token_id`, `repetition_penalty`, `temperature`, `top_k`, `top_p`, `transformers_version`.
- **Rejected:** duplicate keys, unknown fields, trailing JSON, non-finite numbers, invalid UTF-8, control characters, limit breaches, `torch_dtype: "auto"`.
- **Architecture matrix:** 5 entries mapping `model_type` + class → GoTorch arch (decoder block / encoder stack), norm, feed-forward, position, dtypes.
- **Tests:** `huggingface_config_test.go`, `huggingface_generation_test.go`, `huggingface_plan_test.go`.

### Model compatibility manifest (`src/interop/manifest.*`)

- **Version:** `ManifestVersion = 2` (v1 rejected).
- **Dimensions:** `config`, `tokenizer`, `weights`, `dtype`, `inference`.
- **Validation:** against registries (architecture must be known HF model type, `config.version == HuggingFaceMetadataVersion`, weights format/layout, dtype via `LookupDType`, operations via `LookupOperator` at declared opset); arrays sorted and unique; status cannot exceed registry status; `supported` requires parity evidence for all five dimensions; `planned` forbids parity claims.
- **Fixtures:** `VerifyManifestFixtures` checks each `true` parity dimension has a fixture, safe basenames, size bound, constant-time SHA-256 digest comparison.
- **Tests:** `manifest_test.go`, `manifest_validate.go`, `manifest_verify.go`, `parity_manifest_test.go`.

### Model bundle export/load (`src/interop/model_build.*`, `model_export.*`, `model_mapping.*`)

- `ExportDecoderOnlyModel` writes `config.json`, `generation_config.json`, `model.safetensors`, tokenizer assets (32 MiB/file cap), `adapter.state` optionally, `model-manifest.json`.
- `LoadModelBundle` validates manifest, rebuilds shard index, strict loads weights via `BuildAndLoadDecoderOnlyModel`, applies LoRA adapter if present.
- **Tests:** `model_build_test.go`, `model_export_test.go`, `model_golden_test.go`, `workflow_example_test.go`.

## 3. Semantic differences: PyTorch vs GoTorch

Identified for migration guidance (T11.1):

| Area | PyTorch | GoTorch | Migration note |
|---|---|---|---|
| Indexing | 0-based, negative indices, advanced indexing | 0-based, checked offsets, no negative strides | Document negative-index handling; views require contiguous input for Reshape |
| Broadcasting | multidirectional, implicit | multidirectional baseline for Add/Sub/Mul/Div | GoTorch views are not implicitly broadcast-writable |
| Dtype promotion | type promotion table (e.g. int+float→float) | no implicit promotion; mismatch fails with `ErrUnsupportedDType` | Explicit conversion required in migration |
| Reduction precision | order-dependent, backend-defined | Pure Go reference; SIMD/BLAS may differ | Use documented tolerances, not bitwise comparison |
| Layout | NCHW/NHWC/channels-last flexible | NCHW Conv2D/pooling documented; time-axis Concat | Converter must normalize layout before import |
| Padding | Conv/pool padding modes varied | Conv2D/MaxPool/AvgPool 2D spatial only; count_include_pad unsupported | Reject or pad explicitly before import |
| Optimizer | SGD/Adam/AdamW with decoupled/coupled decay variants | SGD momentum/Nesterov, Adam/AdamW decoupled decay | Map epsilon, bias correction, step count explicitly |
| RNG | global torch RNG + per-generator | deterministic seeded initializers; local `math/rand` sources | Seed must be pinned and injected explicitly |
| Serialization | `torch.load` / pickle (arbitrary objects) | Safetensors / native container / ONNX only; no pickle | No `.pt`/`.pth`/`.pkl` unpickle in core |

## 4. Security guarantees preserved

- No arbitrary `.pt`/`.pth`/`.pkl`/pickle deserialization in core (`TASK_11.md` §3 T11.4 guardrail).
- All external files untrusted; size/count/shape/offset/string/nesting checks before allocation or copying.
- Defensive copies returned by `Operators()`, `DTypes()`, `HuggingFaceArchitectures()`, `ONNXModel.*Copy`, `Initializer`, `SafetensorsFile`, manifest accessors.
- Resource limits enforced on every format (`ONNXLimits`, `SafetensorsLimits`, `SafetensorsLoadLimits`, `HuggingFaceLimits`, `NativeLimits`, `ManifestLimits`).
- `ResourceLimitError` detectable via `interop.IsResourceLimit`.
- Native/manifest digests use constant-time comparison; digests detect corruption, not authentication.
- Weight key diagnostics report Missing/Unexpected/Unmapped/Duplicates/DuplicateTargets instead of silent drops.

## 5. Gap analysis (input to T11.1–T11.7)

| Area | Current state | Gap |
|---|---|---|
| Safetensors/native | Bounded formats + integrity metadata | Architecture-bound execution tests; real-checkpoint parity |
| ONNX | Restricted import/export subset | Operator execution + expanded parity |
| HF config | Experimental metadata mappings | Complete architecture/weight/tokenizer workflows |
| `.pt`/`.pth`/pickle | Not supported (core boundary) | Safe conversion pathway only; no core unpickle |
| Operator parity | Partial (matrix declared, experimental) | Version-pinned forward/gradient fixtures |
| Optimizer state | GoTorch formats exist | Explicit compatible conversion subset |
| Python API compatibility | Not a target | Documented Go-native migration recipes |

## 6. Files audited

`src/interop/compatibility.go`, `operator_matrix.go`, `dtype_matrix.go`, `huggingface.go`, `huggingface_arch.go`, `huggingface_config.go`, `huggingface_generation.go`, `huggingface_json.go`, `huggingface_plan.go`, `onnx.go`, `onnx_proto.go`, `onnx_tensor.go`, `onnx_types.go`, `onnx_validate.go`, `onnx_build.go`, `onnx_export.go`, `onnx_write.go`, `safetensors.go`, `safetensors_reader.go`, `safetensors_writer.go`, `safetensors_index.go`, `safetensors_loader.go`, `native.go`, `native_header.go`, `native_helpers.go`, `manifest.go`, `manifest_json.go`, `manifest_json_enum.go`, `manifest_json_nested.go`, `manifest_validate.go`, `manifest_verify.go`, `model_build.go`, `model_export.go`, `model_mapping.go`, `limits.go`, `bundle_checksum.go`.

## 7. Verification

- `go test ./src/interop/...` passes.
- `go vet ./src/interop/...` passes.
- `gofmt -l src/interop` clean.
- Cross-builds `GOOS=windows GOARCH=amd64`, `GOOS=linux GOARCH=amd64`, `GOOS=linux GOARCH=arm64` pass.

## 8. Acceptance (T11.0)

- [x] `src/interop`, ONNX, Safetensors, native container, Hugging Face config/weight mapping, model manifests, and operation registry audited.
- [x] Supported/experimental/planned/unsupported mappings documented by format, opset, dtype, architecture, tokenizer, and runtime (sections 2–4 above).
- [x] Compatibility taxonomy built using the five levels (section 1 above).
- [x] PyTorch vs GoTorch semantic differences identified (section 3 above).
- [x] Existing bounded parsing and security guarantees preserved and documented (section 4 above).
- [x] Support claims are granular and backed by files, tests, and compatibility fixtures (sections 2, 6, 7 above).
