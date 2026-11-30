# Model Interoperability Compatibility Matrix

## Scope

This document records the executable compatibility matrix introduced by `P11-001`. The source of truth is `src/interop`: `Operators()`, `DTypes()`, `LookupOperator`, `LookupDType`, `ValidateOperator`, `ValidateDType` and `ValidateMatrix`. `P11-002` adds a bounded Safetensors reader/writer. `P11-003` adds a versioned native container with integrity metadata. `P11-004` adds a bounded ONNX `ModelProto` importer that produces a validated graph representation; `P11-005` adds the matching exporter. Neither executes models. The Hugging Face parser is not implemented yet.

`CompatibilityMatrixVersion` is currently `1`. Any change to an opset range, dtype token, status or GoTorch operation mapping must be reviewed as a compatibility change and reflected in this document in the same commit.

## Status semantics

| Status | Meaning |
|---|---|
| `planned` | Declared target mapping. No format reader/writer is implemented yet. |
| `experimental` | An implementation exists but is not covered by full parity tests. |
| `supported` | An implementation exists and its phase acceptance tests pass. |
| `unsupported` | Deliberately rejected. Loading must fail with an actionable error. |

Hugging Face mappings remain `planned`; implemented ONNX, Safetensors and native dtypes stay `experimental` until per-operator parity fixtures land in `P11-010`. `P11-006` adds byte-level golden fixtures, cross-format round trips, malformed-file cases and limit checks. The GoTorch operations they refer to already exist in `src/compute` and `src/nn`; the status describes the format mapping, not those local operations.

## ONNX operator coverage

`MinOpset` is inclusive. `MaxOpset = 0` (`OpsetOpen`) means there is no upper bound in the matrix. `ValidateOperator` rejects an unknown name, an opset outside the declared range, an explicitly unsupported mapping, or a dtype not listed for that operator.

| ONNX operator | Opset | GoTorch operation | Dtypes | Notes |
|---|---:|---|---|---|
| Add | 7+ | `add` | float32, float64 | Multidirectional broadcasting is the assumed baseline. |
| Sub | 7+ | `sub` | float32, float64 | |
| Mul | 7+ | `mul` | float32, float64 | |
| Div | 7+ | `div` | float32, float64 | |
| Neg | 6+ | `neg` | float32, float64 | |
| Exp | 6+ | `exp` | float32, float64 | |
| Log | 6+ | `log` | float32, float64 | |
| Relu | 6+ | `nn.relu` | float32, float64 | |
| Sigmoid | 6+ | `nn.sigmoid` | float32, float64 | |
| Tanh | 6+ | `nn.tanh` | float32, float64 | |
| ReduceSum | 11+ | `sum` | float32, float64 | `axes` must be a constant input. |
| ReduceMean | 11+ | `mean` | float32, float64 | `axes` must be a constant input. |
| MatMul | 9+ | `matmul` | float32, float64 | Rank-2 inputs only. Batched matmul is not declared. |
| Gemm | 11+ | `nn.linear` | float32, float64 | Rank-2 inputs only; `transA` must be false. `transB` and bias require explicit validation. |
| Reshape | 13+ | `nn.reshape` | float32, float64 | `allowzero=true` is unsupported. |
| Transpose | 13+ | `nn.transpose` | float32, float64 | |
| Softmax | 11+ | `nn.softmax` | float32, float64 | |
| LogSoftmax | 11+ | `nn.logsoftmax` | float32, float64 | |
| Concat | 11+ | `nn.concat_time` | float32, float64 | Time axis only; arbitrary axes are not declared. |
| Conv | 11+ | `nn.conv2d` | float32, float64 | 2D spatial inputs only. |
| MaxPool | 11+ | `nn.max_pool2d` | float32, float64 | 2D spatial inputs only. |
| AveragePool | 11+ | `nn.avgpool2d` | float32, float64 | 2D spatial inputs only; `count_include_pad` is unsupported. |
| LayerNorm | 17+ | `nn.layer_norm` | float32, float64 | |
| Gelu | 20+ | `nn.gelu` | float32, float64 | `approximate=none` only. |

Operators not in this table are unsupported by declaration. This includes control-flow operators, dynamic loops, non-2D convolution/pooling, arbitrary-axis concatenation, string operators, quantization operators and custom ops. `P11-004` and `P11-005` must not expand this list without updating the matrix, tests and this document.

### ONNX importer contract

`ImportONNX(path, limits)` and `ParseONNX(data, limits)` decode a protobuf `ModelProto` without external dependencies. Accepted IR versions are `7..10`; the default-domain opset must be within `7..22`. Every node must use the default domain and an operator from the table above at the declared opset. `ONNXModel.NodesCopy` exposes each node's mapped `GoTorchOp` and `experimental` status. The importer validates graph value references, duplicate outputs, graph outputs, declared shapes, `MatMul`/`Gemm` rank 2, convolution/pooling rank 4, constant `axes` inputs for reductions, and rejects `Reshape allowzero`, `Gemm transA`, `AveragePool count_include_pad` and non-`none` `Gelu approximate`. Initializers are decoded from `raw_data` or packed/unpacked typed repeated fields; float16 and bfloat16 require `raw_data`.

`DefaultONNXLimits()` bounds file bytes, nested message bytes, nodes, tensors, attributes, dimensions, elements, strings, depth, inputs and outputs. A breach returns `*interop.ResourceLimitError` (`interop.IsResourceLimit`). Malformed protobuf, unknown fields in the bounded header paths, duplicate fields and length mismatches return `errs.ErrInvalidSerialization`; unknown versions return `errs.ErrUnsupportedSerializationVersion`; unsupported operators/domains/constraints return `errs.ErrUnsupportedOperation`; unsupported dtypes return `errs.ErrUnsupportedDType`. `ONNXModel.Initializer`, `InputsCopy`, `OutputsCopy`, `NodesCopy`, `ValueShape` and `ValueDType` return defensive copies. `ONNXModel.Close` releases owned initializer tensors.

### ONNX exporter contract

`NewONNXModel(irVersion, opset, name)` builds an empty graph with an explicit IR version and default-domain opset. `AddInput`, `AddOutput`, `AddValueInfo`, `SetInitializer` and `AddNode` copy their arguments, validate dtype/shape against `DefaultONNXLimits()` and the operator matrix, and reject duplicate value names. `AddNode` fills `GoTorchOp` from the matrix and labels the node `experimental`; a differing `GoTorchOp` is an `errs.ErrInvalidArgument`, and an operator or domain outside the matrix is `errs.ErrUnsupportedOperation`.

`MarshalONNX(model)` validates the graph and emits a `ModelProto` with sorted opset imports, nodes, initializers, intermediate `value_info`, inputs and outputs. Initializers use little-endian `raw_data` so float16 and bfloat16 bit patterns are preserved. `ExportONNX(path, model)` marshals and writes the file atomically. Both enforce `ONNXLimits` on emitted messages and total file bytes; breached limits return `*interop.ResourceLimitError`. A graph without outputs returns `errs.ErrInvalidSerialization`. Imported models can be marshalled and re-imported without changing declared values or initializer contents. Exported mappings remain `experimental` until per-operator parity fixtures land in `P11-010`.

## Dtype coverage

### ONNX TensorProto

| Token | GoTorch dtype | Status | Conversion |
|---|---|---|---|
| `FLOAT` | `float32` | experimental | direct |
| `DOUBLE` | `float64` | experimental | direct |
| `FLOAT16` | `float16` | experimental | raw bits preserved; compute conversion later |
| `BFLOAT16` | `bfloat16` | experimental | raw bits preserved; compute conversion later |
| `BOOL` | `bool` | experimental | direct |
| `INT8`, `UINT8`, `INT16`, `UINT16`, `INT32`, `UINT32`, `INT64`, `UINT64` | matching integer dtype | experimental | direct |
| `COMPLEX64`, `COMPLEX128` | complex dtypes | unsupported | no compute path |
| `STRING` | none | unsupported | no tensor dtype |
| `FLOAT8E4M3FN`, `FLOAT8E5M2` | none | unsupported | no GoTorch dtype |

### Safetensors

| Token | GoTorch dtype | Status | Conversion |
|---|---|---|---|
| `BOOL` | `bool` | experimental | direct |
| `U8`, `I8`, `I16`, `U16`, `I32`, `U32`, `I64`, `U64` | matching integer dtype | experimental | direct |
| `F16` | `float16` | experimental | expand to float32 for compute |
| `BF16` | `bfloat16` | experimental | expand to float32 for compute |
| `F32` | `float32` | experimental | direct |
| `F64` | `float64` | experimental | direct |
| `F8_E4M3`, `F8_E5M2` | none | unsupported | no GoTorch dtype |

`P11-002` implements `ReadSafetensorsFile`, `ParseSafetensors`, `MarshalSafetensors` and `WriteSafetensorsFile` in `src/interop`. The reader checks the 8-byte header length, rejects duplicate/unknown header fields, validates every dtype, shape, offset and payload length, requires offsets to cover the payload exactly without gaps or overlaps, and copies data out of the input buffer. The writer emits deterministic sorted headers and writes through a temporary file plus rename. `DefaultSafetensorsLimits()` bounds file bytes, header bytes, tensor count, shape rank, element count and string length; callers may pass stricter limits. A breach returns `*interop.ResourceLimitError`, detectable with `interop.IsResourceLimit`.

### Native model format

Native dtype names follow `dtype.DType.String()`. `bool`, integer dtypes, `float16`, `bfloat16`, `float32` and `float64` are implemented as `experimental`. `complex64` and `complex128` are explicitly unsupported for model interchange.

`P11-003` defines a versioned container around the existing binary payloads. Its layout is: magic `GOTMODEL` (8 bytes), container version `uint32` little-endian (currently `1`), header length `uint32` little-endian, header SHA-256 digest (32 bytes), canonical JSON header, then the payload. The header declares `kind`, `payload_version`, `payload_bytes`, `payload_sha256` and bounded `metadata`. `ParseNative` verifies the magic, rejects unknown container versions with `errs.ErrUnsupportedSerializationVersion`, rejects duplicate/unknown header fields, checks every declared limit before copying, and verifies both digests. A digest mismatch returns `interop.ErrIntegrityMismatch`. The digest detects corruption; it is not authentication or a signature.

`nn.StateDict` payloads use `NativeKindState` (`nn.StateDict`) and `NativeStatePayloadVersion = 1`. `training.Checkpoint` payloads use `NativeKindCheckpoint` (`training.Checkpoint`) and declare the checkpoint's own version (currently `2`) in the wrapper header. `MarshalNativeState`, `WriteNativeStateFile`, `MarshalNativeCheckpoint`, `WriteNativeCheckpointFile`, `ReadNativeFile`, `NativeFile.StateDict`, `NativeFile.Checkpoint`, `NativeFile.Verify` and `DefaultNativeLimits()` expose this contract. Existing `nn.StateDict.MarshalBinary` and `training.Checkpoint.MarshalBinary` are unchanged; the wrapper adds versioning and integrity without invalidating earlier files.

### Hugging Face config metadata

`float16`, `bfloat16`, `float32` and `float64` are declared as planned config dtype tokens for `P11-008`. `auto` is unsupported as a dtype value because it must be resolved from weight metadata first.

## Unsupported scope (P11-007)

Support is a closed list: `Operators()` and `DTypes()` are the source of truth. A capability is not supported merely because a format mentions it or because a related GoTorch operation exists locally.

### ONNX

Everything outside the operator table is deliberately unsupported. Operators, domains, constrained attributes and disallowed operator dtypes fail with `errs.ErrUnsupportedOperation` or `errs.ErrUnsupportedDType`; version and opset-range failures use `errs.ErrUnsupportedSerializationVersion`. This includes:

- non-default domains, custom operators, and control-flow/loop operators such as `If`, `Loop` and `Scan`;
- string, quantization/dequantization, random, dynamic-shape and indexing operators not present in the table;
- an opset outside `7..22`, an IR version outside `7..10`, or an operator below its declared `MinOpset`;
- graph shapes and attributes beyond the declared subset: batched `MatMul`, non-2D `Conv`/`MaxPool`/`AveragePool`, arbitrary-axis `Concat`, `Gemm transA=true`, `Reshape allowzero=true`, `AveragePool count_include_pad=true`, non-`none` `Gelu approximate`, and `ReduceSum`/`ReduceMean` without a constant `axes` input;
- operator dtypes other than `float32` and `float64`, even when that dtype is accepted for a serialized initializer.

The importer and exporter reject these cases instead of rewriting the graph. Exported mappings stay `experimental` until per-operator parity fixtures land in `P11-010`.

### Dtype and metadata tokens

- ONNX: `COMPLEX64`, `COMPLEX128`, `STRING`, `FLOAT8E4M3FN`, `FLOAT8E5M2`.
- Safetensors: `F8_E4M3`, `F8_E5M2`.
- Native: `complex64`, `complex128`.
- Hugging Face config: `auto` is unsupported until resolved from weight metadata; no Hugging Face parser is implemented yet.

Unknown tokens fail as well. Callers must not infer a dtype from a file name, tensor name or nearby metadata.

## Conversion rules (P11-007)

- There is no implicit dtype promotion, requantization, scaling or layout rewrite. A mismatch fails with `errs.ErrUnsupportedDType`, `errs.ErrUnsupportedOperation` or `errs.ErrInvalidArgument` depending on where it is detected.
- Direct mapping preserves the declared GoTorch dtype and value. Integer data is range-checked; file endianness is handled by the format codec, not exposed as a conversion option.
- Float16 and bfloat16 are stored as raw GoTorch bit patterns. ONNX requires `raw_data` and the exporter always emits `raw_data`; native stores the bits directly; Safetensors preserves the bits in storage and expands to float32 only at the compute boundary through `src/quantization`. No silent precision claim is made.
- ONNX import produces a validated graph description and ONNX export serializes one. Neither executes the graph, performs constant folding, or maps an arbitrary external graph to a GoTorch architecture.
- A Safetensors or native weight file is weights/checkpoint data only. It does not imply support for the source architecture, tokenizer, generation configuration or inference path; that support is reported per artifact by later manifests (`P11-009` and `P11-010`).

## Compatibility and versioning (P11-007)

- `CompatibilityMatrixVersion` is currently `1`. Changing an operator name, opset range, dtype token, status or GoTorch operation mapping is a compatibility change: bump the version and update this document, `docs/CORE_CONTRACTS.md`, tests and the checklist in the same commit.
- Format versions are explicit. ONNX accepts IR `7..10` and default-domain opset `7..22`; the native container is version `1` with `nn.StateDict` payload version `1` and `training.Checkpoint` payload version `2`. Safetensors uses an 8-byte header length plus a bounded JSON header and explicit offsets, with no separate version field. Hugging Face support is planned and has no file contract yet.
- Readers reject unknown versions and malformed headers; writers emit the current versions. Existing `nn.StateDict` and `training.Checkpoint` binary payloads remain valid inside container version `1`; future versions need explicit reader support.
- `planned` means no reader/writer exists. `experimental` means an implementation exists but per-operator parity is not proven. `supported` requires passing phase acceptance, including the manifests and parity fixtures from `P11-010`. `unsupported` is a deliberate rejection with an actionable error. A passing byte-level fixture does not promote a mapping to `supported`.
- Errors preserve context and are matched with `errors.Is`/`errors.As`: `errs.ErrUnsupportedOperation` for unsupported operators, domains, opsets and attributes; `errs.ErrUnsupportedDType` for unsupported or disallowed dtypes; `errs.ErrUnsupportedSerializationVersion` for version/opset range failures; `errs.ErrInvalidSerialization` for malformed, duplicate, truncated or inconsistent input; `interop.ResourceLimitError`/`interop.IsResourceLimit` for limit breaches; and `interop.ErrIntegrityMismatch` for native digest mismatches. Invalid builder input returns `errs.ErrInvalidArgument` instead of panicking.
- `LookupOperator` and `LookupDType` return copies; callers cannot mutate the global matrix. `ValidateMatrix` rejects duplicate keys, inverted opset ranges, unknown GoTorch operation names and mappings without a valid dtype.
- All external files are untrusted. Size, count, shape, offset, string and nesting checks happen before allocation or copying. Native digests detect corruption but are not authentication or signatures. No blanket compatibility claim is allowed: support is reported per architecture/config, tokenizer, weight format, dtype, inference path and tested platform.

## Direct Go workflow target

The intended workflow is Go-native: inspect config and weight metadata, validate the matrix, load only declared dtypes, map declared operators to registered GoTorch operations, then run supported inference or training. Python export scripts are not part of the target path. `P11-007` records the unsupported boundary; `P11-011` will document the actual commands and the architectures/operators that remain unsupported.
