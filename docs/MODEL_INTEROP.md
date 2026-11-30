# Model Interoperability Compatibility Matrix

## Scope

This document records the executable compatibility matrix introduced by `P11-001`. The source of truth is `src/interop`: `Operators()`, `DTypes()`, `LookupOperator`, `LookupDType`, `ValidateOperator`, `ValidateDType` and `ValidateMatrix`. `P11-002` adds a bounded Safetensors reader/writer. ONNX, native-format and Hugging Face parsers are not implemented yet.

`CompatibilityMatrixVersion` is currently `1`. Any change to an opset range, dtype token, status or GoTorch operation mapping must be reviewed as a compatibility change and reflected in this document in the same commit.

## Status semantics

| Status | Meaning |
|---|---|
| `planned` | Declared target mapping. No format reader/writer is implemented yet. |
| `experimental` | An implementation exists but is not covered by full parity tests. |
| `supported` | An implementation exists and its phase acceptance tests pass. |
| `unsupported` | Deliberately rejected. Loading must fail with an actionable error. |

ONNX, native and Hugging Face mappings are `planned`; implemented Safetensors dtypes are `experimental` until external parity fixtures land in `P11-006`. The GoTorch operations they refer to already exist in `src/compute` and `src/nn`; the status describes the format mapping, not those local operations.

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

## Dtype coverage

### ONNX TensorProto

| Token | GoTorch dtype | Status | Conversion |
|---|---|---|---|
| `FLOAT` | `float32` | planned | direct |
| `DOUBLE` | `float64` | planned | direct |
| `FLOAT16` | `float16` | planned | expand to float32 for compute |
| `BFLOAT16` | `bfloat16` | planned | expand to float32 for compute |
| `BOOL` | `bool` | planned | direct |
| `INT8`, `UINT8`, `INT16`, `UINT16`, `INT32`, `UINT32`, `INT64`, `UINT64` | matching integer dtype | planned | direct |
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

Native dtype names follow `dtype.DType.String()`. `bool`, integer dtypes, `float16`, `bfloat16`, `float32` and `float64` are declared as planned for `P11-003`. `complex64` and `complex128` are explicitly unsupported for model interchange.

### Hugging Face config metadata

`float16`, `bfloat16`, `float32` and `float64` are declared as planned config dtype tokens for `P11-008`. `auto` is unsupported as a dtype value because it must be resolved from weight metadata first.

## Conversion and failure policy

- Float16 and BFloat16 are stored as their GoTorch bit patterns and expanded to float32 for compute through the existing `src/quantization` helpers. No silent precision claim is made.
- An unsupported format token fails with `errs.ErrUnsupportedDType`; an unsupported operator, opset or intentional mapping fails with `errs.ErrUnsupportedOperation`.
- `LookupOperator` and `LookupDType` return copies. Callers cannot mutate the global matrix.
- `ValidateMatrix` is a testable invariant. It rejects duplicate keys, inverted opset ranges, unknown GoTorch operation names and mappings without a valid dtype.
- File size, tensor count, shape, offset and string limits are enforced by the Safetensors parser before payload copying. ONNX, native and Hugging Face nesting limits remain acceptance criteria for their parser tasks.

## Direct Go workflow target

The intended workflow is Go-native: inspect config and weight metadata, validate the matrix, load only declared dtypes, map declared operators to registered GoTorch operations, then run supported inference or training. Python export scripts are not part of the target path. `P11-011` will document the actual commands and the architectures/operators that remain unsupported.
