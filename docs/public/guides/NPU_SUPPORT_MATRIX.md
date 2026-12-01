# NPU Adapter Support Matrix

This document publishes the support matrix for the opt-in NPU adapter (`gotorch_npu` build tag). It lists declared versions, dtypes, operations, and explicitly unsupported cases.

## Adapter Identity

| Field | Value |
|-------|-------|
| Adapter name | `npu-reference` |
| Build tag | `gotorch_npu` |
| Adapter kind | NPU |
| Registration | `npu.NPURegistration()` |

## Declared Versions

| Device | Runtime version | Driver version |
|--------|----------------|----------------|
| `npu:0` | `npu-v1` | `ref-1.0` |
| `npu:1` | `npu-v1` | `ref-1.0` |

## Declared Capabilities

| Capability | Supported |
|------------|-----------|
| FP16 | Yes |
| Int8 | Yes |
| Int4 | Yes |
| TensorCore | Yes |
| MatrixMultiply | Yes |
| Convolution | Yes |
| QuantizedInt8 | Yes |
| QuantizedInt4 | Yes |
| NeuralNetwork | Yes |
| VisionAcceleration | Yes |
| AudioAcceleration | Yes |

## Declared Operations and Tolerances

The following operator/dtype pairs are declared at `CoverageExperimental` status or better. Tolerance is `|got - want| <= Abs + Rel * max(|got|, |want|)`.

| Operation | DType | Status | Abs Tolerance | Rel Tolerance |
|-----------|-------|--------|---------------|---------------|
| add | float32 | experimental | 1e-5 | 1e-5 |
| mul | float32 | experimental | 1e-5 | 1e-5 |
| matmul | float32 | experimental | 5e-5 | 5e-5 |
| relu | float32 | experimental | 1e-6 | 1e-5 |
| conv2d | float32 | experimental | 1e-4 | 1e-4 |

## Explicitly Unsupported Cases

The following are **not** supported by the NPU reference adapter. Requests for these must fail explicitly rather than silently falling back:

| Case | Reason |
|------|--------|
| Any dtype other than `float32` | Only float32 is declared in the coverage matrix |
| Any operation other than add/mul/matmul/relu/conv2d | No coverage entry exists |
| `int8`, `int4`, `bf16`, `fp16` compute | Not declared as supported compute dtypes despite capability bits |
| Mixed precision with master weights | Not declared in this prototype |
| Real hardware probe | Discover returns static reference descriptors only, no hardware scan |
| Vendor SDK loading | Not performed; this is a reference prototype |
| Kernel execution | No NPU kernel execution; buffers are adapter-owned reference byte buffers |

## Discovery Behavior

- `Discover()` returns 2 static reference devices (`npu:0`, `npu:1`) without probing hardware or loading a vendor SDK.
- When the NPU SDK/runtime is absent, `Discover()` returns an empty slice (not an error).
- Context cancellation is honored: a canceled context returns `context.Canceled`.

## Fallback Behavior

- Operations not declared in the coverage matrix fall back to the Pure Go CPU reference path.
- No implicit fallback to another accelerator device occurs; placement is explicit.

## See Also

- [`npu` package](../usage/npu.md)
- [NPU Adapter Guide](./NPU_ADAPTER.md)
- [Accelerator parity and benchmark evidence](./ACCELERATOR_EVIDENCE.md)
- [Platform Support](./PLATFORMS.md)