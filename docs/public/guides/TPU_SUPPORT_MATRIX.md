# TPU Adapter Support Matrix

This document publishes the support matrix for the opt-in TPU adapter (`gotorch_tpu` build tag). It lists declared versions, dtypes, operations, and explicitly unsupported cases.

## Adapter Identity

| Field | Value |
|-------|-------|
| Adapter name | `tpu-reference` |
| Build tag | `gotorch_tpu` |
| Adapter kind | TPU |
| Registration | `tpu.TPURegistration()` |

## Declared Versions

| Device | Runtime version | Driver version |
|--------|----------------|----------------|
| `tpu:0` | `tpu-v2` | `ref-1.0` |
| `tpu:1` | `tpu-v2` | `ref-1.0` |

## Declared Capabilities

| Capability | Supported |
|------------|-----------|
| FP16 | Yes |
| BF16 | Yes |
| Int8 | Yes |
| MatrixMultiply | Yes |
| SparseMatMul | Yes |
| EmbeddingLookup | Yes |
| DynamicShapes | Yes |

## Declared Operations and Tolerances

The following operator/dtype pairs are declared at `CoverageExperimental` status or better. Tolerance is `|got - want| <= Abs + Rel * max(|got|, |want|)`.

| Operation | DType | Status | Abs Tolerance | Rel Tolerance |
|-----------|-------|--------|---------------|---------------|
| add | float32 | experimental | 1e-5 | 1e-5 |
| mul | float32 | experimental | 1e-5 | 1e-5 |
| matmul | float32 | experimental | 5e-5 | 5e-5 |
| relu | float32 | experimental | 1e-6 | 1e-5 |
| sum | float32 | experimental | 2e-5 | 2e-5 |

## Explicitly Unsupported Cases

The following are **not** supported by the TPU reference adapter. Requests for these must fail explicitly rather than silently falling back:

| Case | Reason |
|------|--------|
| Any dtype other than `float32` | Only float32 is declared in the coverage matrix |
| Any operation other than add/mul/matmul/relu/sum | No coverage entry exists |
| `int8`, `int4`, `bf16` compute | Not declared as supported compute dtypes |
| Mixed precision with master weights | Not declared in this prototype |
| Real hardware probe | Discover returns static reference descriptors only, no hardware scan |
| Vendor SDK loading | Not performed; this is a reference prototype |
| Kernel execution | No GPU/TPU kernel execution; buffers are adapter-owned reference byte buffers |

## Discovery Behavior

- `Discover()` returns 2 static reference devices (`tpu:0`, `tpu:1`) without probing hardware or loading a vendor SDK.
- When the TPU SDK/runtime is absent, `Discover()` returns an empty slice (not an error).
- Context cancellation is honored: a canceled context returns `context.Canceled`.

## Fallback Behavior

- Operations not declared in the coverage matrix fall back to the Pure Go CPU reference path.
- No implicit fallback to another accelerator device occurs; placement is explicit.

## See Also

- [`tpu` package](../usage/tpu.md)
- [TPU Adapter Guide](./TPU_ADAPTER.md)
- [Accelerator parity and benchmark evidence](./ACCELERATOR_EVIDENCE.md)
- [Platform Support](./PLATFORMS.md)