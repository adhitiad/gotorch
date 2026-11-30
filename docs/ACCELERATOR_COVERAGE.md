# Accelerator Coverage Matrix and Parity Tolerances

This document publishes the accelerator operator/dtype coverage surface defined by [ADR-0007](adr/0007-accelerator-coverage-matrix-and-numerical-parity.md). It is a declaration format, not evidence that an accelerator implementation exists.

## Status vocabulary

| Status | Meaning |
|---|---|
| `unsupported` | No accelerator path is declared. Use the Pure Go reference. |
| `reference` | Only the Pure Go reference path is supported. |
| `experimental` | An opt-in adapter path exists but has not passed parity verification. |
| `parity-verified` | The declaring backend provides P14-006 contract-test evidence against the Pure Go reference. |

A missing entry is not automatically `unsupported`. Callers that need a negative assertion should declare `CoverageUnsupported` explicitly.

## Published initial matrix

No accelerator capability entry is `parity-verified`. The only `parity-verified` row below is the P14-007 contract fixture: it exercises the matrix and tolerance contract with no backend, hardware, or kernel claim.

| Operator | DType(s) | Declared status | Notes |
|---|---|---|---|
| `matmul` | all numeric dtypes | `reference` | Pure Go reference remains authoritative; accelerator entries must be declared per dtype. |
| `conv2d` | all numeric dtypes | `reference` | Same rule as `matmul`. |
| `add`, `sub`, `mul`, `div` | all numeric dtypes | `reference` | Elementwise operations; integer/bool results require exact equality. |
| `softmax` | `Float16`, `Float32`, `Float64` | `reference` | Low-precision results use declared tolerances below. |
| `equal`, `not_equal`, `less`, `greater` | all dtypes | `reference` | Boolean results always require exact tolerance. |
| `reduce_sum`, `reduce_max` | all numeric dtypes | `reference` | Reduction order may differ; tolerance must be declared per dtype. |
| `contract-parity` | `Float64` | `parity-verified` | P14-007 contract fixture in `src/accelerator/contract_test.go`; proves the matrix/tolerance contract only, not an accelerator capability. |

The table above describes the CPU-reference baseline plus one contract fixture. It does not declare any backend-specific accelerator entry. A vendor adapter must call `CoverageMatrix.Declare` for each operator/dtype pair it supports.

## Tolerance contract

`Tolerance` has three independent fields:

| Field | Meaning | Cap |
|---|---|---|
| `Absolute` | Maximum absolute difference `|actual - reference|`. | `1e12` |
| `Relative` | Maximum relative difference scaled by `|reference|`. | `1.0` |
| `ULPs` | Maximum ordered-bit distance for floating-point values. | `4096` |

Rules:

- All zero means exact equality.
- NaN matches only NaN.
- Infinities must have the same sign.
- Complex values are compared component-wise.
- Integer and boolean dtypes must use exact tolerance (`{}`). A non-exact tolerance on those dtypes is rejected with `errs.ErrInvalidArgument`.
- Negative, NaN, infinite, or over-cap values are rejected.

`Tolerance.Accepts(actual, reference)` is the single implementation used by parity checks. Adapters must not reimplement a looser comparison.

## Recommended starting tolerances

These are guidance for adapter declarations, not defaults enforced by core:

| DType | Absolute | Relative | ULPs |
|---|---:|---:|---:|
| `Float16` | `1e-3` | `1e-3` | `16` |
| `BFloat16` | `1e-2` | `1e-2` | `32` |
| `Float32` | `1e-6` | `1e-5` | `8` |
| `Float64` | `1e-12` | `1e-12` | `4` |
| `Complex64` | component-wise `Float32` values | component-wise `Float32` values | `8` |
| `Complex128` | component-wise `Float64` values | component-wise `Float64` values | `4` |
| Integer / Bool | `0` | `0` | `0` |

A backend may declare tighter bounds. It may not declare looser bounds than are needed for its dtype without documenting the reason in its adapter repository.

## Declaration example

```go
matrix := accelerator.NewCoverageMatrix()
err := matrix.Declare(accelerator.CoverageEntry{
    Operator: "matmul",
    DType:    dtype.Float32,
    Status:   accelerator.CoverageExperimental,
    Tolerance: accelerator.Tolerance{
        Absolute: 1e-6,
        Relative: 1e-5,
        ULPs:     8,
    },
})
```

`CoverageParityVerified` must only be declared after the P14-006 contract tests pass for that exact operator/dtype pair on that exact runtime target. The P14-007 contract fixture is the sole exception and is not an accelerator capability claim.
