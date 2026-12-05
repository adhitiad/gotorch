# linalg guide

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/linalg` · Language: Bahasa Indonesia

## Summary

Pure Go dense linear algebra primitives and factorizations for float32 and float64 tensors: dot, norm, outer, matmul, matvec, transpose, and diag, plus LU, Cholesky, QR, SVD, symmetric and general eigen decomposition, Schur form, and least squares.

## Usage

```bash
go doc github.com/adhitiad/gotorch/src/linalg
```

## Contract

Only float32 and float64 inputs are accepted. Factorizations operate on rank-2 matrices; MatMul additionally supports batched broadcast. Rank, shape, symmetry, positive-definiteness, and convergence failures are returned as explicit errors. No BLAS or LAPACK backend is connected; the Pure Go implementation is the reference.

## Verification

```bash
go test ./src/linalg -count=1
```

## See also

- `tensor`, `compute`
- [Public documentation index](../../README.md)
