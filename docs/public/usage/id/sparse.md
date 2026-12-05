# sparse guide

> Status: `Partial` · Import: `github.com/adhitiad/gotorch/src/sparse` · Language: Bahasa Indonesia

## Summary

Initial COO and CSR sparse representations with canonical-form validation, coalescing, conversion between formats, dense expansion, scaling, CSR dense matmul, and binary serialization.

## Usage

```bash
go doc github.com/adhitiad/gotorch/src/sparse
```

## Contract

Shape bounds, index ordering, duplicate handling, and canonical-form invariants are validated on construction and unmarshalling. Sparse autograd is not claimed.

## Verification

```bash
go test ./src/sparse -count=1
```

## See also

- `tensor`, `linalg`
- [Public documentation index](../../README.md)
