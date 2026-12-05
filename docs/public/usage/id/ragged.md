# ragged guide

> Status: `Partial` · Import: `github.com/adhitiad/gotorch/src/ragged` · Language: Bahasa Indonesia

## Summary

Initial ragged/nested representation built from slices of per-sequence data, with length and mask derivation, padded collation, and binary serialization helpers.

## Usage

```bash
go doc github.com/adhitiad/gotorch/src/ragged
```

## Contract

Sequence invariants (non-negative lengths, consistent inner dimensions, and in-bounds offsets) are validated on construction and unmarshalling. General ragged compute operations are not claimed; this package provides the representation and collation contract.

## Verification

```bash
go test ./src/ragged -count=1
```

## See also

- `data`, `tensor`
- [Public documentation index](../../README.md)
