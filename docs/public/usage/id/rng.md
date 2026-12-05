# rng guide

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/rng` · Language: Bahasa Indonesia

## Summary

Deterministic per-component random generator with explicit seed and serializable state, plus uniform, normal, Bernoulli, IntN, Perm, and Shuffle helpers.

## Usage

```bash
go doc github.com/adhitiad/gotorch/src/rng
```

## Contract

No process-global RNG state is used. A Generator is not safe for concurrent use without external synchronization. Invalid sampling parameters are rejected with errors, and State round-trips through MarshalBinary/UnmarshalState for checkpoint and restore.

## Verification

```bash
go test ./src/rng -count=1
```

## See also

- `data`, `tensor`
- [Public documentation index](../../README.md)
