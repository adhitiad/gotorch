# registry guide

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/registry` · Language: Bahasa Indonesia

## Summary

Versioned, bounded local model registry with artifact digest verification.

## Usage

```bash
go doc github.com/adhitiad/gotorch/src/registry
go run ./cmd/gotorch registry verify --file=<registry.json>
```

## Contract

Unknown fields, unsupported schema versions, path traversal, duplicate names and invalid digests are rejected.

## Verification

```bash
go test ./src/registry -count=1
```

## See also

- `inspect`, `cli`
- [Public documentation index](../../README.md)
