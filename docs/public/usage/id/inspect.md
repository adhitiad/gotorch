# inspect guide

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/inspect` · Language: Bahasa Indonesia

## Summary

Bounded readers that report model artifacts without executing a model.

## Usage

```bash
go doc github.com/adhitiad/gotorch/src/inspect
go run ./cmd/gotorch inspect model --dir=<path>
```

## Contract

Reports are derived from validated metadata. Malformed paths and files return wrapped sentinel errors.

## Verification

```bash
go test ./src/inspect -count=1
```

## See also

- `registry`, `interop`
- [Public documentation index](../../README.md)
