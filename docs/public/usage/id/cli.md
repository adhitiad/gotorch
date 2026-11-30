# cli guide

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/cli` · Language: Bahasa Indonesia

## Summary

Defines the stable output envelope, error codes and command metadata used by the reference executable.

## Usage

```bash
go doc github.com/adhitiad/gotorch/src/cli
go run ./cmd/gotorch --format json version
```

## Contract

Envelope schema version is 1. JSON is one deterministic line; text errors go to stderr. Validation wraps errs.ErrInvalidArgument.

## Verification

```bash
go test ./src/cli -count=1
```

## See also

- `cmd/gotorch`, `inspect`, `registry`
- [Public documentation index](../../README.md)
