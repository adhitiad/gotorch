# cmd-examples guide

> Status: `Implemented` · Executable: `cmd/examples/main.go` · Language: Bahasa Indonesia

## Summary

Runnable inference, training and distributed tutorials using shipped APIs.

## Usage

```bash
go run ./cmd/examples
go run ./cmd/examples --list
```

## Contract

Tutorials use deterministic synthetic data and bounded local execution. They are not performance baselines.

## Verification

```bash
go test ./cmd/examples -count=1
```

## See also

- `training`, `inference`, `distributed`
- [Public documentation index](../../README.md)
