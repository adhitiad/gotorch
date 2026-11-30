# profiler guide

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/profiler` · Language: Bahasa Indonesia

## Summary

Bounded static reports and an execution decorator for compiler plans.

## Usage

```bash
go doc github.com/adhitiad/gotorch/src/profiler
go run ./cmd/gotorch profile plan --plan=<path>
```

## Contract

Problem codes are closed and sorted. Snapshots are defensive copies; a nil plan returns ErrInvalidArgument.

## Verification

```bash
go test ./src/profiler -count=1
```

## See also

- `compiler`, `cli`
- [Public documentation index](../../README.md)
