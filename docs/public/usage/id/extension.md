# extension guide

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/extension` · Language: Bahasa Indonesia

## Summary

Compile-time descriptor registry with declared capabilities and defensive clones.

## Usage

```bash
go doc github.com/adhitiad/gotorch/src/extension
go test ./src/extension -count=1
```

## Contract

Names are unique. Metadata is bounded and cannot contain credentials. Resolve checks declared capabilities and API compatibility.

## Verification

```bash
go test ./src/extension -count=1
```

## See also

- `cli`, `registry`
- [Public documentation index](../../README.md)
