# polyglot package

> Status: `Experimental` · Import: `github.com/adhitiad/gotorch/src/polyglot` · Language: English

## Summary

Versioned language-responsibility matrix and fail-closed adapter
negotiation policy for external Python tooling and optional Rust compute
adapters. Pure contracts only: no process execution, no transport, no
payload protocol.

## Usage

```bash
go doc github.com/adhitiad/gotorch/src/polyglot
go test ./src/polyglot -count=1
```

## Contract

- `Responsibilities()` returns the shipped matrix (`ContractVersion = 1`):
  Go owns tensor semantics, model loading, inference, memory, scheduling,
  distributed control, and orchestration; Python is at most `optional`
  external tooling and is `unsupported` on every runtime path; Rust is
  `experimental` only for bounded compute/host-protocol roles and never
  `required`.
- Integration levels (`required`, `optional`, `experimental`,
  `unsupported`) describe dependency, not maturity. The matrix is
  validated as a closed set: duplicate areas, untrimmed statements, a
  required Python/Rust role, or an unsupported Go role are rejected.
- `Negotiate` judges one untrusted `Advertisement` against trusted
  `HostRequirements`. Invalid advertisements, `go` language, protocol
  mismatches, missing operations, and disallowed experimental operations
  return incompatible results with closed reason codes — never a silent
  acceptance. Invalid host requirements are errors.
- Every result carries an explicit fallback (`pure_go` or `fail_closed`).
- `Discover` assesses a bounded `AdvertisementSource`: independent
  per-adapter results sorted by adapter ID, duplicates incompatible after
  the first occurrence, and no partial results when the source bound is
  exceeded.
- The package is a leaf (only `src/errs` plus the standard library), so
  importing it never requires Python, Rust, CGo, or a network service.

## Verification

```bash
go test ./src/polyglot -count=1
```

## See also

- [Polyglot interoperability guide](../../guides/POLYGLOT_INTEROPERABILITY.md) · [`interop` package](interop.md) · [`compute` package](compute.md)
