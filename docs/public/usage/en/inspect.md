# inspect guide

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/inspect` · Language: English

## Summary

Bounded readers that report model artifacts without executing a model.

## Usage

```bash
go doc github.com/adhitiad/gotorch/src/inspect
go run ./cmd/gotorch inspect model --dir=<path>
go run ./cmd/gotorch dispatch --op=add --dtype=float32 --layout=contiguous
```

## Contract

Reports are derived from validated metadata. Malformed paths and files return wrapped sentinel errors.

`Dispatch` answers declared backend-compatibility queries for an
operation/dtype/layout triple. It lists every backend registered in the running
binary with its declared CPU coverage status, the selected backend, and
structured `Problems` (`unsupported_operation`, `unsupported_dtype`,
`unsupported_layout`, `unsupported_backend`). The snapshot allocates no tensor
payload and executes no kernel; it reports declarations, not hardware proof.
Concrete shape-level selection remains in `compute.Registry.Explain` and
compiled `ExecutionPlan.Explain`.

`CollectDiagnostics` composes `Environment` with optional scheduler and
memory-pool stats into one bounded, payload-free snapshot for structured
logs and incident records. Correlation IDs for log fields are validated by
`ValidateCorrelationID` (max 128 bytes, no control characters) and can be
generated with `NewCorrelationID` and propagated through `context` with
`WithCorrelationID`/`CorrelationIDFromContext`. See
[Operability](../../guides/OPERABILITY.md) for the log-field contract and
runbooks.

## Verification

```bash
go test ./src/inspect -count=1
```

## See also

- `registry`, `interop`
- [Public documentation index](../../README.md)
