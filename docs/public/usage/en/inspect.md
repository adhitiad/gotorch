# inspect guide

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/inspect` · Language: English

## Summary

Bounded readers that report model artifacts without executing a model.

## Usage

```bash
go doc github.com/adhitiad/gotorch/src/inspect
go run ./cmd/gotorch inspect model --dir=<path>
```

## Contract

Reports are derived from validated metadata. Malformed paths and files return wrapped sentinel errors.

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
