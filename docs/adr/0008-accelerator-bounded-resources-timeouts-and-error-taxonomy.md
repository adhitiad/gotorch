# ADR-0008: Bounded Accelerator Resources, Timeouts and Error Taxonomy

- Status: Accepted
- Date: 2026-11-30

## Context

ADR-0005 defines transfer metadata and ADR-0006 defines bounded discovery, but an accelerator operation workflow still lacks: (a) a way to cap device memory, buffer count and operation count; (b) an explicit timeout that cannot be set to an effectively unbounded value; and (c) a stable error taxonomy that callers can classify with `errors.Is` and `errors.As`.

Without these, an opt-in adapter could reserve unbounded device memory, block a caller forever, or fail with an opaque error string that cannot be handled programmatically. The Pure Go path must remain unaffected.

## Constraints

- Zero values must not create an unbounded budget or timeout.
- All accounting must check overflow before mutation.
- Budgets are instance-local; no global resource state.
- Timeouts derive from a caller-supplied `context.Context`; cancellation is checked before work begins.
- Error classes must map to existing `errs` sentinels where one exists, and to new accelerator-specific sentinels only where needed.
- No vendor SDK, allocation, or kernel execution in core.
- `context.Context` cancellation must be honored at safe boundaries.

## Decision

Add two files to `src/accelerator`:

### `resource.go`

- `ResourceLimits`: `MaxBytes`, `MaxBuffers`, `MaxOperations`. All must be positive and capped (`MaxBytes <= 64 GiB`, `MaxBuffers <= 4096`, `MaxOperations <= 4096`).
- `ResourceRequest` / `ResourceUsage`: non-negative, bounded snapshots. A zero request is valid for metadata-only operations.
- `Budget`: instance-local, mutex-guarded accounting. `Reserve` checks overflow and limits atomically and returns `ErrAllocationLimit` on rejection. `Release` rejects over-release with `errs.ErrInvalidState` and leaves usage unchanged.

### `operation.go`

- New sentinels: `ErrAllocationLimit`, `ErrProviderFailure`, `ErrParityMismatch`.
- `ErrorClass`: `InvalidArgument`, `UnsupportedBackend`, `UnsupportedOperation`, `ResourceExhausted`, `Canceled`, `Timeout`, `ProviderFailure`, `ParityMismatch`, `InvalidState`, plus `Unknown`. Each declared class has a `String()` label and a `Sentinel()`.
- `OperationError`: carries `Class`, optional backend name, `Device`, operation token, and wrapped `Cause`. Implements `Error`, `Is`, and `Unwrap`; `errors.Is` matches both the class sentinel and the cause.
- `Classify(err)`: uses `errors.As` on `OperationError` first, then matches sentinels via `errors.Is`; unrecognized errors map to `ErrorClassUnknown`.
- `OperationPolicy`: mandatory `Limits` and `Timeout` (`0 < Timeout <= 15 minutes`).
- `BeginOperation(ctx, policy)`: validates policy, checks `ctx.Err()`, then derives a bounded context. The caller must call `cancel`.

## Alternatives

1. **`context.WithTimeout` only, no resource budget.** Rejected: does not cap device memory or buffer count.
2. **Global allocator with process-wide limits.** Rejected: hidden state, contention with CPU/BLAS threads, and conflicts with per-workload policies.
3. **String-based error codes.** Rejected: cannot use `errors.Is`/`errors.As`, and no stable taxonomy.
4. **Zero-value policy meaning "no timeout".** Rejected: unbounded waits by accident.

## Consequences

- Callers must supply explicit limits and a timeout before starting an accelerator operation; there is no implicit default.
- Budget accounting is deterministic and race-safe at the metadata layer.
- Every accelerator failure can be classified without parsing error strings.
- Adapter authors still need to call `Reserve`/`Release` at their own allocation boundaries; core does not observe real device memory.

## Security impact

- Overflow-safe accounting prevents int64 wraparound from bypassing byte limits.
- Capped timeout prevents a hostile adapter from holding a caller indefinitely through metadata workflows.
- Bounded tokens for backend and operation names prevent unbounded error strings.
- Provider errors are wrapped, preserving cause context for `errors.Is` without exposing vendor handles.

## Compatibility and migration

Additive package API only. No existing symbol, wire format, file format, environment variable, or CPU execution path changes. Existing `errs` sentinels keep their meaning.

## Validation evidence

- `go test ./src/accelerator -count=1` covers limit validation, reserve/release including exact-limit and over-release cases, overflow-safe rejection, bounded concurrent reservation, error-class sentinels, `errors.Is`/`errors.As` wrapping, classification, policy validation, and cancellation/deadline derivation.
- `go vet ./...` and `go test ./... -count=1` pass.
- Cross-builds for Windows AMD64, Linux AMD64, and Linux ARM64 pass.
- `go test -race` remains a Linux CI responsibility on this Windows host because CGo/`gcc` is absent.
