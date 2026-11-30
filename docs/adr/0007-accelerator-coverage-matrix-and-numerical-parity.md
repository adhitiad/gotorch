# ADR-0007: Accelerator Coverage Matrix and Numerical Parity Tolerances

- Status: Accepted
- Date: 2026-11-30

## Context

ADR-0004 through ADR-0006 define explicit device selection, placement/transfer metadata, and opt-in backend discovery. None of them defines how an operator/dtype pair is advertised or what "numerically equivalent to Pure Go" means. Without a declared matrix, a backend could claim broad coverage through a free-form string while skipping most dtypes. Without declared tolerances, parity tests could pass or fail by an unstated, shifting standard.

The CPU reference path remains the correctness authority. An accelerator result is trustworthy only when it is declared for the exact operator and dtype and compared against that reference under an explicit bound.

## Constraints

- No claim of accelerator capability without a declared `Operator`/`DType` entry.
- Pure Go reference is the authority; tolerances are bounds around its output, never a replacement for it.
- Integer and boolean outputs require exact equality; approximate comparison is not meaningful for them.
- Complex values are compared component-wise with the same tolerance rules as real floats.
- NaN matches only NaN; infinities must have the same sign.
- Bounds must be finite, non-negative, and capped so a backend cannot declare an effectively unbounded tolerance.
- Entries are metadata. A `CoverageParityVerified` status is a declaration by the backend, not proof; P14-006 contract tests supply the evidence.
- No vendor SDK, kernel implementation, or tensor-byte operation is added to core.

## Decision

Add `src/accelerator/coverage.go` with these contracts:

- `Operator`: a bounded token such as `matmul`, `conv2d`, or `softmax`, sharing the naming convention of `compute.KernelSpec.Operation`.
- `Tolerance`: `Absolute`, `Relative`, and `ULPs`. Zero values mean exact equality. Limits are `Absolute <= 1e12`, `Relative <= 1.0`, `ULPs <= 4096`; NaN and infinities are rejected. `Tolerance.Accepts(actual, reference)` implements the comparison rule, including the special cases above.
- `CoverageStatus`: `Unsupported`, `Reference`, `Experimental`, `ParityVerified`. `Reference` means Pure Go is the only supported path; `Experimental` means an accelerator path exists but has not passed parity; `ParityVerified` asserts parity evidence is available.
- `CoverageEntry`: one `Operator`/`DType` pair with a status and tolerance. Non-float, non-complex dtypes must use an exact zero tolerance.
- `CoverageMatrix`: an independent, concurrency-safe declaration store with the zero value usable. Duplicate keys are rejected with `errs.ErrInvalidState`; `Entries()` returns a deterministic sorted snapshot. Limit: 4096 entries.

The published initial matrix in `docs/ACCELERATOR_COVERAGE.md` deliberately contains no `ParityVerified` accelerator entries. The matrix is a contract surface: vendors declare entries before any execution path is claimed. Recommended starting tolerances are documented there and are not hardcoded as defaults in core.

Validation errors use `errs.ErrInvalidArgument` for malformed tokens, dtypes, statuses, tolerances, and `errs.ErrInvalidState` for duplicate declarations. Invalid input never panics.

## Alternatives

1. **Free-form capability strings per backend.** Rejected: no stable comparison key, no tolerance semantics, and no portability across vendors.
2. **Universal epsilon constant.** Rejected: wrong across dtypes and magnitudes; would either reject correct low-precision results or accept incorrect high-precision ones.
3. **Tolerance supplied only by the vendor at test time.** Rejected: allows the standard to be weakened after a failing comparison.
4. **Marking all operators as verified by default.** Rejected: would advertise capability that has not been demonstrated.

## Consequences

- Operator/dtype coverage becomes queryable and deterministic before any hardware is present.
- Parity comparison has a single documented implementation, so adapter tests cannot silently change the standard.
- A missing entry is not interpreted as `Unsupported`; callers may explicitly declare `CoverageUnsupported` when they need a negative assertion.
- Backends must maintain their own entries; core does not infer or auto-fill them.
- `CoverageParityVerified` still requires P14-006 contract-test evidence before external claims are made.

## Security impact

- Bounded tokens and entry counts limit memory growth from untrusted declarations.
- Exact-only comparison for integer/bool dtypes prevents type-confusion style tolerance abuse.
- Finite, capped tolerances prevent a provider from declaring `Absolute=Inf` or `Relative=1.0` to make any output pass.
- No vendor code is invoked while declaring or querying coverage.

## Compatibility and migration

Additive package API and documentation only. No existing symbol, wire format, file format, environment variable, or CPU execution path changes.

## Validation evidence

- `go test ./src/accelerator -count=1` covers operator/tolerance validation, comparison edge cases (NaN, infinities, absolute/relative/ULP bounds), dtype-specific exactness, duplicate rejection, entry limits, deterministic ordering, and bounded concurrency.
- `go test ./src/accelerator -run '^TestContract' -count=1` covers P14-006 hardware-free discovery, selection, fallback, cancellation, bounded operations, and the P14-007 parity fixture.
- `go vet ./...` and `go test ./... -count=1` pass.
- Cross-builds for Windows AMD64, Linux AMD64, and Linux ARM64 pass.
- Published matrix contains no verified accelerator claims; the lone `contract-parity` row is the P14-007 fixture, not a backend capability. See `docs/ACCELERATOR_COVERAGE.md`.
