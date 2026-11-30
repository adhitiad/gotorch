# ADR-0011: Opt-in GPU mixed precision and tolerance policy

- Status: Accepted
- Date: 2026-11-30

## Context

The optional GPU backend exposes an opt-in reference path for GPU tensors: explicit device discovery, explicit device selection and bounded host-to-device and device-to-host transfer. Before any kernel executes on a physical device, numerical parity and mixed precision behavior need an explicit, testable policy that callers and backends can declare.

## Constraints

- Pure Go remains the correctness reference; optimized paths are optional and differentially tested.
- The default build must not require any accelerator capability.
- Supported operations must meet declared tolerances; unsupported operations must fail explicitly or use the documented fallback.
- Public API additions before the first stable release are additive and must be documented with an explicit compatibility class.

## Decision

The opt-in GPU backend publishes a mixed precision policy that is declarative and hardware-free:

- `gpu.NewPrecisionPolicy` returns a policy with no supported compute dtype and mixed precision disabled.
- `gpu.PrecisionPolicy.AllowMixedPrecision` enables or disables mixed precision.
- `gpu.PrecisionPolicy.Declare` adds one supported compute dtype with its numerical tolerance.
- `gpu.PrecisionPolicy.Resolve` returns a `gpu.PrecisionDecision` for one compute dtype, or fails with `errs.ErrUnsupportedDType` when no entry is declared.
- `gpu.PrecisionPolicy.SupportedComputeDTypes` returns the declared compute dtypes in ascending order.

When mixed precision is enabled, a declared compute dtype must use a distinct floating-point or complex master weights dtype; otherwise the policy rejects the combination with `errs.ErrInvalidArgument`. Tolerances must be valid before a compute dtype is declared.

## Alternatives

- Execute mixed precision immediately on the reference buffer path. Rejected because no GPU kernel exists yet and parity could not be claimed.
- Keep mixed precision private to the backend implementation. Rejected because unsupported dtype handling must be explicit and testable at the contract boundary.

## Consequences

- Unsupported GPU compute dtypes fail explicitly with a documented sentinel instead of silently falling back.
- The policy remains declarative; entries are added when a backend declares execution support.
- No public API change is required beyond the additive experimental policy surface.

## Security impact

The policy does not change data handling, ownership or cancellation semantics; it only governs which dtype combinations are accepted and how parity bounds are expressed.

## Compatibility and migration notes

The policy types are exported and documented as experimental, so they may change or be removed within a prerelease minor release. No migration step is required for existing callers because mixed precision is disabled by default.

## Validation evidence

- Hardware-free policy tests cover unsupported dtypes, declared tolerances, master weights rules and mixed precision enablement.
- The bounded transfer benchmark covers the reference host-to-device and device-to-host loop.
- Commands run: `go test ./src/gpu -count=1`, `go test -tags gotorch_gpu ./src/gpu -count=1`.
