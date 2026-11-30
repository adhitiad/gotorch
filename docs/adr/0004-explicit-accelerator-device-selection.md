# ADR-0004: Explicit Accelerator Device Selection

- Status: Accepted
- Date: 2026-11-30

## Context

GoTorch is CPU-first. SIMD and BLAS are optional optimized CPU paths, and no vendor SDK may be required to build or test the core module. The 1.0.0 accelerator work needs a boundary for optional GPU/TPU/NPU devices without changing existing tensor, autograd, compute, compiler or distributed contracts.

An implicit selector would make program behavior depend on host hardware and registered backends. That would weaken reproducibility, hide CPU fallback, and make security review of vendor loading harder.

## Constraints

- No automatic device choice, environment-variable default, or process-global device registry.
- The core module builds and tests without CGo or vendor SDKs.
- CPU remains a valid explicit choice; it is not injected when another device is unavailable.
- Capability flags are hardware properties, not operator or numerical parity guarantees.
- Selection is local, synchronous and hardware-free; it performs no I/O and no allocation of device memory.

## Decision

Add `src/accelerator` with these public contracts:

- `DeviceKind` (`CPU`, `GPU`, `TPU`, `NPU`) plus a vendor-scoped `Device.ID`.
- `Capability` and `Capabilities` as validated bit flags for declared device properties.
- `Request{Device, Required}` as the only selection input. An empty or invalid device is rejected with `errs.ErrInvalidArgument`.
- `Descriptor{Device, Capabilities}` registered into an independent `Selector`. Duplicate device identities are rejected with `errs.ErrInvalidState`.
- `Selector.Select` resolves only the exact requested device. A missing device returns `errs.ErrUnsupportedBackend`; a missing capability returns `errs.ErrUnsupportedOperation`. It never falls back to CPU or another registered device.

Existing `compute.Registry` and tensor execution semantics are unchanged. This package selects device/capability metadata only; it does not execute kernels.

## Alternatives

1. **Extend `compute.Registry` with an “auto” backend.** Rejected: backend support is workload-specific and would conflate kernel dispatch with device selection.
2. **Use a string device name with a package-level default.** Rejected: untyped and implicit; it would allow silent CPU fallback and weak validation.
3. **Read a device from an environment variable.** Rejected: makes behavior host-dependent and untrusted environment input part of execution semantics.

## Consequences

- Callers must state the device explicitly, including CPU.
- Vendor packages can advertise descriptors later without changing core APIs.
- Capability requirements are checked before any adapter is obtained.
- P14-002 onward must define placement, transfer, discovery, dtype/operator matrix, fallback and timeout/error details; this ADR does not grant them.
- The exported surface is additive only. `gotorch.go`, `src/compute`, `src/tensor` and existing phase contracts remain unchanged.

## Security impact

- No vendor library is loaded, detected, or called by this package.
- Device IDs are length-bounded and reject whitespace/control characters, limiting ambiguous identities and log injection.
- No process-global mutable state is introduced, so one caller cannot change another caller's selection.

## Compatibility and migration

This is an additive package under `src/accelerator`. No existing import, symbol, wire format, file format or runtime behavior changes. Callers that want CPU behavior must now request `DeviceKindCPU` explicitly when using this new API; ordinary GoTorch execution paths are unaffected.

## Validation evidence

- `go test ./src/accelerator -count=1` covers validation, exact selection, missing-device and missing-capability errors, duplicate registration, deterministic ordering, and bounded concurrent registration/selection.
- `go test ./... -count=1` and `go vet ./...` pass with the branch's tracked packages.
- `go test ./src/accelerator -bench=. -benchmem -count=1` and cross-builds for Windows AMD64, Linux AMD64 and Linux ARM64 pass.
- `go test -race` is not available on this Windows host because CGo/`gcc` is absent; Linux CI remains the race verification source.
