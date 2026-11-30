# ADR-0005: Tensor Placement, Transfer Ownership, and Pure Go Fallback

- Status: Accepted
- Date: 2026-11-30

## Context

ADR-0004 defines explicit device and capability selection, but selection alone does not say where tensor bytes live, who owns them, or what happens when an accelerator cannot perform a transfer. Without those rules, adapters could silently move data, retain caller memory beyond a call, or substitute CPU execution without informing the caller.

P14-002 needs a contract-level answer that works with no accelerator present and does not change `src/tensor`, `src/storage`, `src/compute`, or the existing CPU-first execution path.

## Constraints

- Core builds and tests without CGo, vendor SDKs, or accelerator hardware.
- Descriptors carry metadata only: no pointers, tensor data, vendor handles, or I/O.
- Host placement names an explicit CPU device; device placement names an explicit non-CPU device.
- Caller-owned bytes stay owned by the caller. Adapter-owned device bytes are released through `Buffer.Close`.
- There is no inferred transfer direction and no automatic fallback.
- Vendor hardware probing, allocation limits, timeouts, and the full error taxonomy remain later P14 work.
- No existing public API may be changed; additions are scoped to `src/accelerator`.

## Decision

Add placement, ownership, and transfer contracts to `src/accelerator`:

- `PlacementKind` is `Host` or `Device`. `Placement` binds that location to an explicit `Device`.
- `Ownership` is `Caller` or `Adapter`. A host buffer must be caller-owned; a device buffer must be adapter-owned.
- `BufferDescriptor` records placement, ownership, and a non-negative byte count. It is comparable and contains no data pointer.
- `Buffer` is an optional adapter-owned handle with `Placement()`, `Bytes()`, and `Close()`.
- `TransferKind` is one of `HostToDevice`, `DeviceToHost`, or `DeviceToDevice`.
- `TransferRequest` names the direction, source descriptor, destination descriptor, and fallback policy. Source and destination byte counts must agree and match the declared direction.
- `Receipt` records the effective buffer, byte count, and whether fallback was used.
- `Transferer` is the adapter boundary. `ExecuteTransfer` validates the request before calling it and validates the receipt before returning it.
- All invalid inputs return sentinels wrapped with `errs.ErrInvalidArgument`. Duplicate or inconsistent state returns `errs.ErrInvalidState`. Unsupported device/capability or fallback returns `errs.ErrUnsupportedBackend` or `errs.ErrUnsupportedOperation`. Adapter errors are wrapped with `%w`.

### Pure Go fallback semantics

`FallbackNone` is the zero value and forbids fallback. `FallbackPureGo` must be requested explicitly. It is defined only for `HostToDevice`, because device bytes are not readable by the Pure Go reference path.

`PureGoFallbackReceipt` returns the unchanged caller-owned host descriptor with `FallbackUsed=true`. It copies no bytes, creates no device buffer, and must not be used as authority to run a device kernel. The caller must continue on the Pure Go reference path. `DeviceToHost` and `DeviceToDevice` requests with `FallbackPureGo` are rejected as invalid instead of returning a misleading receipt.

A receipt is accepted only when its byte count matches the request and its effective descriptor is exactly the requested destination, or exactly the source host descriptor for an explicitly permitted fallback. No silent CPU substitution exists.

## Alternatives

1. **Infer direction and fallback from buffer types.** Rejected: implicit behavior would hide transfer failures and make reproducibility depend on adapter state.
2. **Let adapters return arbitrary receipts.** Rejected: unchecked receipts could claim device placement for host bytes or hide fallback.
3. **Allow fallback for device-to-host transfers.** Rejected: if the device path failed, the Pure Go reference has no access to device-resident bytes; a success receipt would be false.
4. **Add device memory allocation to this task.** Rejected: it would couple metadata contracts to vendor resources and pull P14-005 allocation/timeout semantics forward.

## Consequences

- Callers must describe both ends of every transfer and accept fallback explicitly.
- Adapter implementations remain free to use vendor APIs internally, but core validation never depends on them.
- Tests can cover placement, ownership, direction, receipts, cancellation, and fallback with no hardware.
- P14-004 and P14-005 define operator coverage and bounded execution; P14-006 supplies hardware-free end-to-end contract tests before any accelerator capability is claimed.

## Security impact

- No caller pointer crosses the boundary; no adapter can retain host bytes through this contract.
- Receipt validation prevents an adapter from silently upgrading host bytes to device placement or hiding fallback use.
- Cancellation is checked before invoking an adapter; adapters must honor it at their own safe boundaries. Bounded allocation and timeout enforcement are defined in ADR-0008.
- Device IDs inherit the ADR-0004 length and character restrictions, limiting ambiguous identities and log injection.

## Compatibility and migration

This is an additive package API. `gotorch.go`, `src/compute`, `src/tensor`, `src/storage`, and all existing phase contracts are unchanged. No file format, wire format, or environment variable is introduced.

## Validation evidence

- `go test ./src/accelerator -count=1` covers placement/ownership validation, all three transfer directions, invalid fallback direction, receipt invariants, explicit fallback construction, adapter error wrapping, cancellation, and typed-nil rejection.
- `go test ./... -count=1` and `go vet ./...` pass with the branch's tracked packages.
- `go test ./src/accelerator -bench=. -benchmem -count=1` and cross-builds for Windows AMD64, Linux AMD64 and Linux ARM64 pass.
- `go test -race` remains a Linux CI responsibility on this Windows host because CGo/`gcc` is absent.
