# Accelerator Device, Placement and Transfer API

## Status

`src/accelerator` implements the P14-001 device/capability contract, the P14-002 placement/transfer contract, the P14-003 backend registration/discovery contract, the P14-004 coverage/parity contract, the P14-005 resource/timeout/error contract, the P14-006 hardware-free contract tests, and the P14-007 contract-only parity fixture. It does **not** allocate memory, move real tensor bytes, probe hardware, load a vendor SDK, or execute kernels.

The CPU-first compute path is unchanged. Ordinary GoTorch code does not need this package.

## Explicit selection rule

A device is never inferred. There is no `Auto` kind, no environment default, no global selector, and no silent fallback to CPU. Callers supply a `Device` in every selection `Request`; requesting CPU is an explicit choice like any other device.

## Device and capability types

| Type | Contract |
|---|---|
| `DeviceKind` | `CPU`, `GPU`, `TPU`, `NPU`; vendor-neutral intent, not presence. |
| `Device` | `Kind` plus a vendor-scoped `ID` such as `cpu:0` or `cuda:0`. IDs are case-sensitive, at most 64 bytes, and contain no whitespace or control characters. |
| `Capability` | One declared hardware property, for example `CapabilityFP16` or `CapabilityTensorCore`. |
| `Capabilities` | Validated bit set built with `NewCapabilities` or by OR-ing declared flags. Zero means no additional requirement. |
| `Request` | `Device` plus required `Capabilities`. Both are validated; an empty device is invalid. |
| `Descriptor` | `Device` plus the capabilities it advertises. Contains no vendor handle. |
| `Selector` | Independent, concurrency-safe registry. The zero value is usable. Duplicate device identities are rejected. |

`Selector.Select` returns the exact device descriptor when the requested capabilities are present. A missing device returns `errs.ErrUnsupportedBackend`; a missing capability returns `errs.ErrUnsupportedOperation`. It never chooses another device.

## Placement and ownership

| Type | Contract |
|---|---|
| `PlacementKind` | `Host` or `Device`. It describes location, not a completed transfer. |
| `Placement` | `Kind` plus an explicit `Device`. Host requires a CPU device; device placement forbids CPU. |
| `Ownership` | `Caller` or `Adapter`. |
| `BufferDescriptor` | `Placement`, `Ownership`, and a non-negative byte count. No pointer or tensor data is stored. |
| `Buffer` | Optional adapter-owned handle with `Placement()`, `Bytes()`, and `Close()`. |

Invariants:

- Host bytes are caller-owned.
- Device bytes are adapter-owned and are released through `Buffer.Close`.
- Caller-owned host bytes are never retained after `Transfer` returns.
- A successful selection does not imply placement, allocation, or execution.

## Transfer semantics

| Type | Contract |
|---|---|
| `TransferKind` | `HostToDevice`, `DeviceToHost`, or `DeviceToDevice`. Direction is explicit. |
| `Fallback` | `FallbackNone` (zero value, forbids fallback) or `FallbackPureGo` (must be requested). |
| `TransferRequest` | Direction, source descriptor, destination descriptor, and fallback policy. Byte counts must agree and match the direction. |
| `Receipt` | Effective buffer, byte count, and `FallbackUsed`. |
| `Transferer` | Adapter boundary with `Transfer(context.Context, TransferRequest) (Receipt, error)`. |
| `ExecuteTransfer` | Validates the request before invoking the adapter, then validates the receipt. |
| `PureGoFallbackReceipt` | Builds the metadata receipt for an explicitly permitted host-to-device fallback. |

Accepted directions:

| Direction | Source | Destination |
|---|---|---|
| `HostToDevice` | host / caller | device / adapter |
| `DeviceToHost` | device / adapter | host / caller |
| `DeviceToDevice` | device / adapter | device / adapter |

A non-fallback receipt must match the requested destination exactly, including device ID, ownership, and byte count. `ExecuteTransfer` checks `ctx.Err()` before invoking the adapter; adapters must honor cancellation at their own safe boundaries. Adapter errors are wrapped so `errors.Is` remains usable.

## Pure Go fallback

`FallbackPureGo` is defined only for `HostToDevice`. Device-to-host and device-to-device fallback are rejected as invalid requests because the Pure Go reference path cannot read device-resident bytes.

`PureGoFallbackReceipt` returns the unchanged caller-owned host descriptor with `FallbackUsed=true`. It copies no bytes, creates no device buffer, and must not be treated as authority to run a device kernel. The caller continues on the Pure Go reference path. If fallback was not requested, the helper returns `errs.ErrUnsupportedOperation`; adapters should report unavailable accelerators rather than substituting CPU work.

## Backend registration and discovery

| Type | Contract |
|---|---|
| `BuildTag` | Validated compile-time opt-in name with the mandatory `gotorch_` prefix, for example `gotorch_cuda`. |
| `Provider` | `Discover(context.Context) ([]Descriptor, error)`, implemented outside core. Vendor probing belongs here. |
| `BackendRegistration` | Name, build tag, one non-CPU `DeviceKind`, supported `platform.Target` values, and provider. No vendor handle. |
| `BackendRegistry` | Independent, bounded, concurrency-safe registry. The zero value is usable; there is no global registry or `init()` side effect. |
| `DiscoveryOptions` | Explicit runtime target plus build-tag allowlist. `CurrentDiscoveryOptions` fills the target from `platform.Current()`. |
| `DiscoveryResult` | Runtime target and per-backend descriptors. It never changes a `Selector` or selects a device. |

`Discover` filters registrations by exact allowed build tag and exact runtime target. Backends that were not compiled in or not allowed are absent from the result; an empty result is valid. Providers are called without the registry lock. Returned descriptors must be valid, match the registered device kind, and have unique identities. Limits are 64 registrations, 256 devices per backend, and 512 devices per discovery pass.

Runtime detection here is target-level (`GOOS`/`GOARCH`) via `src/platform`. Hardware detection stays inside opt-in provider packages. Discovery is not selection: callers must explicitly register returned descriptors with `Selector` before `Select` can find them.

An adapter lives outside core and is compiled only with its tag:

```go
//go:build gotorch_cuda

package cudabackend

import (
	"context"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/platform"
)

type provider struct{}

func (*provider) Discover(context.Context) ([]accelerator.Descriptor, error) {
	return nil, nil // vendor probing belongs here, never in core
}

func Register(registry *accelerator.BackendRegistry) error {
	return registry.Register(accelerator.BackendRegistration{
		Name:     "cuda",
		BuildTag: "gotorch_cuda",
		Kind:     accelerator.DeviceKindGPU,
		Targets:  []platform.Target{platform.Current()},
		Provider: &provider{},
	})
}
```

Core never imports this package. The caller opts in by passing `gotorch_cuda` in `DiscoveryOptions.AllowedBuildTags`.

## Coverage matrix and numerical parity

| Type | Contract |
|---|---|
| `Operator` | Bounded token matching `compute.KernelSpec.Operation`, for example `matmul`. |
| `Tolerance` | `Absolute`, `Relative`, and `ULPs` bounds around the Pure Go reference; zero means exact. |
| `CoverageStatus` | `Unsupported`, `Reference`, `Experimental`, `ParityVerified`. |
| `CoverageEntry` | One `Operator`/`DType` pair with status and tolerance. Integer/bool dtypes require exact tolerance. |
| `CoverageMatrix` | Independent, concurrency-safe declaration store. Duplicate keys rejected; `Entries()` sorted; limit 4096. |
| `CoverageEntryKey` | `{Operator, DType}` lookup key. |

`Tolerance.Accepts(actual, reference)` implements the single parity comparison: NaN matches only NaN, infinities must share sign, complex values are compared component-wise. Bounds are capped at `Absolute <= 1e12`, `Relative <= 1.0`, `ULPs <= 4096`. A `ParityVerified` entry is a backend declaration that requires P14-006 contract-test evidence; no such accelerator entry is published yet. The sole published `parity-verified` row is the P14-007 contract fixture (`contract-parity`, `Float64`), which proves the matrix and tolerance contract only. See [Accelerator Coverage Matrix](ACCELERATOR_COVERAGE.md).

## Resource limits, timeouts and errors

| Type | Contract |
|---|---|
| `ResourceLimits` | Positive, capped `MaxBytes` (64 GiB), `MaxBuffers` (4096), `MaxOperations` (4096). |
| `ResourceRequest` / `ResourceUsage` | Non-negative, bounded accounting values. Zero request is valid for metadata-only work. |
| `Budget` | Instance-local, mutex-guarded `Reserve`/`Release`. Overflow checked before mutation; `ErrAllocationLimit` on rejection. |
| `ErrorClass` | Stable taxonomy: `InvalidArgument`, `UnsupportedBackend`, `UnsupportedOperation`, `ResourceExhausted`, `Canceled`, `Timeout`, `ProviderFailure`, `ParityMismatch`, `InvalidState`, `Unknown`. |
| `OperationError` | Classified error with backend, device, operation, and wrapped cause; supports `errors.Is` and `errors.As`. |
| `OperationPolicy` | Mandatory resource limits and `0 < Timeout <= 15 minutes`. |
| `BeginOperation` | Validates policy, checks `ctx.Err()`, returns a bounded context and cancel function. |

`Classify(err)` reads an `OperationError` with `errors.As`, then matches class sentinels with `errors.Is`. No error-string parsing is needed.

| Condition | Sentinel / class |
|---|---|
| Invalid device, capability, placement, ownership, transfer, operator, tolerance, registration, policy, or options | `errs.ErrInvalidArgument` |
| Exact device not registered | `errs.ErrUnsupportedBackend` |
| Required capability missing, or fallback not supported/permitted | `errs.ErrUnsupportedOperation` |
| Budget exceeded or accounting overflow | `ErrAllocationLimit` (class `ResourceExhausted`) |
| Context canceled | `context.Canceled` |
| Operation timeout | `context.DeadlineExceeded` |
| Adapter failure | `ErrProviderFailure` |
| Parity outside declared tolerance | `ErrParityMismatch` |
| Duplicate registration, invalid provider output, over-release, or invalid state | `errs.ErrInvalidState` |

All errors wrap the sentinel. Invalid user input never panics. Callers must supply explicit limits and timeout; zero values are rejected rather than treated as unbounded.

## Selection example

```go
package main

import (
	"errors"
	"fmt"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/errs"
)

func main() {
	selector := accelerator.NewSelector()
	device := accelerator.Device{Kind: accelerator.DeviceKindGPU, ID: "cuda:0"}
	required, err := accelerator.NewCapabilities(accelerator.CapabilityFP16)
	if err != nil {
		panic(err)
	}
	if err := selector.Register(accelerator.Descriptor{
		Device:       device,
		Capabilities: required,
	}); err != nil {
		panic(err)
	}

	got, err := selector.Select(accelerator.Request{Device: device, Required: required})
	if err != nil {
		fmt.Println(errors.Is(err, errs.ErrUnsupportedBackend))
		return
	}
	fmt.Println(got.Device)
}
```

## Fallback receipt example

```go
request := accelerator.TransferRequest{
	Kind: accelerator.HostToDevice,
	Source: accelerator.BufferDescriptor{
		Placement: accelerator.Placement{
			Device: accelerator.Device{Kind: accelerator.DeviceKindCPU, ID: "cpu:0"},
			Kind:   accelerator.PlacementHost,
		},
		Ownership: accelerator.OwnershipCaller,
		Bytes:     4096,
	},
	Destination: accelerator.BufferDescriptor{
		Placement: accelerator.Placement{
			Device: accelerator.Device{Kind: accelerator.DeviceKindGPU, ID: "cuda:0"},
			Kind:   accelerator.PlacementDevice,
		},
		Ownership: accelerator.OwnershipAdapter,
		Bytes:     4096,
	},
	Fallback: accelerator.FallbackPureGo,
}

receipt, err := accelerator.PureGoFallbackReceipt(request)
if err != nil {
	return err
}
fmt.Println(receipt.Effective.Placement, receipt.FallbackUsed)
```

## Scope boundary

Selection, placement, transfer, discovery, coverage, and resource accounting are metadata contracts. They do not prove that bytes were copied, that a device buffer exists, that hardware was probed by core, that a kernel exists, or that numerical output matches the Pure Go reference. Those guarantees belong to the adapter; core contract tests cover the metadata path and the P14-007 parity fixture only.

See [ADR-0004](adr/0004-explicit-accelerator-device-selection.md), [ADR-0005](adr/0005-tensor-placement-transfer-and-pure-go-fallback.md), [ADR-0006](adr/0006-opt-in-accelerator-backend-registration-and-discovery.md), [ADR-0007](adr/0007-accelerator-coverage-matrix-and-numerical-parity.md), and [ADR-0008](adr/0008-accelerator-bounded-resources-timeouts-and-error-taxonomy.md) for the decisions and rationale.
