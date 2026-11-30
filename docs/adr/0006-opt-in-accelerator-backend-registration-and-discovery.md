# ADR-0006: Opt-In Accelerator Backend Registration and Runtime Discovery

- Status: Accepted
- Date: 2026-11-30

## Context

ADR-0004 and ADR-0005 define explicit device selection and validated placement/transfer metadata, but they do not define how an optional vendor backend becomes known to a program. The core module must not import vendor SDKs, and ADR-0004 forbids a process-global mutable device registry.

Vendor packages need a stable registration boundary and callers need a deterministic way to ask which devices are available for the current runtime target. Hardware probing must remain inside opt-in packages so core builds stay portable and auditable.

## Constraints

- No CGo, vendor SDK, vendor header, or vendor package in the core module.
- No `init()` side effect, package-level registry, or environment-variable enable switch.
- No automatic device selection; a discovery result is metadata that a caller may explicitly register with `Selector`.
- Build tags are compile-time opt-ins that the core cannot evaluate; they are represented as validated metadata.
- Runtime detection is target-level (`GOOS`/`GOARCH`) through `src/platform`, not hardware capability probing.
- Registrations and discovery results are bounded; provider calls run without holding the registry lock.
- No existing public API changes; additions are scoped to `src/accelerator`.

## Decision

Add backend registration and discovery contracts to `src/accelerator`:

- `BuildTag` is a validated token with the mandatory `gotorch_` prefix, for example `gotorch_cuda` or `gotorch_vulkan`. It is metadata naming the compile-time opt-in; the core never parses or evaluates build files.
- `Provider` has one method, `Discover(context.Context) ([]Descriptor, error)`. It is implemented by opt-in packages outside the core module and may perform vendor-specific hardware probing internally.
- `BackendRegistration` contains a name, build tag, one non-CPU `DeviceKind`, supported `platform.Target` values, and the provider. It holds no vendor handle. All fields are validated before registration.
- `BackendRegistry` is an independent, bounded, concurrency-safe collection. The zero value is usable. Duplicate names and more than 64 registrations are rejected with `errs.ErrInvalidState`.
- `DiscoveryOptions` requires an explicit `platform.Target` and a build-tag allowlist. `CurrentDiscoveryOptions` is an explicit convenience that fills the target from `platform.Current()` and copies the allowlist.
- `BackendRegistry.Discover` filters registrations by exact build-tag allowlist and exact runtime target, calls providers outside the registry lock, validates every returned descriptor, enforces the registered device kind, rejects duplicate device identities, and caps results at 256 devices per backend and 512 per discovery pass.
- `DiscoveryResult` reports the queried runtime target and per-backend device descriptors. It never mutates a `Selector` and never chooses a device.

A backend whose tag was not allowed or whose targets do not include the queried runtime is simply absent from the result. An empty result is a valid, explicit outcome meaning that no opted-in backend was compatible.

Invalid registrations, options, provider output, or context values return `errs.ErrInvalidArgument` or `errs.ErrInvalidState`. Provider errors are wrapped with `%w`; cancellation is checked before each provider call.

## Vendor adapter shape

An adapter lives outside core and is compiled only when its tag is supplied:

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
	// Vendor-specific probing happens here, never in src/accelerator.
	return nil, nil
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

Core does not import this package. A caller that compiled it opts in by passing `gotorch_cuda` in `DiscoveryOptions.AllowedBuildTags`.

## Alternatives

1. **Global `init()` registration from vendor packages.** Rejected: hidden side effects, nondeterministic ordering, and conflict with ADR-0004.
2. **Core files guarded by vendor build tags.** Rejected: makes vendor SDKs part of the core module source tree and weakens supply-chain review.
3. **Environment variable or automatic hardware scan.** Rejected: host-dependent behavior, untrusted input in execution semantics, and implicit backend choice.
4. **Discovery that populates `Selector` automatically.** Rejected: would turn metadata discovery into implicit device selection.

## Consequences

- Vendor authors get a small, typed registration contract and keep SDK code out of core.
- Callers explicitly permit tags and name a runtime target; reproducible tests can supply any supported target without hardware.
- Discovery is deterministic in registration order and safe under concurrent registration.
- Backend discovery is not proof that kernels run correctly; P14-004 and P14-005 define coverage and resource limits, while P14-006 supplies hardware-free end-to-end tests and P14-007 publishes only a contract fixture.

## Security impact

- No vendor library is loaded or called by core; only an explicitly registered provider is invoked.
- Build tags must use the `gotorch_` namespace and are compared exactly, preventing loose substring opt-ins.
- Bounded registrations and descriptor counts limit memory growth from untrusted providers.
- Provider calls occur outside locks, so a slow or blocked adapter cannot stall registry readers or writers.
- Cancellation is checked before provider invocation; bounded operation timeouts are defined in ADR-0008.

## Compatibility and migration

This is an additive package API. No existing import, symbol, wire format, file format, environment variable, or runtime behavior changes. Existing CPU execution paths are untouched.

## Validation evidence

- `go test ./src/accelerator -count=1` covers build-tag and registration validation, bounded registration, option validation, opt-in/runtime filtering, provider error wrapping, invalid provider output, cancellation, no implicit selector population, and concurrent registration/discovery.
- `go test ./... -count=1` and `go vet ./...` pass with the branch's tracked packages.
- `go test ./src/accelerator -bench=. -benchmem -count=1` and cross-builds for Windows AMD64, Linux AMD64 and Linux ARM64 pass.
- `go test -race` remains a Linux CI responsibility on this Windows host because CGo/`gcc` is absent.
