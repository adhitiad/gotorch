# ADR-0013: Opt-in TPU/NPU adapter selection and reference path

- Status: Accepted
- Date: 2026-12-01

## Context

GoTorch requires optional TPU and NPU adapter paths that can be compiled without any vendor SDK or physical hardware. The adapters must provide discoverable device descriptors, bounded operator coverage declarations, and placement integration with the compiler graph IR. They must never probe hardware, load vendor SDKs, or execute kernels on physical devices.

## Constraints

- Core builds (`CGO_ENABLED=0`, no build tags) must compile and pass all tests without any TPU/NPU capability.
- Each TPU/NPU adapter is opt-in through its own build tag (`gotorch_tpu` for TPU, `gotorch_npu` for NPU) and an explicit `AdapterRegistration`.
- Device discovery never probes hardware; it returns only descriptors declared by the opt-in configuration.
- All memory is adapter-owned host byte buffers, not real device memory.
- All capabilities are declarative (`CoverageExperimental`); no kernel execution is claimed.
- TPU and NPU are treated as separate targets with separate build tags, registrations, and capability sets.

## Decision

TPU and NPU adapters follow the same reference pattern:

1. **Build tags**: `gotorch_tpu` for TPU, `gotorch_npu` for NPU. Each gate all code in its respective package (`src/tpu/`, `src/npu/`). Without the build tag, `NewTPUAdapter()`/`NewNPUAdapter()` returns `nil` and `Discover()` returns `ErrUnsupportedBackend`.

2. **Adapter provider**: Each package implements `accelerator.AdapterProvider` with a `Discover()` method that returns static `accelerator.AdapterDescriptor` values. These are declared, not discovered from live hardware.

3. **Adapter registration**: Each package exports a `TPURegistration()`/`NPURegistration()` function returning `accelerator.AdapterRegistration` with `Name`, `BuildTag`, `Kind` (`AdapterKindTPU`/`AdapterKindNPU`), `Targets`, `Provider`, `Capabilities`, and `Coverage`.

4. **Device identity**: `accelerator.Device{Kind: DeviceKindTPU/DeviceKindNPU, ID: "tpu:N"/"npu:N"}`; vendor-scoped, case-sensitive, validated by `Device.Validate()`.

5. **Capabilities**: `accelerator.AdapterCapabilities` bitmask declared in `Config.Capabilities`; validated before registration.

6. **Coverage matrix**: `accelerator.CoverageMatrix` declaring operator/dtype pairs at `CoverageExperimental` status only. No operator is claimed as `CoverageParityVerified`.

7. **Runtime version/driver version**: Declared as strings in each `AdapterDescriptor`; these are metadata, not proof of hardware presence.

8. **Coverage declaration**: Each adapter declares the operators/dtypes it *could* support at `CoverageExperimental` status. No operator is declared as executable on physical hardware.

## Alternatives

- **DirectML/Vulkan/ROCm**: Rejected for TPU/NPU scope; these are separate accelerator classes with different programming models.
- **Implicit device selection**: Rejected because it violates the explicit configuration principle; every TPU/NPU device must be named by the caller.
- **Automatic hardware probing**: Rejected because it violates the "no hidden network or hardware access" principle; discovery never probes hardware.
- **Single adapter for both TPU and NPU**: Rejected because TPU and NPU have different capability sets, device kinds, and build tags; separate packages keep concerns isolated.

## Consequences

- TPU and NPU adapters remain `experimental` until a physical device executes a kernel and passes differential parity against the Pure Go reference.
- All TPU/NPU code is behind its respective build tag; default builds have zero TPU/NPU dependency.
- Capability declarations (coverage matrix, precision policy) are metadata, not execution proof.
- The accelerator package's `AdapterRegistry` and `Discover()` provide the common discovery path; each adapter registers itself through its own registration function.

## Security impact

- No vendor SDK is loaded; no native library is searched for; no hardware is probed.
- All buffers are adapter-owned host byte buffers; no real device memory is allocated.
- Context cancellation is honored at safe boundaries in discovery.
- Resource budgets bound bytes, buffers, and operations per adapter registration.

## Compatibility and migration notes

- The `tpu` and `npu` packages are new and experimental; types and functions may change in prerelease minor releases.
- No existing caller is affected because both adapters are opt-in through build tags and explicit registration.
- When a physical TPU/NPU backend is added later, it must register through `accelerator.BackendRegistry` with its own build tag and discovery provider; the reference path remains available for testing.

## Validation evidence

- `go test ./src/tpu/... -count=1` — default build, discovery returns empty result, build tag disabled.
- `go test -tags gotorch_tpu ./src/tpu/... -count=1` — opt-in build, discovery returns declared devices, placement evidence tests pass.
- `go test ./src/npu/... -count=1` — default build, discovery returns empty result, build tag disabled.
- `go test -tags gotorch_npu ./src/npu/... -count=1` — opt-in build, discovery returns declared devices, placement evidence tests pass.
- `go test -race ./src/tpu/... ./src/npu/... -count=1` — concurrency-sensitive tests pass on Linux CI.
- Benchmarks: `go test -tags gotorch_tpu ./src/tpu -run '^$' -bench 'BenchmarkTPUAdapter' -benchtime 100ms -count 5 -benchmem` and equivalent for NPU.
