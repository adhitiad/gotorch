# ADR-0012: Opt-in GPU backend selection and reference path

- Status: Accepted
- Date: 2026-12-01

## Context

GoTorch requires an optional GPU backend that can be compiled without any vendor SDK or physical GPU. The backend must provide a discoverable device, bounded host-to-device and device-to-host transfer, and reference kernels that run on adapter-owned host byte buffers. It must never silently fall back to CPU execution, never probe hardware, and never load vendor libraries implicitly.

## Constraints

- Core builds (`CGO_ENABLED=0`, no build tags) must compile and pass all tests without any GPU capability.
- The GPU backend is opt-in through the `gotorch_gpu` build tag and an explicit `Config.Device`.
- Device discovery never probes hardware; it returns only descriptors declared by the opt-in configuration.
- All memory is adapter-owned host byte buffers, not real device memory.
- All kernels are scalar reference math on host buffers; no vendor kernel is executed.
- Unsupported dtypes, operations, shapes, or layouts fail explicitly with documented sentinels.
- Mixed precision is declarative only; unsupported compute dtypes fail with `errs.ErrUnsupportedDType`.

## Decision

The GPU backend targets CUDA-compatible device identity (`cuda:N`) as the first and only GPU backend, selected through explicit opt-in:

1. **Build tag**: `gotorch_gpu` gates all GPU package code. Without it, `buildTagEnabled` is `false` and discovery returns an empty result.
2. **Runtime configuration**: `gpu.Config.Enabled` must be `true` and `Config.Device.Kind` must be `accelerator.DeviceKindGPU` with an explicit `Device.ID` (for example `"cuda:0"`).
3. **Backend name**: `"gpu-reference"`; provenance label for discovery and classified errors.
4. **Device identity**: `accelerator.Device{Kind: DeviceKindGPU, ID: "cuda:0"}`; vendor-scoped, case-sensitive, validated by `Device.Validate()`.
5. **Capabilities**: `accelerator.Capabilities` declared in `Config.Capabilities`; validated before discovery.
6. **Transfer limits**: `TransferConfig.Limits` bounds bytes, buffers, and operations per transfer workflow.
7. **Timeout**: `TransferConfig.Timeout` bounds each transfer workflow; zero or negative is invalid.
8. **Fallback policy**: `accelerator.FallbackNone` by default; `FallbackPureGo` must be requested explicitly and copies no bytes.
9. **Precision policy**: `gpu.PrecisionPolicy` declares supported compute dtypes with numerical tolerances; undeclared dtypes fail explicitly.
10. **Kernel set**: `gpu.KernelSet` implements elementwise, reduction, and matmul reference kernels over adapter-owned device buffers.
11. **Compute backend**: `gpu.GPUBackend` implements `compute.Backend` with `Kind() = compute.BackendGPU`; `Supports()` rejects unsupported ops/dtypes/layouts/shapes explicitly.

CUDA (`cuda:N`) is selected as the first target because:
- It is the most widely available GPU runtime on Windows AMD64 and Linux AMD64 (GoTorch primary platforms).
- It has a stable C ABI (`cublas`, `cudaMalloc`, `cudaMemcpy`) that future vendor backends can mirror without changing the GoTorch contract.
- DirectML, ROCm, and Vulkan remain out of scope until the CUDA reference path passes parity and differential testing on physical hardware.

## Alternatives

- **DirectML**: Rejected for the first target because Windows-only scope would delay Linux support; can be added as a second backend after CUDA reference passes parity.
- **ROCm**: Rejected for the first target because Linux-only scope would delay Windows support; can be added as a second backend after CUDA reference passes parity.
- **Vulkan/SPIR-V**: Rejected because it introduces shader compilation complexity that is out of scope for the initial reference path.
- **Implicit device selection**: Rejected because it would violate the explicit configuration principle; every GPU device must be named by the caller.
- **Automatic hardware probing**: Rejected because it violates the "no hidden network or hardware access" principle; discovery never probes hardware.

## Consequences

- The GPU backend remains `experimental` until a physical GPU executes a kernel and passes differential parity against the Pure Go reference.
- All GPU code is behind the `gotorch_gpu` build tag; default builds have zero GPU dependency.
- `BackendGPU` (`BackendBLAS + 1`) is declared in `compute.BackendKind` only under `gotorch_gpu`; `maxBackendKind()` reflects this.
- Capability declarations (coverage matrix, precision policy) are metadata, not execution proof.
- Mixed precision requires a distinct master weights dtype; same-dtype mixed precision is rejected.

## Security impact

- No vendor SDK is loaded; no native library is searched for; no hardware is probed.
- All buffers are adapter-owned host byte buffers; no real device memory is allocated.
- Context cancellation is honored at safe boundaries in transfer and kernel execution.
- Resource budgets bound bytes, buffers, and operations per transfer workflow.

## Compatibility and migration notes

- The `gpu` package is new and experimental; types and functions may change in prerelease minor releases.
- No existing caller is affected because the GPU backend is opt-in through build tag and explicit configuration.
- When a physical GPU backend is added later, it must register through `accelerator.BackendRegistry` with its own build tag and discovery provider; the reference path remains available for testing.

## Validation evidence

- `go test ./src/gpu -count=1` — default build, discovery returns empty result, build tag disabled.
- `go test -tags gotorch_gpu ./src/gpu -count=1` — opt-in build, discovery returns declared device, kernel differential tests pass against Pure Go reference.
- `go test -race ./src/gpu -count=1` — concurrency-sensitive tests pass on Linux CI.
- `go test -tags gotorch_gpu -race ./src/gpu -count=1` — concurrency-sensitive opt-in build tests pass on Linux CI.
- Benchmarks: `go test -tags gotorch_gpu ./src/gpu -run '^$' -bench 'BenchmarkGPUTransferRoundTrip|BenchmarkGPUKernel' -benchtime 100ms -count 5 -benchmem`.
