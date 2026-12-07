# Accelerator parity and benchmark evidence

> Status: Experimental · Verified on the Windows AMD64 reference host

This page records reproducible evidence for every optional accelerator path the framework declares. It states what is measured, what is not measured, and how to rerun each check. The Pure Go CPU implementation remains the correctness reference.

## Declared backends and evidence scope

| Backend | Build tag | What executes | Evidence recorded here |
|---|---|---|---|
| GPU reference path | `gotorch_gpu` | Reference kernels over adapter-owned host byte buffers | Differential parity against the Pure Go CPU backend, plus kernel and transfer benchmarks |
| TPU adapter | `gotorch_tpu` | No kernels; discovery, coverage declaration and compiler placement only | Contract parity, placement parity and control-plane benchmarks |
| NPU adapter | `gotorch_npu` | No kernels; discovery, coverage declaration and compiler placement only | Contract parity, placement parity and control-plane benchmarks |

The following claims are **not** made and are not implied by this evidence:

- No physical GPU, TPU or NPU execution is measured.
- No vendor runtime, driver or SDK is loaded, probed or required for the reference/contract paths above (except the OpenCL Windows probe noted below, which is probing only).
- No hardware numerical parity or hardware throughput is claimed.
- Declared capability bits are metadata; they do not prove an operator implementation.
- TPU and NPU coverage entries remain at `experimental`; nothing on those paths is marked `parity-verified`.

## Runtime diagnostics: detected/probed vs executable hardware backend

Runtime diagnostics must distinguish these states:

- **detected/probed**: a vendor/runtime library or device was observed by a probe (for example OpenCL DLL/platform/device enumeration). This proves visibility only. It does **not** prove GoTorch can allocate device memory, transfer buffers, create queues/streams, compile/load kernels, or execute kernels on that device.
- **executable hardware backend**: a GoTorch backend has a real runtime path that can allocate, transfer, synchronize, and execute supported kernels on physical hardware, with tests/benchmarks on that hardware.

Current OpenCL status (`src/gpu/opencl`): Windows probe can detect AMD OpenCL devices (local evidence: `gfx90c`), and `DiscoverProbed` maps them to `accelerator.Descriptor` with empty capabilities. `Diagnose()` reports `detected_probed` when a runtime/device is found and never reports `executable_hardware_backend` until a real execution path exists. `Available()` remains false for execution.

## GPU parity method

The GPU reference kernels are differentially tested against `compute.ReferenceCPUBackend`. Fixtures are deterministic and independent of the host: values are generated from a fixed integer sequence divided by 100, so no random seed or wall-clock input affects the result. Absolute and relative tolerances follow the declared operation policy.

```bash
go test -tags gotorch_gpu ./src/gpu -run TestGPUKernelParityEvidence -v -count=1
```

Measured on the reference host:

| Operation | Dtype | Elements | Tolerance (abs / rel) | Max abs error | Max rel error |
|---|---|---:|---|---:|---:|
| add | float32 | 1024 | `1e-5` / `1e-5` | 0 | 0 |
| mul | float32 | 1024 | `1e-5` / `1e-5` | 0 | 0 |
| relu | float32 | 1024 | `1e-6` / `1e-5` | 0 | 0 |
| sum | float32 | 4096 | `2e-5` / `2e-5` | 0 | 0 |
| matmul | float32 | 16 × 16 | `5e-5` / `5e-5` | 0 | 0 |
| matmul | float64 | 16 × 16 | `1e-10` / `1e-9` | 0 | 0 |

The reference kernel set reproduces the host reference math bit-for-bit for these fixtures. That is a statement about the reference path, not about a physical device.

The wider differential suite covers additional elementwise operations (`sub`, `div`, `neg`, `exp`, `log`), reductions (`sum`, `mean`) and matmul shapes:

```bash
go test -tags gotorch_gpu ./src/gpu -run 'TestGPUKernel.*Differential' -v -count=1
```

## TPU and NPU parity method

The TPU and NPU adapters do not execute operators, so numerical parity is not measurable and is not claimed. Their evidence covers contract and placement parity:

| Check | What it proves | Test |
|---|---|---|
| Discovery contract | One explicit registration yields exactly the declared reference devices, runtime versions and driver versions | `TestTPUAdapterDiscoveryEvidence`, `TestNPUAdapterDiscoveryEvidence` |
| Coverage contract | Every declared operator/dtype pair resolves at `experimental` or better with a valid tolerance | `TestTPUAdapterParityCoverage`, `TestNPUAdapterParityCoverage` |
| Placement | A declared pair maps to the adapter when a device exists; an undeclared dtype falls back to the Pure Go CPU backend | `TestTPUAdapterPlacementEvidence`, `TestNPUAdapterPlacementEvidence` |
| Capability bits | Adapter capability flags occupy distinct bits and do not alias each other | `TestAdapterCapabilityBitsAreDistinct` |
| Bounded operation | Allocation limits, cancellation, timeout and classified errors behave as declared | `TestTPUAdapterBoundedAllocation`, `TestNPUAdapterBoundedAllocation`, `TestTPUAdapterCancellationAndTimeout`, `TestNPUAdapterCancellationAndTimeout` |

```bash
go test -tags gotorch_tpu ./src/tpu -run 'TestTPUAdapter' -v -count=1
go test -tags gotorch_npu ./src/npu -run 'TestNPUAdapter' -v -count=1
```

All of these tests run without hardware. The `gpu`, `tpu` and `npu` packages enforce `machine.Check()` through `TestMain` before any test executes.

## Benchmark method

Host metadata for the recorded run:

| Field | Value |
|---|---|
| OS | Microsoft Windows 10.0.28000 |
| Go | go1.27.4 windows/amd64 |
| CPU | AMD Ryzen 5 5600G with Radeon Graphics |
| Logical processors | 12 |
| `GOAMD64` | `v1` |
| `GOEXPERIMENT` | unset |
| `CGO_ENABLED` | `0` |
| Sampling | GPU: `100ms` per case, 5 samples · TPU/NPU: `200ms` per case, 5 samples |

Every value is the median of five samples. Fixtures are built before the timer starts; buffers are reused across iterations so allocation figures describe the operation, not setup.

```bash
go test -tags gotorch_gpu ./src/gpu -run '^$' -bench 'BenchmarkGPUTransferRoundTrip|BenchmarkGPUKernel' -benchtime 100ms -count 5 -benchmem
go test -tags gotorch_tpu ./src/tpu -run '^$' -bench 'BenchmarkTPUAdapter' -benchtime 200ms -count 5 -benchmem
go test -tags gotorch_npu ./src/npu -run '^$' -bench 'BenchmarkNPUAdapter' -benchtime 200ms -count 5 -benchmem
```

### GPU reference path

| Benchmark | ns/op | B/op | allocs/op |
|---|---:|---:|---:|
| `BenchmarkGPUTransferRoundTrip` | 3,446 | 1,856 | 46 |
| `BenchmarkGPUKernelElementwiseAdd/float32/n=1024` | 27,357 | 8,192 | 2 |
| `BenchmarkGPUKernelElementwiseAdd/float32/n=16384` | 455,965 | 131,072 | 2 |
| `BenchmarkGPUKernelReduceSum/float32/n=1024` | 8,151 | 4,096 | 1 |
| `BenchmarkGPUKernelReduceSum/float32/n=16384` | 140,209 | 65,536 | 1 |
| `BenchmarkGPUKernelMatMul/float32/n=8` | 8,135 | 560 | 5 |
| `BenchmarkGPUKernelMatMul/float32/n=16` | 62,609 | 2,096 | 5 |
| `BenchmarkGPUKernelMatMul/float32/n=32` | 511,766 | 8,240 | 5 |

These numbers describe byte copies and scalar reference math on the host CPU. They are not GPU throughput and must not be compared with a vendor runtime.

### TPU and NPU control plane

| Backend | Benchmark | ns/op | B/op | allocs/op |
|---|---|---:|---:|---:|
| TPU | `BenchmarkTPUAdapterDiscover` | 63.12 | 160 | 1 |
| TPU | `BenchmarkTPUAdapterRegistration` | 800.8 | 1,144 | 8 |
| TPU | `BenchmarkTPUAdapterCoverageLookup` | 31.22 | 0 | 0 |
| TPU | `BenchmarkTPUAdapterRegistryDiscover` | 449.8 | 480 | 4 |
| NPU | `BenchmarkNPUAdapterDiscover` | 65.06 | 160 | 1 |
| NPU | `BenchmarkNPUAdapterRegistration` | 853.0 | 1,144 | 8 |
| NPU | `BenchmarkNPUAdapterCoverageLookup` | 30.88 | 0 | 0 |
| NPU | `BenchmarkNPUAdapterRegistryDiscover` | 507.0 | 480 | 4 |

These benchmarks measure descriptor construction, registration validation, coverage lookup and registry discovery. They do not measure hardware discovery, driver calls or inference latency.

## Hardware-free verification matrix

The reference adapters and GPU path are verified with no accelerator SDK installed. The module graph contains no vendor accelerator dependency, and every check below runs with `CGO_ENABLED=0`.

| Check | Command | Result |
|---|---|---|
| Default test suite | `go test ./... -count=1` | Pass on Windows AMD64 |
| GPU contract and kernels | `go test -tags gotorch_gpu ./src/gpu -count=1` | Pass |
| TPU contract and placement | `go test -tags gotorch_tpu ./src/tpu -count=1` | Pass |
| NPU contract and placement | `go test -tags gotorch_npu ./src/npu -count=1` | Pass |
| All tags together | `go test -tags 'gotorch_gpu gotorch_tpu gotorch_npu' ./src/gpu ./src/tpu ./src/npu -count=1` | Pass |
| Vet | `go vet ./...` | Clean |
| Cross-build | Windows AMD64, Linux AMD64 and Linux ARM64, with no tag, each adapter tag and all tags together | Pass |

Native Linux AMD64 and Linux ARM64 test execution is produced by the repository CI matrix, which runs `go test ./...`, `go vet ./...` and, on Linux runners, `go test -race ./...` on native runners. The hardware-free accelerator job runs the tagged adapter tests on all three runners. Cross-builds verify compilation only and are not reported as native test results.

### Verification run

Recorded on 2026-12-01 on the reference host, with no accelerator SDK or accelerator environment variable present:

| Check | Observed |
|---|---|
| `go test ./... -count=1` | exit 0 · 36 packages with tests passed · 5 packages have no test files · 0 failures |
| Tagged tests, each backend and all together | exit 0 for `gotorch_gpu`, `gotorch_tpu`, `gotorch_npu` and the combined tag set |
| `go vet ./...` and tagged vet | exit 0 |
| Cross-build, 15 combinations | 15/15 pass: Windows AMD64, Linux AMD64 and Linux ARM64 × no tag, each adapter tag and all tags together |
| Module graph | `github.com/adhitiad/gotorch`, `github.com/ebitengine/purego` and `golang.org/x/sys` only; 0 accelerator SDK modules |
| Cgo | 0 packages with cgo files |
| SDK presence | 0 `CUDA*`/`TPU*`/`NPU*`/`OPENVINO*`/`ONNXRUNTIME*` environment variables; 0 of the checked CUDA, OpenVINO and Cloud TPU SDK directories |

Not run on this host: `go test -race ./...` and native Linux test execution. The host has `CGO_ENABLED=0` and no C toolchain, so race builds are unavailable; the Linux CI matrix is the authority for those runs. Cross-builds check compilation only.

Without the GPU tag, `gpu.Discover` returns an empty result. Without the TPU or NPU tag, `NewTPUAdapter` and `NewNPUAdapter` return `nil` and their registrations are empty. With a tag present but no SDK installed, the TPU and NPU adapters return their static reference descriptors rather than an error.

## Reproducibility limits

- Medians vary with host load and CPU frequency; compare results only on the same host, Go version and thread configuration.
- The GPU reference path copies each operand buffer into a host slice once per call and then runs scalar math element by element, so its allocation counts describe the current reference implementation, not an optimized kernel.
- Static TPU and NPU descriptors are declarations. A future vendor adapter must replace them and publish its own parity evidence before any entry can move to `parity-verified`.
- This page records a single reference host. It is a reproducible method and a baseline, not a cross-framework comparison.

## See also

- [Optional GPU backend](GPU_BACKEND.md)
- [TPU adapter](TPU_ADAPTER.md)
- [NPU adapter](NPU_ADAPTER.md)
- [TPU support matrix](TPU_SUPPORT_MATRIX.md)
- [NPU support matrix](NPU_SUPPORT_MATRIX.md)
- [Testing and benchmarks](TESTING_BENCHMARKS.md)
- [Performance baselines](PERFORMANCE_BASELINES.md)
- [Platform support](PLATFORMS.md)
