# Optional GPU backend

> Status: Experimental · Import: `github.com/adhitiad/gotorch/src/gpu`

## Summary

The optional GPU backend provides an opt-in reference path for GPU tensors. It discovers an explicitly configured device, moves bounded tensor bytes between host and device, and applies a declared mixed precision policy. It does not probe hardware, load a vendor runtime, allocate device memory, or execute kernels.

## Opt-in contract

Both switches are required:

1. Compile with the `gotorch_gpu` build tag.
2. Set an enabled runtime configuration and name an explicit GPU device identifier.

A default build has the build tag disabled, and discovery returns an empty result. An enabled configuration without the build tag also returns an empty result. There is no environment variable switch, no automatic hardware scan, no implicit device, and no silent CPU fallback.

## Discovery, selection and transfer

| API | Contract |
|---|---|
| `gpu.BuildTag` | `gotorch_gpu`; validated through the accelerator contract. |
| `gpu.BackendName` | `gpu-reference`; provenance label for discovery and classified errors. |
| `gpu.HostDevice` | Explicit host identity for caller-owned host buffers. |
| `Discover(ctx, config)` | Returns one descriptor only when the tag and the configuration both opt in. An empty result is valid. |
| `NewSelector(ctx, config)` | Registers discovered descriptors into a fresh selector. |
| `Select(ctx, config, request)` | Resolves one exact device and requirement set; never chooses another device. |
| `NewTransferer(ctx, config)` | Requires a successful discovery pass before creating an instance-local budget. |
| `Transferer.ToDevice(ctx, source)` | Serializes a caller-owned tensor into a bounded adapter-owned device buffer. |
| `Transferer.ToHost(ctx, buffer)` | Copies a device buffer into a newly owned caller tensor; the source buffer stays owned by its caller. |
| `DeviceTensor.Close` | Releases the buffer reservation and drops reference bytes; idempotent. |
| `Transferer.Usage` | Snapshot of instance-local resource usage. |

`FallbackPureGo` must be requested explicitly. In that case device staging copies no bytes and callers must stay on the Pure Go path.

## Mixed precision policy and tolerance

The mixed precision policy is declarative and hardware-free:

- `gpu.NewPrecisionPolicy` returns a policy without supported compute dtypes and with mixed precision disabled.
- `gpu.PrecisionPolicy.AllowMixedPrecision` enables or disables mixed precision.
- `gpu.PrecisionPolicy.Declare` adds one supported compute dtype with its numerical tolerance.
- `gpu.PrecisionPolicy.Resolve` returns a `gpu.PrecisionDecision` for one compute dtype, or fails with `errs.ErrUnsupportedDType` when no entry is declared.

When mixed precision is enabled, a declared compute dtype must use a distinct floating-point or complex master weights dtype; otherwise the policy rejects the combination with `errs.ErrInvalidArgument`. Tolerances must be valid before a compute dtype is declared.

Unsupported GPU compute dtypes therefore fail explicitly instead of silently falling back to another backend.

## Physical backend contract stubs

Kontrak backend fisik opt-in disediakan sebagai package terpisah; semuanya **contract stub** (bukan eksekusi hardware fisik, tidak memuat vendor SDK/runtime):

| Package | Build tag | Catatan |
|---|---|---|
| `src/gpu/cuda` | `gotorch_cuda` | CUDA/NVIDIA. Tidak cocok untuk host AMD lokal; butuh NVIDIA driver/SDK/toolchain yang sesuai. |
| `src/gpu/directml` | `gotorch_directml` | DirectML, kandidat Windows/AMD-friendly. Perlu konfirmasi integrasi toolchain (purego/CGo/binding), lisensi/runtime, dan strategi Linux/ARM64. |
| `src/gpu/vulkan` | `gotorch_vulkan` | Vulkan compute lintas vendor/OS. Perlu evaluasi loader/driver/toolchain dan beban maintenance. |
| `src/gpu/opencl` | `gotorch_opencl` | OpenCL lintas vendor. Portabilitas bergantung ICD/driver; perlu evaluasi runtime dan dukungan platform. `RuntimeDetected()`/`ProbeGPUDevices()` melakukan probing nyata via OpenCL.dll pada Windows (stub kosong di non-Windows); ini bukti discovery runtime, bukan bukti eksekusi kernel fisik. |

`Discover` pada package contract stub ini hanya mengembalikan deklarasi descriptor saat build tag dan config aktif; `Available()` saat ini `false` (belum ada eksekusi kernel fisik).

## Runtime contract (progres, bukan bukti hardware)

`src/gpu/runtime.go` (build default) mendefinisikan kontrak untuk integrasi runtime fisik/vendor: `Runtime` (`Discover/Capabilities/Allocate/Free/CopyH2D/CopyD2H/NewStream/NewEvent/Synchronize/LaunchElementwise/LaunchReduce/LaunchMatMul/Close`), `DeviceBuffer`, `Stream`, `Event`. `src/gpu/runtime_backend.go` (`-tags gotorch_gpu`) mengadaptasi `Runtime` ke `compute.Backend` untuk op prioritas elementwise/reduction/matmul.

Ini adalah kontrak/wiring; tes `runtime_contract_test.go` memakai fake in-memory runtime dan **bukan bukti eksekusi GPU fisik**. Harness hardware-gated: `runtime_hardware_test.go` (skip kecuali `GOTORCH_GPU_HARDWARE=1` dan runtime nyata terdaftar).

## Coverage and unsupported operations

- No physical GPU kernel is executed by this reference path; the reference kernel set runs scalar math on adapter-owned host byte buffers. Capability declarations are metadata, not execution proof.
- Unsupported operations fail explicitly through the documented error sentinels.
- Mixed precision and parity evidence are published together with the declared tolerance policy; an undeclared dtype is not treated as implicitly supported.

## Platform support

| Platform | GPU backend status |
|---|---|
| Windows AMD64 | Opt-in reference backend declared; native build and tests on the primary target. |
| Linux AMD64 | Opt-in reference backend declared; native build and tests on the compatibility target. |
| Linux ARM64 | Opt-in reference backend declared; cross build checked, native ARM64 tests when a runner exists. |

Physical device support, runtime versions and hardware availability are deployment concerns; the framework contract remains opt-in.

## Benchmark evidence

The bounded transfer loop and the reference kernels are measured with the opt-in build:

```bash
go test -tags gotorch_gpu ./src/gpu -run '^$' -bench 'BenchmarkGPUTransferRoundTrip|BenchmarkGPUKernel' -benchtime 100ms -count 5 -benchmem
```

Recorded host: Windows 10, Go 1.27.4, AMD64, `GOAMD64=v1`, `CGO_ENABLED=0`. Median of five samples: about 3.4 microseconds per transfer round trip, about 27 microseconds for a 1,024-element `float32` add and about 512 microseconds for a 32 × 32 `float32` matmul. These numbers describe byte copies and scalar reference math on the host CPU, not physical device throughput. Full parity and benchmark tables are in [accelerator parity and benchmark evidence](ACCELERATOR_EVIDENCE.md).

See [performance baselines](PERFORMANCE_BASELINES.md) for CPU kernel baseline measurements.

## Verification

```bash
go test ./src/gpu -count=1
go test -tags gotorch_gpu ./src/gpu -count=1
```

Both modes run the machine gate from `TestMain`.

## See also

- [Mixed precision and tolerance policy decision record](../adr/0011-opt-in-gpu-mixed-precision-and-tolerance-policy.md)
- [Accelerator parity and benchmark evidence](ACCELERATOR_EVIDENCE.md)
- [Known limitations](KNOWN_LIMITATIONS.md)
- [Platform support](PLATFORMS.md)
- [Performance baselines](PERFORMANCE_BASELINES.md)
