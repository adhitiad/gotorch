# Native CPU Kernel Definition and CPU Feature Separation

> Status: Implemented · Import: `github.com/adhitiad/gotorch/src/compute`

This document defines what "native CPU kernel" means for each supported GoTorch platform,
and declares the hard separation between CPU feature discovery and GPU/TPU/NPU capability
claims. It complements [CPU Compute Strategy](CPU_COMPUTE.md), which covers backend
hierarchy, build tags, dispatch, parallelism, portability, numerical behavior, and
benchmarks in full detail. Nothing here changes code; it documents existing contracts.

## 1. Definition of "native CPU kernel" per platform (T49.1 butir 1)

A **native CPU kernel** is a Go-compiled, architecture-specific implementation that
executes entirely within the GoTorch process using only the Go toolchain and
`golang.org/x/sys/cpu` for feature detection. It is never an implicit foreign-runtime
dependency. There is no mandatory CGo, Python, Rust, C/C++, CUDA, or vendor SDK in the
core CPU path.

| Platform | Role | Native CPU kernel definition | Build tag | Runtime feature gate | Fallback |
|----------|------|------------------------------|-----------|----------------------|----------|
| Windows AMD64 | Primary production | Go-compiled AMD64 SIMD using `golang.org/x/sys/cpu` + `simd/archsimd` | `goexperiment.simd && amd64` | `cpu.Initialized && cpu.X86.HasAVX2` | Pure Go scalar reference |
| Linux AMD64 | Primary production | Go-compiled AMD64 SIMD using `golang.org/x/sys/cpu` + `simd/archsimd` | `goexperiment.simd && amd64` | `cpu.Initialized && cpu.X86.HasAVX2` | Pure Go scalar reference |
| Linux ARM64 | Compatibility | Go-compiled ARM64 SIMD using `golang.org/x/sys/cpu` + `simd/archsimd` | `goexperiment.simd && arm64` | `cpu.ARM64.HasASIMD` (ASIMD = ARM64 baseline) | Pure Go scalar reference |
| Unsupported / other | — | None declared | `!goexperiment.simd \|\| (!amd64 \&\& !arm64)` | — | Pure Go scalar reference only |

### Non-negotiable rules

1. **Go-compiled or explicitly declared optional backend only.** A native CPU kernel is either
   a Go-compiled architecture-specific implementation (above) or a separately declared,
   opt-in optional backend with its own build tag and feature gate. It is never an implicit
   foreign-runtime dependency.
2. **No mandatory foreign runtime.** No CGo, Python, Rust, C/C++, CUDA, or vendor SDK may
   enter the core CPU path. The OpenBLAS adapter is the sole optional native component and
   is fully excluded unless `-tags=gotorch_blas` and `GOTORCH_OPENBLAS_LIBRARY` are both set.
3. **Pure Go scalar reference is mandatory and always last.** Every supported platform
   retains `compute.ReferenceCPUBackend` (kind `BackendReference`, precedence 30) as the
   portable fallback. A fallback is never reported as execution on the requested backend.
4. **Feature detection is explicit and conservative.** `compute.DetectCPUFeatures()`
   snapshots architecture, initialization status, AVX2/AES (AMD64) and ASIMD/AES (ARM64).
   If initialization is unavailable, consumers must choose the scalar backend. Support is
   never inferred from `GOARCH` alone.
5. **Dispatch validates before execution.** Every backend `Supports()` call revalidates
   dtype, layout, shape, alignment, and workload size at dispatch time. Coverage declarations
   alone do not authorize execution.

### Backend precedence in the default CPU registry

| Precedence | Backend | Kind | Source |
|------------|---------|------|--------|
| 10 | OpenBLAS | `BackendBLAS` | `-tags=gotorch_blas` + `GOTORCH_OPENBLAS_LIBRARY` (opt-in) |
| 20 | SIMD | `BackendSIMD` | `goexperiment.simd` + CPU feature gate (opt-in) |
| 30 | Pure Go reference | `BackendReference` | Always available, mandatory fallback |

Lower numbers are selected first. `Registry.Explain()` returns all candidates with support
reasons; `Fallback` is true only when the reference backend is selected after other
candidates fail.

## 2. CPU feature discovery is separate from GPU/TPU/NPU claims (T49.1 butir 5)

### CPU feature detection

`compute.DetectCPUFeatures()` (in `src/compute/cpu_features.go`) is the single runtime
detector for CPU instruction-set capabilities. It returns a `compute.CPUFeatures` struct:

| Field | Meaning |
|-------|---------|
| `Architecture` | `runtime.GOARCH` string (`amd64`, `arm64`, or other) |
| `Initialized` | Whether trustworthy feature information is available from the OS |
| `AVX2` | AMD64: AVX2 available (implies OS supports extended register state) |
| `ASIMD` | ARM64: ASIMD baseline available |
| `AES` | AES available (either architecture) |

The detector:
- Accounts for OS-managed extended register state on x86 before reporting AVX2.
- Treats ARM64's mandatory ASIMD baseline as sufficient for initialization.
- Returns `Initialized=false` when no trustworthy feature information is available.

It references **only** CPU instructions (AVX2/ASIMD/AES). It makes no reference to any
GPU, TPU, or NPU capability.

### GPU / TPU / NPU are separate contracts

GPU, TPU, and NPU backends are declared in separate packages with their own build tags
and capability claims:

| Adapter | Package | Build tag | Contract status | Physical execution |
|---------|---------|-----------|-----------------|--------------------|
| GPU reference | `src/gpu` | `gotorch_gpu` | Contract stub; reference path over host byte buffers | Not available |
| CUDA stub | `src/gpu/cuda` | `gotorch_cuda` | Contract stub | Not available |
| DirectML stub | `src/gpu/directml` | `gotorch_directml` | Contract stub | Not available |
| Vulkan stub | `src/gpu/vulkan` | `gotorch_vulkan` | Contract stub | Not available |
| OpenCL stub | `src/gpu/opencl` | `gotorch_opencl` | Contract stub (Windows probe only) | Not available |
| TPU adapter | `src/tpu` | `gotorch_tpu` | Contract: discovery, coverage, placement only | Not available |
| NPU adapter | `src/npu` | `gotorch_npu` | Contract: discovery, coverage, placement only | Not available |

Key separation rules:

- **No shared feature detection.** CPU feature detection (`compute.DetectCPUFeatures`) is
  never reused for accelerator capability claims. Each accelerator package performs its own
  discovery through the accelerator contract (`accelerator.Descriptor`), independent of CPU
  features.
- **No implicit fallback.** An accelerator backend being registered does not imply CPU
  SIMD availability, and vice versa. CPU SIMD selection is gated solely by `goexperiment.simd`
  + CPU feature detection.
- **No hardware claim from CPU evidence.** Passing CPU feature checks or running host-memory
  reference kernels does not prove physical GPU/TPU/NPU execution. See
  [Accelerator Evidence](ACCELERATOR_EVIDENCE.md) for what is and is not measured.
- **Platform policy is shared but independent.** [Platform Support Policy](PLATFORMS.md)
  lists Windows AMD64, Linux AMD64, and Linux ARM64 as the supported platforms for both CPU
  and optional accelerator backends. Accelerator backends do not require an accelerator on any
  supported platform; core builds are unchanged.

### Where CPU features are consumed

- `src/compute/simd_backend.go` — `NewSIMDCPUBackend()` checks `Initialized && AVX2`
  (amd64) or `Initialized && ASIMD` (arm64) before returning a SIMD backend; returns `nil`
  otherwise.
- `src/compute/simd_backend_disabled.go` — `SIMDAvailable()` returns `false` when the SIMD
  build tag or architecture is absent.
- `src/compiler/selector.go` — `KernelSelector` snapshots `DetectCPUFeatures()` at
  construction and applies it as a SIMD eligibility gate during plan-time backend selection.

## 3. Cross-references

| Topic | Document |
|-------|----------|
| Full CPU compute strategy, backend hierarchy, dispatch, parallelism, benchmarks | [CPU_COMPUTE.md](CPU_COMPUTE.md) |
| Platform support policy (Windows/Linux ARM64 matrix) | [PLATFORMS.md](PLATFORMS.md) |
| Optional GPU backend contract | [GPU_BACKEND.md](GPU_BACKEND.md) |
| TPU/NPU adapter contracts | [TPU_ADAPTER.md](TPU_ADAPTER.md), [NPU_ADAPTER.md](NPU_ADAPTER.md) |
| Accelerator evidence and what is measured | [ACCELERATOR_EVIDENCE.md](ACCELERATOR_EVIDENCE.md) |
| Performance baselines and known limitations | [PERFORMANCE_BASELINES.md](PERFORMANCE_BASELINES.md), [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md) |
| Compute API contracts (`Backend`, `Registry`, `DispatchDecision`) | `src/compute/backend.go`, `src/compute/registry.go` |
