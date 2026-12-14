# CPU Compute Strategy

## Current priority

**CPU + SIMD is the immediate compute direction for GoTorch.** Do not make GPU, CUDA, CGo or vendor SDKs prerequisites for the core framework.

The mandatory baseline is a Pure Go scalar implementation. SIMD and BLAS are optional acceleration paths selected only after correctness tests and reproducible benchmarks.

## Backend hierarchy

1. Pure Go scalar kernels: mandatory portability and reference path.
2. Go SIMD kernels: portable SIMD where possible, architecture-specific paths where justified.
3. BLAS/LAPACK adapters: optional dense linear algebra acceleration.
4. Specialized fused kernels: workload-specific implementations selected by measured benefit.

## Konfigurasi backend dan cara memeriksa backend aktif

### Konfigurasi

| Backend | Cara aktifkan | Catatan |
|---|---|---|
| Pure Go reference | Selalu tersedia (default) | Fallback wajib, terdaftar terakhir di registry CPU default. |
| SIMD (`archsimd-cpu`) | Build dengan `GOEXPERIMENT=simd` dan CPU mendukung AVX2 (AMD64) / ASIMD (ARM64) | Opsional, eksperimental; tidak aktif di build normal. |
| OpenBLAS | Build dengan `-tags=gotorch_blas` dan set `GOTORCH_OPENBLAS_LIBRARY=/path/to/libopenblas.*` | Opsional; tanpa env/lib, registry tetap fallback ke reference. |
| GPU reference (host-memory) | Build dengan `-tags gotorch_gpu` dan config runtime enabled | Bukan eksekusi GPU fisik; lihat `GPU_BACKEND.md`. |

### Memeriksa backend aktif

Gunakan registry CPU default dan `Explain`/`Backends()`:

```go
reg, err := compute.NewDefaultCPURegistry()
if err != nil { /* handle */ }
defer reg.Close()

for i, name := range reg.Backends() {
    fmt.Println(i, name)
}
decision, err := reg.Explain(spec, call)
fmt.Println(decision.Selected, decision.Fallback)
```

Contoh CLI: `go run ./cmd/examples backend` menampilkan backend terdaftar, backend terpilih untuk op `add float32 contiguous`, dan hasil eksekusi. Output tergantung build tag, env, dan fitur CPU yang terdeteksi.

## Go 1.27 SIMD

Go 1.27 provides experimental `simd` and `simd/archsimd` APIs, enabled with `GOEXPERIMENT=simd`. The API is not stable yet.

- Prefer `simd` for portable, vector-size-agnostic code.
- Use `simd/archsimd` only for architecture-specific operations that materially improve a kernel.
- Keep SIMD implementation behind internal dispatch/build constraints.
- Do not expose experimental SIMD types in GoTorch's public API.
- Always retain the scalar fallback and compare optimized output against it.
- Keep normal build/test jobs without the experiment; add separate experimental SIMD verification.

Reference: [Go 1.27 SIMD release notes](https://go.dev/doc/go1.27), [portable SIMD design](https://go.dev/blog/simd-experiment), [architecture-specific SIMD](https://go.dev/blog/archsimd).

## Runtime CPU feature detection

GoTorch uses `golang.org/x/sys/cpu` as its single runtime detector. `compute.DetectCPUFeatures` snapshots architecture, initialization status, AMD64 AVX2/AES and ARM64 ASIMD/AES. The package accounts for OS-managed extended register state on x86 before reporting AVX2. If initialization is unavailable, consumers must choose the scalar backend. Do not infer support from `GOARCH` alone, and do not execute SIMD merely because a feature flag is present; a kernel must also be compiled for that ISA and pass its own dispatch constraints.

Dispatch must account for architecture, CPU feature availability, OS state support, dtype, layout, shape, alignment and workload size. Small operations may remain scalar to avoid dispatch and scheduling overhead.

## Architecture-isolated SIMD kernels

The first experimental SIMD backend is opt-in at build time with `GOEXPERIMENT=simd` and is isolated by Go build constraints:

- AMD64 uses 256-bit `simd/archsimd` float32x8/float64x4 operations and is selected only when the runtime snapshot reports AVX2 (which also guarantees AVX).
- ARM64 uses 128-bit NEON float32x4/float64x2 operations and is selected only when the runtime snapshot reports ASIMD.
- Other architectures, builds without the experiment, and unsupported CPUs expose no SIMD backend; the default registry always retains the Pure Go reference backend.
- The optimized operation set is contiguous float32/float64 binary add/subtract/multiply/divide, unary neg/relu/exp/log, sum/mean reductions, and rank-2 matmul. Other operations, strided layouts, unsupported dtypes and workloads smaller than 32 elements stay on the scalar/reference backend. Registry dispatch declares and selects this same contiguous SIMD set (see the coverage matrix below) as experimental; the compiler selector applies the same 32-output-element threshold when shape is known. For rank-2 matmul, OpenBLAS remains the higher-precedence selected backend when it is configured and supported; SIMD is the declared/available fallback-optimized path when OpenBLAS is not selected. On amd64 only, the SIMD matmul also accepts the transposed-B view of a contiguous [out, in] weight (strides [1, k]) at ≥512K MACs, with an optional rank-1 bias input; it accumulates in float64 with four partial sums per output element (documented summation order, within the matmul tolerance) and falls back to the bit-identical scalar kernel everywhere else.
- Storage staging first tries to borrow the storage span as a typed view (aligned, little-endian host, synchronous call only, never retained); when borrowing is unavailable the backend stages bytes into typed slices and decodes per element, as before. For supported SIMD elementwise ops the execution path can also write directly into a borrowed contiguous output span when alias/overlap constraints are satisfied, removing a separate output buffer and write-back copy. TASK_44 measured this staging cost end-to-end (the kernel-only vs end-to-end gap and the typed-view fix are recorded in the TASK_44 T44.1/T44.2 records).
- SIMD types never appear in GoTorch's public API. The Go standard-library SIMD API is experimental and is not enabled for ordinary builds.

### Matriks dukungan SIMD eksplisit

| Dimensi | Didukung | Tidak didukung / fallback |
| --- | --- | --- |
| Build | `GOEXPERIMENT=simd` dengan tag build Go SIMD archsimd | Build normal tanpa `GOEXPERIMENT=simd` |
| Arsitektur/CPU | AMD64 dengan AVX2 terdeteksi saat runtime; ARM64 dengan ASIMD terdeteksi saat runtime | CPU/fitur tidak tersedia, arsitektur lain, snapshot fitur belum terinisialisasi |
| DType | `float32`, `float64` | DType lain |
| Layout | `tensor.LayoutContiguous` untuk input dan output | Strided/non-contiguous layout |
| Operasi | `add`, `sub`, `mul`, `div` (biner, 2 input, 1 output); `neg`, `relu`, `exp`, `log` (uner, 1 input, 1 output, bentuk sama); `sum`, `mean` (reduksi, 1 input, 1 output skalar rank-0); `matmul` (2D contiguous, `[m,k]x[k,n]->[m,n]`) | transpose/conv/memcpy (bukan KernelSpec compute saat ini), strided/broadcast, dtype lain |
| Ukuran | `numel >= 32` elemen | `numel < 32` elemen (scalar fallback/reference path) |

Klaim dukungan SIMD hanya berlaku untuk kombinasi di kolom "Didukung". Jalur lain harus tetap benar melalui Pure Go reference. Catatan seleksi registry: matriks coverage mendeklarasikan set operasi SIMD di atas untuk BackendSIMD (contiguous float32/float64, experimental), sehingga dispatch registry/inspect/selector dapat memilih SIMD untuk operasi tersebut ketika shape/threshold dan dukungan runtime terpenuhi; OpenBLAS tetap lebih diprioritaskan untuk matmul ketika tersedia.

The CI matrix runs both the normal build and a separate `GOEXPERIMENT=simd` build on Windows AMD64, Linux AMD64 and Linux ARM64. Differential tests compare every implemented SIMD operation against the Pure Go reference using `DefaultTolerance`, including a non-vector-aligned tail.
## BLAS / LAPACK

[Gonum](https://github.com/gonum/gonum) is the first Go-native numerical library to evaluate. Its `blas/gonum` package is a Pure Go BLAS implementation with documented incomplete float32/float64 coverage. Its `blas64` and `blas32` packages wrap BLAS implementations.

External OpenBLAS/BLIS/vendor libraries may be integrated behind optional adapters, but must not become mandatory CGo/native dependencies of GoTorch core. Measure conversion, layout and thread-pool overhead, not only the BLAS call.

## Optional OpenBLAS adapter

The optional OpenBLAS backend is compiled only with `-tags=gotorch_blas` on Linux or Windows. Runtime loading is separately opt-in: set `GOTORCH_OPENBLAS_LIBRARY` to the exact shared-library path. The default build has no dynamic-library dependency and does not search the host for BLAS. The adapter maps the supported rank-2 `matmul` kernel to row-major CBLAS SGEMM/DGEMM for contiguous float32/float64 operands. A separate `LAPACKDense` adapter in the same package provides LAPACK-backed dense solve, Cholesky and least squares outside the compute kernel contract; see [LAPACK adapter](#lapack-adapter).

The adapter requires the CBLAS GEMM symbols and OpenBLAS thread getter/setter symbols. Missing symbols or an unloadable library produce an explicit constructor error; the registry does not silently select an uncontrolled native backend. Inputs are borrowed as typed views over storage spans when alignment permits (falling back to staged typed-slice copies otherwise), results are computed into an owned result slice before being copied back, so the adapter's performance must still be benchmarked against scalar and SIMD paths before making speed claims. Cancellation is checked before and after the native call; an in-flight vendor GEMM cannot be interrupted. Compiled planning additionally gates BLAS selection on planned matmul work (`M*N*K >= 32768`): below that threshold the staging copies plus call/thread synchronization are not competitive end-to-end, so the plan selects the reference backend. The threshold is a documented heuristic that the OpenBLAS CI benchmark job can refine with library-backed measurements.

### BLAS thread coordination

`ExecutionPolicy` specifies the maximum concurrent GoTorch workers and configured BLAS thread ceiling. The effective BLAS count is `min(BLASThreads, max(1, GOMAXPROCS/GoWorkers))`. The backend serializes each process-global OpenBLAS set/call/restore transaction, preserving the prior thread count and avoiding races between GoTorch callers. `scheduler.Scheduler.Policy` reports the same budget from the owning worker pool, so the scheduler and adapter cannot independently raise the shared CPU limit. It does not modify `GOMAXPROCS`. Callers must stop dispatching before closing the backend.

CI compiles and tests the tagged adapter on Windows AMD64, Linux AMD64 and Linux ARM64 without requiring a native OpenBLAS installation; mock CBLAS functions exercise numerical parity and thread-budget behavior. The tagged build is also tested with `CGO_ENABLED=0` so the optional adapter does not introduce a CGo requirement. A real OpenBLAS library integration test remains environment-dependent.

## Native boundary: BLAS/LAPACK and CGo

### Explicitly called BLAS operations

The OpenBLAS adapter calls exactly two CBLAS routines:

- `cblas_sgemm` — rank-2 single-precision matrix multiplication (`OpMatMul`, `float32`)
- `cblas_dgemm` — rank-2 double-precision matrix multiplication (`OpMatMul`, `float64`)

The separate `LAPACKDense` adapter calls only `sgesv_`/`dgesv_`, `spotrf_`/`dpotrf_` and `sgels_`/`dgels_` (see [LAPACK adapter](#lapack-adapter)); no other BLAS or LAPACK routines are called. OpenBLAS is declared as `CoverageCPUExperimental` for `matmul` × `float32/float64` × `contiguous` only. Every other operation, dtype, and layout is unsupported by the compute adapter and falls back to the Pure Go reference.

### Build tag, library loading, and symbol availability

The native boundary is strictly opt-in:

1. **Build tag**: `gotorch_blas` must be passed to `go build`/`go test`. Without it, `NewOpenBLASCPUBackend` returns `nil, nil` for an empty config and `ErrUnsupportedBackend` for any explicit path. On non-Linux/Windows (`!linux && !windows`), the backend is always unavailable regardless of build tag.
2. **Library loading**: `loadOpenBLAS` uses `purego.Dlopen` (Linux) or `windows.LoadLibrary` (Windows) on the exact path from `GOTORCH_OPENBLAS_LIBRARY`. The library is never searched for implicitly.
3. **Symbol availability**: `cblas_sgemm`, `cblas_dgemm`, `openblas_get_num_threads`, `openblas_set_num_threads`, and (`Linux`) `dlclose` / (`Windows`) `FreeLibrary` are required for the BLAS adapter; missing symbols produce an explicit constructor error. LAPACK symbols are resolved opportunistically and are required only by `NewOpenBLASLAPACK`.
4. **Library location**: Configured exclusively through `GOTORCH_OPENBLAS_LIBRARY`. No hard-coded paths, no `LD_LIBRARY_PATH` inspection, no system directory search.

### Library load failure and fallback policy

- If `GOTORCH_OPENBLAS_LIBRARY` is unset, `DefaultOpenBLASConfig` returns an empty path and `NewOpenBLASCPUBackend` returns `nil, nil`. The registry skips it and falls back to the Pure Go reference backend.
- If the path is set but the library cannot be loaded or symbols cannot be resolved, `NewOpenBLASCPUBackend` returns an explicit error wrapping the load/resolve failure. The registry does not silently select an uncontrolled native backend.
- Fallback to the reference backend is always available and is the last backend in registration order.

### LAPACK adapter

`LAPACKDense` is an optional adapter in `src/compute`, built with the same `gotorch_blas` tag and loaded from the same explicit `GOTORCH_OPENBLAS_LIBRARY` path as the BLAS adapter. It is not part of the compute kernel contract and is never selected implicitly: callers construct it with `NewOpenBLASLAPACK` and must stop dispatching before `Close`.

Covered operations (`float32`/`float64`, row-major tensors converted to LAPACK column-major internally):

| Method | LAPACK routine | Contract |
|---|---|---|
| `Solve(a, b)` | `sgesv_`/`dgesv_` | Square rank-2 `a`, rank-1/rank-2 `b`; singular `a` returns `errs.ErrInvalidState`. |
| `Cholesky(a)` | `spotrf_`/`dpotrf_` | Symmetric positive-definite square `a`; non-symmetric input returns `errs.ErrInvalidArgument`, non-PD `errs.ErrInvalidState`. |
| `LeastSquares(a, b)` | `sgels_`/`dgels_` | Rank-2 `a`, rank-1/rank-2 `b`; full-rank `a` required, rank-deficient `a` returns `errs.ErrInvalidState`. Underdetermined full-rank systems return the minimum-norm solution. |

- ABI: LP64 gfortran convention (32-bit Fortran integers, trailing-underscore symbols). ILP64 builds are not supported and must not be used through this adapter.
- `SVD`, `Eigen`, `EigenGeneral`, `QR`, `LU` and `Schur` remain Pure Go; the adapter does not claim them.
- Error mapping: `info < 0` returns `errs.ErrInvalidArgument`; `info > 0` returns `errs.ErrInvalidState`; a library without the required symbols returns `errs.ErrUnsupportedOperation`.
- Thread policy: `LAPACKDense` does not mutate OpenBLAS thread settings. The process-global OpenBLAS configuration applies, so callers sharing a process with the BLAS adapter should account for that.
- Real-library differential tests against the Pure Go implementations are environment-dependent and run only when `GOTORCH_OPENBLAS_LIBRARY` is set.

### CGo requirement, ABI, distribution, license, and platform limits

- The OpenBLAS adapter uses `purego` (not `cgo`) for dynamic symbol resolution, so `CGO_ENABLED=0` builds work without any native dependency.
- ABI compatibility: OpenBLAS must export standard CBLAS symbols (`cblas_sgemm`, `cblas_dgemm`) and thread getter/setter (`openblas_get_num_threads`, `openblas_set_num_threads`). Non-standard calling conventions are unsupported.
- Distribution: the OpenBLAS shared library is not bundled with GoTorch. Operators must supply `GOTORCH_OPENBLAS_LIBRARY` pointing to a locally installed library.
- License: OpenBLAS is BSD-like; operators must comply with its terms separately from GoTorch's license.
- Platform limits: Linux AMD64, Linux ARM64, Windows AMD64. The adapter is built only with `gotorch_blas && (linux || windows)`.

### Core CGO_ENABLED=0 path

The GoTorch core compute path (`ReferenceCPUBackend`, `Scheduler`, dispatch registry) works with `CGO_ENABLED=0`. The OpenBLAS adapter is the only optional native component and is completely excluded when `gotorch_blas` is not set.

### Native boundary testing

- `TestOpenBLASRequiresOptInBuildTag` — backend disabled without `gotorch_blas` tag
- `TestNativeBoundaryFallbackToReference` — dispatch falls back to reference when OpenBLAS unavailable
- `TestNativeBoundaryNoCGoRequirement` — core path works without `GOTORCH_OPENBLAS_LIBRARY`
- `TestNativeBoundarySymbolIsolation` — no symbol resolution attempted without build tag
- `TestOpenBLASMatMulDifferentialAgainstReference` — numerical parity vs reference (build tag required)
- `TestOpenBLASRejectsUnsupportedKernelAndCancellation` — unsupported ops and cancellation rejected
- `TestOpenBLASZeroInnerDimensionWritesZeros` — zero-size matmul handled correctly
- `BenchmarkCPUOpenBLASMatMul` — compile/run/memory benchmark (requires real library)

## Specialization strategy: AOT first, no JIT

Kernel specialization is ahead-of-time only: architecture-isolated SIMD kernels behind `GOEXPERIMENT=simd` plus runtime ISA checks, the tagged OpenBLAS adapter, and plan-time shape-aware backend selection (SIMD minimum elements, BLAS minimum matmul work, coverage-driven claims). A JIT or native code-generation pipeline was evaluated and rejected for now: it would need a code cache with invalidation rules tied to kernel identity, W^X memory handling across Windows/Linux and amd64/arm64, a debugger/profiler story, and a security review of generated-code execution — none of which is justified while the measured hotspots are storage access and staging overhead in the portable kernels. Revisit only if benchmarks on target hardware show a remaining hotspot that AOT specialization cannot express; any such proposal needs its own ADR before implementation.

## Dispatch

Dispatch considers CPU capabilities, dtype, layout, shape, alignment, and workload size. Each optimized kernel must declare what it supports and must have a tested scalar equivalent.

## Parallelism

Use `scheduler.Scheduler` with a fixed worker count and bounded queue, and express element-parallel work through `ParallelFor`. Chunks submitted from inside a worker run inline, which prevents nested parallel calls from consuming the whole pool or deadlocking on a full queue. Coordinate intra-op parallelism with request-level concurrency and external BLAS thread pools through `scheduler.Policy`. Never spawn one goroutine per element. Do not modify global `GOMAXPROCS` automatically.

## Portability

- Windows AMD64: primary target; retain scalar and validated SIMD paths.
- Linux AMD64: compatibility target; retain scalar and validated SIMD paths.
- Linux ARM64: compatibility target; add and test an explicit NEON/ASIMD path.
- An unsupported CPU feature must select the fallback, never cause an illegal instruction.

## Numerical behavior

Floating-point reduction order can change results. Define operation-specific tolerances and deterministic modes where required. Do not promise bitwise equality across different kernels unless explicitly guaranteed.

## Benchmarks

Benchmarks must report shape, dtype, layout, architecture, Go version, build flags (including whether `GOEXPERIMENT=simd` is enabled), allocations and throughput. Compare scalar and optimized paths using the same workload and verify output before reporting speedup. Threshold SIMD `simdMinElements=32` adalah kebijakan berbasis bukti microbenchmark; SIMD dapat lebih cepat pada throughput tetapi memiliki biaya staging/alokasi lebih tinggi, sehingga klaim performa harus menyertakan konteks workload dan metrik alokasi.

## Benchmark protocol

The compute benchmarks live beside the kernels in src/compute/compute_benchmark_test.go. They report Go version, OS/architecture, GOMAXPROCS, GOAMD64, GOEXPERIMENT, CGO_ENABLED, build tags and the runtime CPU feature snapshot in verbose benchmark logs. Use -benchmem to capture allocations and bytes/op; benchmark names encode backend, operation, dtype, layout, shape and (for OpenBLAS) worker/thread settings.

Representative commands:

```sh
# Scalar baseline, elementwise and matmul, allocation-aware.
go test -run='^$' -bench='BenchmarkCPU(Elementwise|MatMulReference)' -benchmem -count=5 ./src/compute

# Architecture SIMD path; only kernels supported by this build/CPU are included.
GOEXPERIMENT=simd go test -run='^$' -bench='BenchmarkCPUElementwise' -benchmem -count=5 ./src/compute

# Real OpenBLAS; requires a shared library with CBLAS GEMM and OpenBLAS thread symbols.
GOTORCH_OPENBLAS_LIBRARY=/absolute/path/to/libopenblas.so go test -tags=gotorch_blas -run='^$' -bench='BenchmarkCPUOpenBLASMatMul' -benchmem -count=5 ./src/compute

# Compare repeated runs statistically.
# Save outputs separately and use benchstat when it is installed.
```

The same workload can compare every backend available in one run:

```sh
# Reference + SIMD + OpenBLAS, identical shapes/inputs and differential check.
GOEXPERIMENT=simd GOTORCH_OPENBLAS_LIBRARY=/absolute/path/to/libopenblas.so \
  go test -tags=gotorch_blas -run='^$' -bench='BenchmarkCPUComparativeMatMul' -benchmem -count=5 ./src/compute
```

Backends unavailable in the current build/CPU are omitted; the Pure Go reference is always present. Use this single-run comparison, not separate runs on different hosts, for any speed statement.

| Backend | Reproducible benchmarks | Gate |
|---|---|---|
| Pure Go reference (`purego-reference`) | `BenchmarkCPUElementwise`, `BenchmarkCPUMatMulReference`, `BenchmarkCPUModelLevel`, `BenchmarkCPUWorkerScaling` | always available |
| SIMD (`archsimd-cpu`) | `BenchmarkCPUElementwise`, `BenchmarkCPUSIMDThreshold`, `BenchmarkCPUComparativeMatMul`, `BenchmarkCPUWorkerScaling` | `GOEXPERIMENT=simd` and AVX2 (AMD64) or ASIMD (ARM64) |
| OpenBLAS | `BenchmarkCPUOpenBLASMatMul`, `BenchmarkCPUComparativeMatMul` | `-tags=gotorch_blas` and `GOTORCH_OPENBLAS_LIBRARY` pointing to a loadable library |

The elementwise suite covers add/mul, float32/float64, contiguous and strided inputs, and 256/4K/64K elements. SIMD is naturally skipped for strided inputs it does not support. Reference matmul covers contiguous and padded-row strided inputs at 8x8, 32x32 and 64x64. The optional real OpenBLAS suite covers 32x32, 64x64, 128x128 and 256x256 GEMM with 1, 2 or 4 actual concurrent Go worker goroutines and configured BLAS thread counts of 1, 2 and 4; each goroutine has its own output buffer, and the suite records the effective thread count after the execution-policy cap. This exercises contention around OpenBLAS process-global thread configuration, not only the arithmetic call.

Every benchmark verifies one untimed result against the Pure Go reference using the operation/dtype tolerance before starting the timer. Setup, allocation of input/output tensors, and differential checking are excluded from timed iterations. Timed iterations include the backend's real storage staging and output writes. Thus these results measure the current storage contract end-to-end, not an isolated vendor-kernel peak.

Do not compare numbers across different machines without recording CPU model, memory, OS, Go version, build flags, power policy and thermal state. The benchmark logs include Go/runtime, build settings (`GOAMD64`, `GOEXPERIMENT`, `CGO_ENABLED`, build tags) and CPU feature metadata available to GoTorch; record the physical CPU model and machine details alongside archived results. CI runs a one-iteration smoke benchmark only; it is not a performance baseline. No automatic dispatch threshold or speedup claim should be changed until repeated target-machine measurements show a stable crossover.

### Sample benchmark results

A representative CI measurement was collected in [Go CI run #45959364341](https://github.com/adhitiad/gotorch/actions/runs/45959364341), using three 100 ms benchmark samples per case and reporting the median. Environment: GitHub-hosted Linux AMD64, Go 1.27.4, AMD EPYC 7763 64-Core Processor, 4 logical CPUs assigned to the runner, GOMAXPROCS=4; runtime feature snapshot reported AVX2 and AES available. These figures describe this runner and this storage implementation only.

For contiguous 65,536-element elementwise operations:

| Dtype / operation | Pure Go median | SIMD median | Approx. ratio |
|---|---:|---:|---:|
| float32 add | 25.32 ms | 0.404 ms | 62.6x |
| float32 mul | 25.12 ms | 0.452 ms | 55.6x |
| float64 add | 24.94 ms | 0.413 ms | 60.3x |
| float64 mul | 25.22 ms | 0.420 ms | 60.0x |

The Pure Go path reported about 983,049 allocations/op and 7.86 MB/op for these cases. SIMD reported 15 allocations/op and about 1.57 MB/op for float32 or 3.15 MB/op for float64. The large gap is not just vector arithmetic: the current scalar reference performs per-element storage reads/writes, while SIMD stages whole typed slices. This makes allocation reduction and storage access the next optimization targets; the figures must not be presented as an isolated ISA speedup.

For 256x256 OpenBLAS GEMM with one Go worker, the median was about 1.10 ms (float32) and 1.59 ms (float64) at one BLAS thread. At four BLAS threads, the median rose to about 1.73 ms and 3.53 ms respectively. On this runner, more BLAS threads did not improve a single 256x256 operation. With four concurrent GoTorch worker invocations and four configured BLAS threads, the policy capped effective BLAS threads at one; median per-operation times were about 0.60 ms (float32) and 0.94 ms (float64). The process-global OpenBLAS thread-setting transaction still serializes native GEMM calls; concurrent workers exercise the shared-input staging and coordination path, not parallel vendor GEMM execution.

OpenBLAS reported roughly 1.57 MB/op for float32 and 3.15 MB/op for float64 because inputs and outputs are staged through Go-owned slices. The Pure Go reference 64x64 matmul benchmark reported roughly 90 ms/op and over 2.1 million allocations/op on this runner. This is a clear signal to optimize scalar storage access before using it as a practical large-matrix fallback. The benchmark suite intentionally records end-to-end backend cost, including staging, rather than claiming vendor-kernel peak throughput.

These samples are useful as a reproducible baseline and to identify bottlenecks, but are not sufficient to retune the SIMD minimum-size threshold or claim stable cross-machine speedups. Repeat on target Windows AMD64, Linux AMD64 and Linux ARM64 hardware before changing dispatch policy.

## Reference kernel implementation

The first Pure Go reference backend is registered as `compute.ReferenceCPUBackend` and selected through `compute.Registry`. Dispatch precedence is explicit kernel identity precedence (OpenBLAS 10, SIMD 20, Reference 30 in the default registry; registration sequence breaks ties): optimized backends are tried before the scalar fallback, and compiled execution honors the plan selector preference first via `ExecuteWithBackendPreference`.

The initial reference operation set is:

- Elementwise binary: `add`, `sub`, `mul`, `div` (identical shapes).
- Elementwise unary: `neg`, `exp`, `log`, `relu`.
- Full reductions: `sum`, `mean`.
- Rank-2 matrix multiplication: `matmul`.

The reference path supports float32 and float64. Inputs may use non-negative strided layouts; outputs must be contiguous. Integer, complex, float16 and bfloat16 arithmetic, broadcasting, batched matrix multiplication and partial-axis reductions are not implemented in this slice.

#### Contiguous staged fast path and blocked matmul

When every input and the output are contiguous, elementwise and matmul kernels decode inputs once into staged `float64` slices, compute from memory, and write the output with a single staged write, instead of per-element strided storage access. Matmul additionally accumulates in row blocks of up to 32 rows so each weight panel is streamed from cache once per block; per-element summation order (ascending inner dimension) is unchanged, so results are identical to the generic path. Strided inputs and very large invocations (over 67M staged elements) fall back to the generic strided path. Trade-off: staging allocates input/output copies per call (visible in B/op), in exchange for much lower latency on contiguous workloads — measured on one Windows AMD64 host (Ryzen 5 5600G, Go 1.27.4, `-benchtime=100ms`, median of 3): reference matmul float32 contiguous n=64 improved from ~10.4 ms/op to ~0.30 ms/op, and add float32 contiguous n=65536 runs at ~2.31 ms/op versus ~9.5 ms/op for the strided-input shape in the same harness. Reproduce with `go test -run '^$' -bench 'BenchmarkCPUMatMulReference|BenchmarkCPUElementwise' -benchmem ./src/compute/`.

### Numerical and cancellation policy

- Element traversal and reductions use deterministic logical row-major order.
- Float32 inputs are decoded exactly to float64 for scalar calculation and rounded once when stored as float32. Float64 operations retain float64 precision.
- Reductions and matrix products accumulate in float64 for both supported dtypes, then cast once to the output dtype. This is an explicit first-version accuracy policy, not a promise of bitwise parity with vendor BLAS.
- Division follows IEEE-754 behavior: zero divisors may produce infinities or NaNs. Logarithms of zero/negative inputs follow Go's `math.Log` behavior. ReLU propagates NaN.
- Cancellation is checked during long elementwise loops, reductions and matrix products. A cancelled operation may have partially written its caller-provided output; callers must discard or overwrite that output after an error.
- Different optimized implementations may use different reduction order. They must declare their numerical behavior and pass operation-specific differential tolerances before dispatch is enabled.

### Numerical acceptance policy

The reference backend is deterministic for a fixed input, dtype, operation and build: logical row-major traversal, serial reductions, and float64 intermediate accumulation for both supported dtypes. This does not promise bitwise parity with a parallel reduction or vendor BLAS.

`compute.DefaultTolerance` defines initial differential-test budgets. The comparison is `abs(got-want) <= Abs + Rel*max(abs(got), abs(want))`; NaN matches only NaN, and infinities match only an infinity with the same sign.

| Operation group | float32 (Abs, Rel) | float64 (Abs, Rel) |
|---|---:|---:|
| add/sub/mul/div/neg/relu | 1e-6, 1e-5 | 1e-12, 1e-10 |
| exp/log | 2e-6, 2e-5 | 2e-12, 2e-10 |
| sum/mean | 2e-5, 2e-5 | 2e-11, 2e-10 |
| matmul | 5e-5, 5e-5 | 1e-10, 1e-9 |

These are starting acceptance budgets, not claims of universal numerical error bounds. Tests must include cancellation-prone values, mixed magnitudes, subnormals where supported, signed zero, NaN and infinities. Tighten or revise a budget only with reference evidence and documented rationale.

### Invocation and ownership

A `compute.Invocation` borrows its storage handles for the duration of `Execute`. Backends must not retain the invocation slices or handles. The caller allocates outputs, guarantees they do not overlap writable inputs or one another, and keeps all storage handles alive until execution returns. The reference backend writes only contiguous output metadata and never allocates or retains storage.

## Registry lifecycle and SIMD cutoff benchmarks

A registry that owns optional dynamically loaded backends must be closed when its runtime is shut down. Call `Registry.Close` after stopping new dispatch; it rejects subsequent registration/selection/execution, closes closable backends in reverse registration order, and returns joined cleanup errors. Repeated close calls are idempotent and return the original cleanup result.

The SIMD benchmark suite includes a dedicated cutoff sweep at 16, 31, 32, 33 and 64 elements for float32/float64 add, subtract and multiply. This measures the scalar fallback immediately below `simdMinElements` and the SIMD path at/above the threshold. Keep the threshold unchanged until repeated measurements on supported target hardware justify a change; one hosted CI CPU is not enough evidence.
