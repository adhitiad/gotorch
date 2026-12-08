# TASK 12 Audit — T12.1 Tensor and CPU Kernel Microbenchmarks

> Date: 2026-12-07
> Scope: TASK_12 / T12.1 microbenchmark coverage for tensor and CPU kernels: elementwise, reductions, matmul, transpose, copy, layout conversion, allocations; Pure Go vs SIMD vs OpenBLAS on matching operations only; kernel-only vs dispatch/staging separation; correctness before timing.
> Status: T12.1 complete. Evidence is single-host (Windows AMD64 reference host) medians; no cross-framework or cross-host claim is made.

Classification: Kanonik TASK.md: TASK_12 workstream row (evidence supports P13-005 reproducible baselines) / TASK_12.md: T12.1 / Off-task: none. Protocol follows [TASK_12_AUDIT_T12.0.md](TASK_12_AUDIT_T12.0.md) section 3.

## 1. Coverage added or completed by this change

| Checklist area | Before | After this change |
|---|---|---|
| Elementwise binary (add/mul) | `BenchmarkCPUElementwise` (reference+SIMD, f32/f64, contiguous/strided, n=256/4096/65536) | Unchanged; sub/div remain unbenchmarked as standalone kernels (same dispatch path as add/mul; recorded as residual gap, not silently claimed). |
| Elementwise unary (neg/relu/exp/log) | No standalone benchmark; relu only inside MLP model-level | **New** `BenchmarkCPUElementwiseUnary`: 4 ops × f32/f64 × contiguous/strided-input × n=256/4096/65536 × {purego-reference, archsimd-cpu when available}. |
| Reductions (sum/mean) | `BenchmarkCPUReduction` n=1024/65536/1048576, reference only | Unchanged. SIMD reduction exists in backend but has no dedicated benchmark series; recorded as matching-operation gap for a future series (registry dispatch falls back below 32 elements). |
| Matmul | Reference (8/32/64), SIMD via comparative, OpenBLAS (32/128/256, workers×threads), single-run comparative | Unchanged. OpenBLAS series not re-run in this session (no local library); the CI OpenBLAS job remains its record. |
| Transpose | No benchmark (kernel + parity tests only) | **New** `BenchmarkCPUTranspose` (Pure Go reference, the only supporting backend today): f32/f64 × shapes 32x32, 128x128, 512x512, 64x256. |
| Copy | `BenchmarkTensorCopy` single size (128x128 f32 contiguous→contiguous) | **New** `BenchmarkTensorContiguousConversion` ladder (below) covers copy-as-layout-conversion at 128x128 and 512x512. |
| Layout conversion | Not benchmarked | **New**: contiguous source vs transposed view → `Contiguous()`, verified elementwise (128x128) / sampled (512x512) before timing. |
| Allocations | `BenchmarkTensorAllocation`, pool/arena benchmarks; `-benchmem` on compute cases | All new cases call `ReportAllocs` and `SetBytes` where throughput is meaningful, plus sampled `peak-heap-bytes`. |
| Kernel-only vs dispatch/staging | Backend benchmarks always included dispatch+staging; no separation | **New** `BenchmarkCPUSIMDKernelOnly` (tag-gated `goexperiment.simd`, pre-staged slices, no storage staging/dispatch/Supports) and `BenchmarkCPUDispatchOverhead` (direct `Run` vs `Registry.Execute`). |

Supporting fix: `DefaultTolerance` had no entry for `OpTranspose`/`OpReshape`, which blocked the standard differential-check helper for exact permutation ops. Transpose/reshape now return the exact zero tolerance (same group as concat/gather/scatter) in `src/compute/tolerance.go`; their values are moved, never computed.

## 2. Exact support matrix recorded by the new series

| Operation | Pure Go reference | SIMD (`archsimd-cpu`, `GOEXPERIMENT=simd`) | OpenBLAS (`-tags=gotorch_blas`) |
|---|---|---|---|
| add/sub/mul/div (binary) | Yes — `BenchmarkCPUElementwise` (add/mul measured; sub/div same path) | Yes, contiguous only, numel ≥ 32 — same series skips strided | No (matmul only) |
| neg/relu/exp/log (unary) | Yes — `BenchmarkCPUElementwiseUnary` | Yes, contiguous only, numel ≥ 32; strided cases skip | No |
| sum/mean (reduction) | Yes — `BenchmarkCPUReduction` | Backend supports contiguous numel ≥ 32; no dedicated series yet | No |
| matmul | Yes — `BenchmarkCPUMatMulReference` | Yes — `BenchmarkCPUComparativeMatMul` | Yes — `BenchmarkCPUOpenBLASMatMul`, `BenchmarkCPUComparativeMatMul` (requires real library) |
| transpose | Yes — `BenchmarkCPUTranspose` | No — `Supports` false; registry falls back to reference | No |
| copy / layout conversion | Tensor-level — `BenchmarkTensorCopy`, `BenchmarkTensorContiguousConversion` (not compute-kernel ops) | n/a (tensor package path) | n/a |

Every new benchmark name encodes backend, operation, dtype, layout, and size/shape per the T12.0 naming protocol, and records `ns/op`, `B/op`, `allocs/op`, throughput (`elem/s` via `ReportMetric`, `MB/s` via `SetBytes`), and sampled `peak-heap-bytes`. SIMD cases that the backend does not support produce explicit skips in the raw output, never numbers.

## 3. Cache and size ladders

Working set per tensor (input+output for unary; ×3 for binary add):

| Rung | f32 bytes | f64 bytes | Region crossed |
|---|---:|---:|---|
| n=256 | 1 KiB (unary pair: 2 KiB) | 2 KiB | L1 |
| n=4096 | 16 KiB | 32 KiB | L1/L2 boundary |
| n=65536 | 256 KiB | 512 KiB | L2 / L3 |
| reduction n=1048576 | 4 MiB | 8 MiB | L3 / DRAM |
| transpose 512x512 | 1 MiB per tensor | 2 MiB | L2/L3/DRAM, strided access |

Interpretation limit: the stored reference timings include per-element storage access through the current storage contract, so rung-to-rung changes mix cache effects with that access cost. They are regression signals on this host, not isolated cache-bandwidth measurements.

## 4. Kernel-only vs staging/dispatch separation (measured)

Same-run paired medians (Windows AMD64, Go 1.27.4, `-benchtime=100ms -count=3`, `GOEXPERIMENT=simd` run):

- Kernel-only relu f32 n=65536: **554,538 ns/op** (pre-staged slices, no staging/dispatch).
- Staged backend relu f32 n=65536 (`archsimd-cpu`): **1,918,202 ns/op**.
- Difference ≈ 1.36M ns/op (~71% of the staged time) is storage staging (byte read + decode + encode + write) plus dispatch/`Supports`, under the current storage contract. Kernel-only add f32 n=65536 measured 24,865 ns/op; no same-run staged-add median was taken, so no paired add subtraction is claimed.

Dispatch separation (reference backend, add f32, medians of 3):

- n=256: direct `Run` 15,298 ns/op vs `Registry.Execute` 16,597 ns/op → selection overhead ≈ 1.3 µs/op.
- Allocations make the constant cost visible even where time noise hides it: 30 allocs/op (direct) vs 44 allocs/op (registry) at both sizes tested; the +14 is registry selection bookkeeping per call.
- At n=65536 the two paths are within noise of each other (kernel/staging dominates), which is the amortization point, not a speedup claim.

Unary staged medians at n=65536 f32 (same-run, `GOEXPERIMENT=simd` series; reference from the paired default-build run): neg 2,364,181 (ref) vs 2,070,391 (SIMD staging-bound); relu 2,329,364 vs 1,918,202; exp 2,675,496 vs 1,588,876; log 2,725,575 vs 2,030,464. These are observations on this host under the staging contract; per [CPU_COMPUTE.md](../../../docs/public/guides/CPU_COMPUTE.md) they must not be presented as isolated ISA speedups.

## 5. Layout-conversion finding (new evidence, optimization target)

`BenchmarkTensorContiguousConversion` medians (count 3):

| Case | ns/op | B/op | allocs/op |
|---|---:|---:|---:|
| contiguous 128x128 f32 | 30,364 | 131,675 | 24 |
| transposed 128x128 f32 | 1,406,553 | 393,818 | 16,408 |
| contiguous 512x512 f32 | 369,874 | 2,097,776 | 24 |
| transposed 512x512 f32 | 18,099,750 | 6,292,112 | 262,168 |

Transposed→contiguous is roughly 50× slower than contiguous→contiguous at both sizes and allocates once per element (allocs/op ≈ numel). That is the current `readAll` strided path, now measured and recorded as the top tensor-copy optimization target. Fixing the copy path is a separate change with its own tests; T12.1 delivers the evidence and the before-numbers.

## 6. Commands run and raw evidence

Host: Windows AMD64, AMD Ryzen 5 5600G (12 logical), Go 1.27.4 windows/amd64. Default-build runs used the local default environment (CGO enabled by default on this host); SIMD runs used `GOEXPERIMENT=simd`. Raw outputs retained locally for this session (not committed): `t12_1_default.txt`, `t12_1_simd.txt`, `t12_1_tensor.txt` under the session temp directory.

```powershell
go test ./src/compute -run '^$' -bench 'BenchmarkCPUElementwiseUnary|BenchmarkCPUTranspose|BenchmarkCPUDispatchOverhead' -benchtime=100ms -count=3 -benchmem
$env:GOEXPERIMENT='simd'; go test ./src/compute -run '^$' -bench 'BenchmarkCPUSIMDKernelOnly|BenchmarkCPUElementwiseUnary' -benchtime=100ms -count=3 -benchmem
go test ./src/tensor -run '^$' -bench 'BenchmarkTensorContiguousConversion' -benchtime=100ms -count=3 -benchmem
go test ./src/compute ./src/tensor -count=1
go vet ./src/compute ./src/tensor   # plus GOEXPERIMENT=simd and GOOS=linux GOARCH=arm64 GOEXPERIMENT=simd vet for compute
```

All benchmark runs exit 0. Correctness before timing is structural: compute cases run `benchmarkCheckDifferential` against the Pure Go reference untimed; kernel-only cases verify against scalar expected values with `DefaultTolerance`; tensor conversion verifies logical values before the timer.

Collector note (known gap, T12.7): the scheduled collector's filter substring-matches `BenchmarkCPUElementwiseUnary` into raw output but does not execute `BenchmarkCPUTranspose`, `BenchmarkCPUDispatchOverhead`, `BenchmarkCPUSIMDKernelOnly`, or `BenchmarkTensorContiguousConversion`, and its summary name-filter does not include any T12.1 series. The summary subset stays stable for historical comparison; folding T12.1 series into the collector is a reporting decision for T12.7.

## 7. T12.1 checklist status

- [x] Benchmark elementwise, reductions, matmul, transpose, copy, layout conversion, and allocations. (Unary/transpose/conversion added; binary/reduction/matmul/allocation series pre-existing and inventoried in section 1.)
- [x] Compare Pure Go, SIMD experiment, and OpenBLAS only on matching operations. (Section 2 matrix; unsupported combinations skip explicitly; OpenBLAS remains matmul-only and was not re-run without a local library.)
- [x] Measure allocations/op, bytes/op, throughput, scaling, cache effects, and input-size thresholds. (All new cases report allocs/op, B/op, elem/s or MB/s; size ladders in section 3; pre-existing worker-scaling and SIMD-threshold series retained for scaling/thresholds.)
- [x] Separate kernel-only time from full dispatch/staging/CGo call cost. (`BenchmarkCPUSIMDKernelOnly` vs staged backend; `BenchmarkCPUDispatchOverhead` direct vs registry; section 4. The OpenBLAS path has no kernel-only mode without a real library and its staging cost remains documented in CPU_COMPUTE.md.)
- [x] Add correctness verification before timing. (Differential/scalar/logical-value checks untimed in every new case; transpose tolerance fix in `tolerance.go`.)

Acceptance met: each new result records exact operation support, dtype, layout, size/shape, backend, and configuration in its benchmark name, and unsupported backend/op combinations are recorded as skips rather than numbers.

Residual gaps declared, not hidden: standalone sub/div benchmarks, a dedicated SIMD reduction series, an f64 tensor-conversion series, and collector integration of the new series (T12.7).
