# TASK 28 — CPU Kernel Profiling & Performance Optimization

> **Status:** Planned — documentation and acceptance specification only; no performance improvement is claimed.
> **Priority:** P1
> **Target branch:** `main`
> **Related:** [TASK.md](TASK.md) §3.2 · [PERFORMANCE_BASELINES.md](../../public/guides/PERFORMANCE_BASELINES.md) · [BACKEND_VALIDATION.md](../../../docs/release/BACKEND_VALIDATION.md) · [BATCHED_MATMUL.md](../../backend/BATCHED_MATMUL.md)

## 1. Problem statement

GoTorch already has a Pure Go CPU reference path, optional SIMD paths, and optional OpenBLAS integration for a bounded operation/shape set. The next step is not to claim that these backends are absent or to optimize every kernel speculatively. It is to identify measured bottlenecks, improve the relevant kernels, and preserve numerical parity with the Pure Go reference.

A benchmark from a dirty working tree, a single smoke run, or a different workload is not a reliable before/after comparison.

## 2. Goals

- Establish clean, repeatable baselines for supported CPU backends.
- Profile representative tensor, neural-network, training, and inference workloads.
- Optimize only measured hotspots.
- Keep Pure Go as the correctness and portability oracle.
- Publish performance results with enough machine/configuration detail for reproduction.

## 3. Checklist

### T28.0 — Baseline hygiene

- [ ] Inspect the existing performance baseline and benchmark scripts.
- [ ] Run from a clean, identified commit with no uncommitted source changes.
- [ ] Record Go version, OS, architecture, CPU model/features, power mode where relevant, CGO state, BLAS version, build tags, dtype, shape, strides, and thread settings.
- [ ] Separate cold start, setup, allocation, transfer, and steady-state kernel time.
- [ ] Run multiple samples and report median plus dispersion; do not report only the fastest run.

### T28.1 — CPU profiling

- [ ] Select representative workloads from tensor ops, MatMul, reductions, convolution, attention-related primitives, and model execution.
- [ ] Capture CPU profiles, allocation profiles, and memory/GC observations.
- [ ] Identify whether each bottleneck is compute, memory bandwidth, allocation, scheduling, or external BLAS overhead.
- [ ] Record profiling artifacts and the exact benchmark command.
- [ ] Avoid adding a new dependency unless profiling demonstrates a need and the dependency is reviewed.

### T28.2 — Kernel prioritization

- [ ] Prioritize kernels by measured impact and frequency in supported workloads.
- [ ] Establish a correctness fixture and reference output before optimization.
- [ ] Keep unsupported layouts/dtypes outside the optimized capability declaration.
- [ ] Define a minimum material improvement threshold before implementation.
- [ ] Reject optimizations that improve a microbenchmark while materially regressing representative end-to-end workloads.

### T28.3 — Kernel implementation and dispatch

- [ ] Evaluate MatMul blocking/tiling, cache locality, and shape-specific dispatch.
- [ ] Evaluate reductions and elementwise fusion only where profiling supports the change.
- [ ] Evaluate convolution and attention primitives only within existing operator contracts.
- [ ] Optimize SIMD paths only for CPU features detected safely at runtime.
- [ ] Optimize OpenBLAS integration without uncontrolled nested threading or hidden process-wide configuration.
- [ ] Keep Pure Go fallback behavior explicit and testable.

### T28.4 — Numerical and portability conformance

- [ ] Differential-test each optimized kernel against Pure Go using operation-specific absolute/relative tolerances.
- [ ] Cover contiguous, strided, transposed, broadcast, empty, and edge-size cases where the operation contract supports them.
- [ ] Test deterministic behavior where promised.
- [ ] Verify builds/tests on Windows AMD64, Linux AMD64, and Linux ARM64 for relevant paths.
- [ ] Verify optional backends remain optional and default builds do not require BLAS/CGo/vendor libraries.

### T28.5 — Publish reproducible results

- [ ] Update [PERFORMANCE_BASELINES.md](../../public/guides/PERFORMANCE_BASELINES.md) with clean before/after measurements.
- [ ] Include hardware/software metadata, command, sample count, median, dispersion, allocations, and memory.
- [ ] Separate Pure Go, SIMD, and OpenBLAS results; do not combine unlike workloads.
- [ ] Document regressions and unsupported configurations.
- [ ] Run the benchmark smoke jobs and the relevant native CI matrix.

## 4. Non-goals

- Claiming SIMD/OpenBLAS are not implemented.
- Optimizing without a measured bottleneck.
- Comparing results collected on different hardware as if they were controlled.
- Sacrificing reference correctness for a benchmark score.
- Treating host-memory reference kernels as accelerator performance.

## 5. Exit criteria

- Clean baselines are reproducible by another contributor.
- Each accepted optimization has a measured before/after result on a representative workload.
- Numerical parity and relevant platform checks pass.
- No default dependency on optional BLAS or accelerator SDKs is introduced.
- Public performance claims are limited to the exact tested hardware, workload, and configuration.

## 6. Evidence record

Record commit SHA, benchmark command, machine snapshot, backend/build tags, workload, samples, median/dispersion, allocations, correctness comparison, and CI run URLs.

A task-plan commit does not constitute a performance result.
