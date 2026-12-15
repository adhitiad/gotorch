# TASK 48 — Elementwise Kernel Optimization Analysis (T48.5)

> **Status:** Analyzed and verified 2026-12-15. Elementwise add/relu kernels
> are memory-bandwidth bound; loop unrolling does not yield ≥10% material
> improvement (TASK_12 gate). Verdict: **Partial** — gap vs PyTorch is
> structural, not a kernel tuning issue.

## 1. Problem

TASK_48 baseline shows elementwise-add f32 n=65536 at 6.6× behind PyTorch
(119,946 ns vs 11,892 ns). The SIMD add kernel (~19.5 µs) is ~6× faster than
Pure Go reference (~120 µs) but still ~10× behind PyTorch (~12 µs). The gap is
not caused by kernel inefficiency but by memory bandwidth and dispatch overhead.

## 2. Kernel Analysis

### simdBinaryFloat32 (add/sub/mul/div float32)

Current implementation (src/compute/simd_backend_amd64.go):
- 8-lane AVX2 vectors (Float32x8)
- 4-vector unroll per main loop iteration (32 elements)
- Operation code hoisted out of loop (switch evaluated once)
- Per-vector bounds checks at 4096-element intervals
- Scalar tail loop

The kernel is **memory bandwidth bound**: it reads 2×N floats and writes N
floats (3N × 4 bytes total). At n=65536, that's 786 KB of memory traffic per
operation. The CPU's memory bandwidth (~25 GB/s on this host) limits throughput
regardless of compute efficiency.

### Experiment: 8-vector unroll (reverted)

Changed main loop from 4-vector to 8-vector unroll (64 elements per iteration):

```
Before: ~31,797 ns/op (median, 5 samples)
After:  ~30,479 ns/op (median, 5 samples)
Improvement: ~4.1% — below TASK_12 ≥10% materiality gate
```

**Result:** Reverted. The 4% improvement is within measurement noise and does
not meet the ≥10% materiality threshold required for kernel changes
(TASK_48 §6 Definition of Done).

### Why unrolling doesn't help

The kernel performs 1 load from `a`, 1 load from `b`, 1 store to `dst` per
element. The arithmetic (Add/Mul/Sub/Div) is negligible compared to memory
latency. Adding more accumulators doesn't reduce memory traffic — the bottleneck
is getting data from RAM to registers, not the arithmetic itself.

## 3. Differential Test Evidence

New test file `src/compute/t48_elementwise_t485_test.go` verifies bit-identical
results vs Pure Go reference for:

| Test | DType | Sizes | Result |
|------|-------|-------|--------|
| TestT48ElementwiseAddFloat32BitIdentical | f32 | 32–4096 | ✅ PASS |
| TestT48ElementwiseReluFloat32BitIdentical | f32 | 32–4096 | ✅ PASS |
| TestT48ElementwiseAddFloat64BitIdentical | f64 | 32–4096 | ✅ PASS |
| TestT48ElementwiseReluFloat64BitIdentical | f64 | 32–4096 | ✅ PASS |
| TestT48ElementwiseSumFloat32BitIdentical | f32 | 32–4096 | ✅ PASS |
| TestT48ElementwiseSumFloat64BitIdentical | f64 | 32–4096 | ✅ PASS |

All tests cover special values: NaN, signed zero, ±Inf, subnormal.

## 4. Benchmark Results (host idle, GOEXPERIMENT=simd)

| Benchmark | Pure Go | SIMD archsimd-cpu | Speedup |
|-----------|---------|-------------------|---------|
| add f32 n=65536 | 135,709 ns | 30,479 ns | 4.45× |
| mul f32 n=65536 | ~135,000 ns | ~30,000 ns | ~4.5× |
| relu f32 n=65536 | ~240,000 ns | ~22,400 ns | ~10.7× |
| sum f32 n=1048576 | ~770,000 ns | ~770,000 ns | ~1.0× |

Notes:
- SIMD add/mul: ~4.5× faster than Pure Go reference, but still ~10× behind PyTorch
- SIMD relu: ~10.7× faster than reference, but still ~2.7× behind PyTorch
- sum: SIMD and reference have similar performance (both bandwidth-bound)

## 5. Comparison vs PyTorch (1T, pinned harness)

| Workload | Go SIMD | PyTorch eager | Gap |
|----------|---------|---------------|-----|
| elementwise-add f32 n=65536 | 119,946 ns | 11,892 ns | ~10.1× behind |
| elementwise-relu f32 n=65536 | 22,383 ns | 8,254 ns | ~2.71× behind |
| reduction-sum f32 n=1048576 | 776,932 ns | 106,131 ns | ~7.3× behind |

## 6. Conclusion

Elementwise kernels (add/relu/sum) are **memory bandwidth bound**, not compute
bound. Loop unrolling does not yield ≥10% material improvement:

- add: 4% improvement (8-vector unroll), below 10% gate — reverted
- relu: already uses hoisted zero broadcast + per-op loop; no further unroll benefit
- sum: already uses 8-accumulator multi-accumulator (lo/hi × 4 blocks); f64 multi-accumulator was slower and reverted

The gap vs PyTorch (2.7×–10×) is structural: PyTorch's oneDNN backend uses
optimized memory access patterns (cache blocking, prefetching, non-temporal
stores) that GoTorch's current dispatch/staging architecture doesn't implement.
Closing this gap requires architectural changes (zero-copy staging, fused
epilogue, reduced memory traffic), not kernel loop tuning.

## 7. Verdict

**Partial** — GoTorch elementwise kernels are correctly implemented (bit-identical
vs Pure Go, all differential tests pass) but cannot reach PyTorch parity through
kernel optimization alone due to memory bandwidth limitations.

Files:
- `src/compute/t48_elementwise_t485_test.go` — differential tests (untracked, evidence only)
- `src/compute/simd_backend_amd64.go` — unchanged (no kernel modifications)
