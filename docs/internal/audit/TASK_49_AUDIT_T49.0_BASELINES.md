# TASK_49 T49.0 — Clean-Tree Baselines (Read-Only)

> **Status:** Draft — read-only audit artifact. Baselines linked from TASK_48 / T48.5; no new measurements taken by this audit.
> **Dependency gate:** T49.1–T49.6 performance tuning must wait for clean TASK_48 T48.5 decision. T49.0 baseline recording is read-only and unblocked.
> **Baseline source:** `docs/internal/audit/TASK_48_REQUA_T48.5.md` (T48.5 re-qualification, 2026-12-15) and `docs/public/guides/PERFORMANCE_BASELINES.md` (TASK_28 clean before/after).

## 1. Environment and protocol (pinned, identical to T48.3/T48.4/T48.5)

| Field | Value |
|---|---|
| Host OS | Microsoft Windows 10.0.28000 |
| Go version | go1.27.4 windows/amd64 |
| CPU | AMD Ryzen 5 5600G with Radeon Graphics |
| Logical processors | 12 |
| GOOS / GOARCH | windows / amd64 |
| GOAMD64 | v1 |
| GOEXPERIMENT | unset (reference); `simd` for SIMD runs |
| CGO_ENABLED | 0 |
| OpenBLAS DLL | SHA-256 `0486735c359a67419d8832e3c40e2837f8762baebcdf4b62d3b18c91f9ece12e` |
| GOMAXPROCS | 1 (T48.5 session) |
| AVX2 | Detected (SIMD build available) |
| Collector settings | 200ms benchtime, 5 samples |
| Tree state | `git_dirty=false` (clean tree) |
| Branch | `main` @ `4b05ed4` (T48.5 session) |

## 2. Go best supported vs PyTorch eager (1T stratum)

Source: `docs/internal/audit/TASK_48_REQUA_T48.5.md` §2

| Workload | Go config | Go median ns/op | Go CV | PyTorch median ns/op | PyTorch CV | Factor | T48.5 Verdict |
|---|---|---|---|---|---|---|---|
| add f32 n=65536 | purego-reference | 119,946 | 1.55% | 11,892 | 5.55% | ~10.1× behind | Partial |
| relu f32 n=65536 | archsimd-cpu (SIMD) | 22,383 | 8.30% | 8,254 | 4.72% | ~2.71× behind | Partial |
| sum f32 n=1,048,576 | purego-reference | 776,932 | 1.22% | 106,131 | 7.32% | ~7.3× behind | Partial |
| mlp-forward batch=1 | purego-reference | 16,892 | 2.75% | 25,872 | 2.49% | 0.65× (Go faster) | Pass candidate (needs 2nd clean session) |
| matmul-256 f32 1T | openblas-cpu (w4t4) | 337,262 | 1.29% | 343,401 | 0.55% | ~0.98× | Pass (2 sessions: clean-a, clean-b) |
| matmul-64 f32 1T | openblas-cpu (w1t1) | 13,482 | 17.48% (15 samples, 3 sessions) | 8,479 | 0.75% | ~1.59× behind | Partial |

### 4T stratum (from T48.3 clean-c/d + clean-j/k PyTorch 4T n=64)

| Workload | Go median ns/op | Go CV | PyTorch median ns/op | PyTorch CV | Factor | T48.5 Verdict |
|---|---|---|---|---|---|---|
| matmul-256 f32 4T | 149,159 | ≤20% | 152,549 | ≤20% | ~0.98× | Pass (2 sessions: clean-c, clean-d) |
| matmul-64 f32 4T | 13,190 | 4.63% (15 samples) | 8,838 | 4.53% (6 sessions) | ~1.49× behind | Partial |

## 3. KV decode lane (from T48.5 KV audit, commit `19ef0ea`)

| Config | median ms/step | CV | vs PyTorch | Verdict |
|---|---|---|---|---|
| Go SIMD decode | 66.2 / 66.4 | ≤20% ✓ | 1.78× behind | Partial |
| PyTorch eager 1T | 37.16 / 37.42 | ≤20% ✓ | — | — |

## 4. Full-forward lanes

| Workload | Go median | PyTorch median | Factor | Verdict |
|---|---|---|---|---|
| full-forward TinyGPT prefill | 103.6 ms | 7.2 ms | ~14.4× behind | Partial |
| full-forward SmolLM2 baseline | — | — | 32× behind (T48.0 frozen) | Partial |

## 5. Burn / Candle secondary (1T, from T37/T43 artifacts)

Source: `docs/internal/audit/TASK_48_REQUA_T48.5.md` §6. Not an aggregate ranking target; secondary comparison lanes only.

| Workload | Go best supported | Burn 0.19.0 | Candle 0.11.1 | Go vs Burn | Go vs Candle |
|---|---|---|---|---|---|
| elementwise-add f32 n=65536 | 119,946 ns | 35,782 ns (CV 0.36%) | 9,731 ns (CV 0.52%) | ~3.4× behind | ~12.3× behind |
| elementwise-relu f32 n=65536 | 22,383 ns | 6,795 ns (CV 1.30%) | 6,477 ns (CV 0.71%) | ~3.3× behind | ~3.5× behind |
| reduction-sum f32 n=1,048,576 | 776,932 ns | 95,085 ns (CV 0.03%) | 38,670 ns (CV 0.74%) | ~8.2× behind | ~20× behind |
| matmul f32 64×64 | 13,075 ns (OpenBLAS) | 15,608 ns (CV 0.09%) | 5,911 ns (CV 0.06%) | 0.84× (Go faster) | ~2.2× behind |
| matmul f32 256×256 | 337,262 ns (OpenBLAS) | 169,521 ns (CV 0.79%) | 297,632 ns (CV 0.11%) | ~2× behind | ~1.13× behind |
| mlp-forward batch=1 | 16,892 ns | 7,997 ns (CV 0.40%) | 2,659 ns (CV 0.05%) | ~2.1× behind | ~6.4× behind |

Note: Burn/Candle use vendor BLAS (oneDNN/Rust backend) for matmul; fair matmul comparison is Go OpenBLAS path. Elementwise/reduction gap larger because Rust frameworks have mature SIMD kernels (rayon + SIMD intrinsics).

## 6. Windows AMD64 collector results (TASK_28 clean before/after)

Source: `docs/public/guides/PERFORMANCE_BASELINES.md` §5 (after run at `21a1ed2`, 2026-12-09T23:56:43Z, clean tree)

| Benchmark | Before ns/op | After ns/op | Δ median | After CV% | After B/op | After allocs/op |
|---|---:|---:|---:|---:|---:|---:|
| BenchmarkArenaAllocateRelease | 12,039 | 12,401 | +3.0% | 3.49 | 112 | 2 |
| BenchmarkBatchConstruction | 12,445 | 12,672 | +1.8% | 14.46 | 560 | 3 |
| BenchmarkCPUElementwise/purego-reference/add/float32/contiguous/n=65536 | 1,769,444 | 1,137,236 | −35.7% | 5.17 | 786,976 | 27 |
| BenchmarkCPUElementwisePeakMemory | 1,338,333 | 1,042,209 | −22.1% | 3.56 | 786,977 | 27 |
| BenchmarkCPUMatMulReference/float32/contiguous/n=8 | 14,755 | 14,008 | −5.1% | 4.60 | 4,752 | 25 |
| BenchmarkCPUMatMulReference/float32/contiguous/n=64 | 245,029 | 261,701 | +6.8% | 6.91 | 164,240 | 25 |
| BenchmarkCPUModelLevel/mlp-small/batch=1/mixed | 53,682 | 53,013 | −1.2% | 5.48 | 83,376 | 132 |
| BenchmarkCPUWorkerScaling/elementwise-add/float32/purego-reference/workers=1 | 1,317,249 | 1,033,195 | −21.6% | 2.55 | 786,979 | 27 |
| BenchmarkCPUWorkerScaling/elementwise-add/float32/purego-reference/workers=4 | 962,797 | 491,378 | −49.0% | 20.04 | 787,336 | 35 |
| BenchmarkCPUWorkerScaling/matmul/float32/purego-reference/workers=1 | 1,325,016 | 1,388,999 | +4.8% | 1.56 | 622,992 | 25 |
| BenchmarkCPUWorkerScaling/matmul/float32/purego-reference/workers=4 | 595,421 | 643,705 | +8.1% | 7.94 | 721,625 | 36 |
| BenchmarkExecutionEngineColdStart | 17,881 | 16,768 | −6.2% | 7.05 | 6,528 | 45 |
| BenchmarkFullCompilePipeline | 105,130 | 97,336 | −7.4% | 2.73 | 52,636 | 739 |
| BenchmarkNewExecutionPlan | 26,419 | 25,511 | −3.4% | 7.89 | 7,632 | 94 |
| BenchmarkParallelFor/chunk=256 | 26,585 | 28,863 | +8.6% | 3.74 | 7,680 | 145 |
| BenchmarkPoolAllocateRelease/size=4096 | 11,849 | 13,055 | +10.2% | 75.42 | 56 | 2 |
| BenchmarkQuantizedMatMul | 487,502 | 536,200 | +10.0% | 6.71 | 92,968 | 43 |
| BenchmarkQuantizeInt8PerTensor | 165,143 | 198,591 | +20.3% | 13.80 | 164,344 | 29 |
| BenchmarkSubmitWait/workers=4 | 12,147 | 13,462 | +10.8% | 4.10 | 440 | 8 |
| BenchmarkTensorCopy | 45,714 | 40,917 | −10.5% | 8.90 | 131,673 | 24 |

### Targeted same-session measurements (outside collector subset, from TASK_28 §6)

| Workload | Before | After | Δ | Notes |
|---|---:|---:|---:|---|
| contiguous reductions mean f32 n=65536 | 2,439,889 ns/op | 283,332 ns/op | −85–88% | — |
| BenchmarkCPUConv2DReference | 31,583,286 ns/op | 1,579,761 ns/op | −95.0% | B/op 1,440 → 231,778 (staging slices removed) |
| decoder prefill Seq256 (attention-dominated) | 3,118,356,000 ns/op | 1,168,542,400 ns/op | −62.5% | allocations unchanged |
| Reference MatMul (control) | within noise | within noise | — | Confirms gains from optimizations, not session drift |

### Regression-gate outcome (TASK_28)

`compare-benchmarks.ps1` (baseline `e6cf7e0` → after `21a1ed2`, both clean, same settings) returned exit **2 (hard regression)** on exactly one row: `BenchmarkSubmitWait/workers=4` +10.83% median at low CV. Diagnosed as non-code regression (scheduler submit/wait latency; runtime synchronization/parking dominated; untouched control rows drift ±10% between sessions). Baseline does not advance on hard failure; row published as known diagnosed non-code regression.

Two further rows documented as inconclusive/warnings: `QuantizeInt8PerTensor` +20.25% (warning band; baseline CV already 20.91%, workload untouched by TASK_28) and `PoolAllocateRelease/size=4096` +10.18% at 75.42% CV (noisy/inconclusive by rule).

## 7. SIMD results (separate configuration, NOT merged with Pure Go)

Source: `docs/public/guides/PERFORMANCE_BASELINES.md` §9 (clean run at `21a1ed2`, `GOEXPERIMENT=simd`, 2026-12-10T00:00:18Z, `git_dirty=false`; host detects AVX2+AES)

| Benchmark (SIMD run) | ns/op (median) | CV% | B/op | allocs/op |
|---|---:|---:|---:|---:|
| BenchmarkCPUElementwise/archsimd-cpu/add/float32/contiguous/n=65536 | 574,898 | 20.84 | 1,573,200 | 17 |
| BenchmarkCPUWorkerScaling/elementwise-add/float32/archsimd-cpu/workers=1 | 586,785 | 15.14 | 1,573,201 | 17 |
| BenchmarkCPUWorkerScaling/elementwise-add/float32/archsimd-cpu/workers=4 | 397,089 | 22.08 | 1,573,528 | 25 |
| BenchmarkCPUWorkerScaling/matmul/float32/archsimd-cpu/workers=1 | 1,606,791 | 1.18 | 393,776 | 26 |
| BenchmarkCPUWorkerScaling/matmul/float32/archsimd-cpu/workers=4 | 555,059 | 7.47 | 394,108 | 34 |

SIMD rows must not be compared against Pure Go reference rows as if same configuration.

## 8. T48.5 verification status

| Check | Result |
|---|---|
| `go test ./src/compute ./src/nn ./src/transformer ./src/inference ./src/compiler ./src/nncompile -count=1` | PASS |
| `go vet` | PASS |
| Cross-builds CGO_ENABLED=0: windows/amd64, linux/amd64, linux/arm64 | PASS |
| gofmt clean | PASS |

## 9. T48.5 verdict summary (all lanes)

| Lane | Stratum | Verdict | Factor vs PyTorch |
|---|---|---|---|
| matmul-256 | 1T | PASS | ~0.98× (Go sama/lebih cepat) |
| matmul-256 | 4T | PASS | ~0.98× (Go sama/lebih cepat) |
| mlp-forward batch=1 | 1T | PASS candidate | 0.65× (Go lebih cepat; needs 2nd session) |
| matmul-64 | 1T | Partial | ~1.59× behind |
| matmul-64 | 4T | Partial | ~1.49× behind |
| elementwise-add | 1T | Partial | ~10.1× behind |
| elementwise-relu | 1T | Partial | ~2.71× behind |
| reduction-sum | 1T | Partial | ~7.3× behind |
| KV decode SmolLM2 | 1T | Partial | ~1.78× behind |
| full-forward TinyGPT | 1T | Partial | ~14.4× behind |
| full-forward SmolLM2 | baseline | Partial | 32× behind |
| Burn/Candle secondary | 1T | Measured | Go 0.84×–20× behind depending on workload |

## 10. Baseline freeze conclusion (T49.0 read-only)

- TASK_48 T48.5 is **not fully closed**: elementwise-add, relu, reduction-sum, matmul-64 (1T and 4T), KV decode, and full-forward are all **Partial**.
- T49.1–T49.6 CPU performance tuning remains **gated** on clean TASK_48 T48.5 final-commit/native-CI decision.
- T49.0 baseline recording is complete as read-only artifact; no new measurements or code changes made.
- Baselines are pinned to TASK_48/T48.5 records; no old numbers edited; new series would be additive only.

---
*T49.0 subtasks status: [x] Inventory complete · [x] Capability matrix drafted · [x] Baselines frozen (linked to TASK_48, read-only while T48.5 pending) · [x] Dispatch/fallback decisions recorded · [x] Duplicated implementations identified*
