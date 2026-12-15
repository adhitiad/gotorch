# TASK 48 — T48.5 Re-qualification: Clean-tree vs Pinned PyTorch (2026-12-15)

> **Status:** Partial per lane. Clean-tree sessions executed on host idle
> (CPU ~11–20%), branch `main` @ `4b05ed4`, clean tree (`git_dirty=false`).
> Gate TASK_12: Pass = Go best supported median ≤ PyTorch eager median
> (same stratum, CV ≤20% both sides, ≥2 clean sessions for Pass).
> Anything else = Partial/Blocked with measured factor.

## 1. Environment and protocol

Identical pins to T44.3/T44.4: torch 2.15.0+cpu, eager, 1T, 5 samples,
target 0.2 s. Go: go1.27.4 windows/amd64, GOMAXPROCS=1, CGO_ENABLED=0,
GOAMD64=v1. OpenBLAS DLL pinned (SHA-256 `0486735c359a67419d8832e3c40e2837f8762baebcdf4b62d3b18c91f9ece12e`).
SIMD build (`GOEXPERIMENT=simd`) available (AVX2 detected).

Go benchmarks: `BenchmarkCPUElementwise`, `BenchmarkCPUElementwiseUnary`,
`BenchmarkCPUReduction`, `BenchmarkCPUNeuralNetwork`,
`BenchmarkCPUOpenBLASMatMul`, `BenchmarkCPUComparativeMatMul`.
PyTorch harness: `pytorch_benchmark.py` workloads elementwise-add-n65536,
elementwise-relu-n65536, reduction-sum-n1048576, matmul-n64, matmul-n256,
mlp-forward-batch1.

Artefak:
- `tools/gotorch-benchmark/inputs-t48/clean-g-pytorch-1t.json` (PyTorch 1T)
- `tools/gotorch-benchmark/inputs-t48/clean-a-1t-*, clean-b-1T-*` (matmul 1T)
- `tools/gotorch-benchmark/inputs-t48/clean-c-4T-*, clean-d-4T-*` (matmul 4T)
- Go elementwise/reduction/MLP: run inline below

## 2. Results — Go best supported vs PyTorch eager (1T)

### Go medians (5×200ms, clean tree, this session)

| Workload | Config | median ns/op | CV |
|---|---|---|---:|
| add f32 n=65536 | purego-reference (default) | 119.946 | 1,55% |
| relu f32 n=65536 | archsimd-cpu (SIMD) | 22.383 | 8,30% |
| sum f32 n=1048576 | purego-reference | 776.932 | 1,22% |
| mlp-forward batch=1 | purego-reference | 16.892 | 2,75% |
| matmul-256 f32 | openblas-cpu (w4t4) | 337.262 | 1,29% |
| matmul-64 f32 | openblas-cpu (w1t1) | 13.075 | — |

### PyTorch medians (5 samples, 1T, this session + T48.3 clean-a/b)

| Workload | median ns/op | CV |
|---|---|---:|
| add f32 n=65536 | 11.892 | 5,55% |
| relu f32 n=65536 | 8.254 | 4,72% |
| sum f32 n=1048576 | 106.131 | 7,32% |
| mlp-forward batch=1 | 25.872 | 2,49% |
| matmul-256 f32 | 343.401 | 0,55% |
| matmul-64 f32 | 8.479 | 0,75% |

### Comparison and verdicts (1T)

| Workload | Go | PyTorch | Factor | CV OK both? | Go ≤ PyTorch? | Verdict |
|---|---|---|---|---|---|---|
| elementwise-add f32 n=65536 | 119.946 µs | 11.892 µs | ~10,1× behind | Yes | No | **Partial** |
| elementwise-relu f32 n=65536 | 22.383 µs | 8.254 µs | ~2,71× behind | Yes | No | **Partial** |
| reduction-sum f32 n=1048576 | 776.932 µs | 106.131 µs | ~7,3× behind | Yes | No | **Partial** |
| mlp-forward batch=1 | 16.892 µs | 25.872 µs | 0,65× (Go **faster**) | Yes | Yes | **Pass** (1 session, needs 2nd) |
| matmul-256 f32 1T | 337.262 µs | 343.401 µs | ~0,98× | Yes | Yes | **Pass** (2 sessions: clean-a, clean-b) |
| matmul-64 f32 1T | 13.075 µs | 8.479 µs | ~1,54× behind | Yes | No | **Partial** |

### 4T stratum (from T48.3 clean-c/d)

| Workload | Go | PyTorch | Factor | Verdict |
|---|---|---|---|---|
| matmul-256 f32 4T | 149.159 µs | 152.549 µs | ~0,98× | **Pass** (2 sessions: clean-c, clean-d) |
| matmul-64 f32 4T | 26.961 µs | 8.649 ms (Torch CV unstable) | — | **Blocked** (Torch n64 4T CV not stable) |

### KV decode lane (from T48.5 KV audit, `19ef0ea`)

| Config | median ms/step | CV | vs PyTorch | Verdict |
|---|---|---|---|---|
| Go SIMD decode | 66,2 / 66,4 | ≤20% ✓ | 1,78× behind | **Partial** |
| PyTorch eager 1T | 37,16 / 37,42 | ≤20% ✓ | — | — |

## 3. Remaining for full Pass claims

| Lane | Status | Missing |
|---|---|---|
| mlp-forward batch=1 | **Pass candidate** (Go faster) | 2nd clean session to confirm |
| matmul-256 1T / 4T | **Pass** (2 sessions done) | — |
| KV decode | **Partial** (1,78× behind) | Clean-tree rerun on idle host (owner decision) |
| elementwise-add/relu | **Partial** | — |
| reduction-sum | **Partial** | — |
| full-forward step | No data | Benchmark + PyTorch run needed |
| Burn/Candle secondary | Not done | Frameworks not installed locally |

## 4. Notes

- SIMD backend for add (archsimd-cpu) is ~6× faster than reference
  (~19.5 µs vs ~120 µs) but CV 21,17% fails the ≤20% gate on this host.
  Default reference build (119,946 µs, CV 1,55%) is used for the verdict.
- SIMD relu (22,383 µs, CV 8,30%) is ~10× faster than reference
  (240,518 µs) and passes the CV gate; used as best supported.
- MLP only runs on reference backend (`BenchmarkCPUNeuralNetwork` hardcodes
  `NewReferenceCPUBackend()`), so no SIMD variant exists.
- Two sessions required for every claimed Pass per TASK_12. Matmul-256
  already has 2 sessions per stratum (clean-a/b for 1T, clean-c/d for 4T).
  MLP has 1 session; a 2nd clean session is needed before claiming Pass.

## 5. Verification

- `go test ./src/compute ./src/nn ./src/transformer ./src/inference ./src/compiler ./src/nncompile -count=1` PASS
- `go vet` PASS
- Cross-builds CGO_ENABLED=0: windows/amd64, linux/amd64, linux/arm64 PASS
- gofmt clean
