# TASK 12 Audit — T12.5 External Framework Comparison

> Date: 2026-12-07
> Scope: TASK_12 / T12.5 external comparison: isolated PyTorch eager and `torch.compile` harness, pinned versions, equivalent workloads, compile/warm-up costs, CPU/GPU separation, optional Rust frameworks, failed-case publication, license isolation.
> Status: T12.5 complete for CPU on the reference host. Headline: PyTorch eager is faster than every GoTorch path measured on every paired workload; `torch.compile` (Inductor CPU) is mostly unavailable on this Windows host (section 3). No framework-superiority claim is made from single-host CPU microbenchmarks.

Classification: Kanonik TASK.md: TASK_12 workstream row / TASK_12.md: T12.5 / Off-task: none.

## 1. Harness and pinning

Isolated harness: `tools/pytorch-benchmark/` (`pytorch_benchmark.py`, `requirements.txt`, `README.md`, retained `results.json`). It is outside the Go module, never imported by Go code or CI, and PyTorch is a runtime-only locally installed dependency (BSD-style license; not vendored or redistributed — only the new harness glue code lives in this repo).

| Aspect | Recorded reference environment |
|---|---|
| Python | 3.14.5 |
| PyTorch | 2.12.0+cpu (`requirements.txt` pin + CPU wheel index) |
| Device | CPU only (`cuda_available=false` in results JSON); no GPU comparison is claimed or implied |
| Threads | `torch.set_num_threads(1)` (recorded in JSON) |
| Host | Windows AMD64 reference host, AMD Ryzen 5 5600G, 12 logical CPUs, Go 1.27.4 for the Go side |
| Method | Correctness verified before timing (float64 references for exact workloads); 10 warm-ups; 5 samples, adaptive reps toward 200 ms/sample; medians + CV% + raw samples in JSON (schema `pytorch-benchmark/1`) |
| Compile accounting | First compiled call timed separately as `compile_time_s`, then warm-up, then steady-state samples |

## 2. Paired results (same host, same session window, threads=1)

Go numbers are medians of count=3 at 100 ms from this session's paired runs (default build for Pure Go; `GOEXPERIMENT=simd` build for SIMD, same-file pairs where noted). Run-to-run variance on this host is large for the Pure Go elementwise path (add n=65536 measured 1.75M ns/op inside the SIMD-build run vs 4.01M in the default-build run), so ratios are approximate and same-file pairings are marked.

| Workload | Go Pure Go | Go SIMD (staged) | PyTorch eager | PyTorch compile |
|---|---:|---:|---:|---:|
| elementwise-add f32 n=65536 | 4,007,522 | 1,239,560 (1,745,611 Pure Go same file) | 11,304 | FAILED (see §3) |
| elementwise-relu f32 n=65536 | 1,456,564 | 1,828,613 (1,739,995 Pure Go same file) | 8,229 | FAILED |
| reduction-sum f32 n=1,048,576 | 37,794,433 | n/a (benchmark is reference-only) | 104,841 (CV 18.5%) | FAILED |
| matmul f32 64×64 | 225,959 | n/a at n=64 (comparative sizes 32/128/256) | 9,198 | 35,522 (compile 0.22 s) |
| matmul f32 256×256 | 9,510,733 (comparative series) | 8,010,264 | 337,718 | 394,540 (compile 0.11 s) |
| mlp-forward batch1 (64→64→10) | 74,103 | n/a (model-level benchmark is reference-only) | 28,388 | FAILED |
| decoder-forward seq64 (hidden256/4L) | 752,832,400 | n/a | 7,116,169 | FAILED |

Equivalence classes: add/relu/sum/matmul/mlp are exact-math comparisons (identical shapes/dtypes/inputs pattern; MLP verified against manual matmul+bias+relu). The decoder workload is **shape-equivalent-approximate**: a minimal pre-norm GPT in PyTorch (learned positions, GQA-expanded attention, GELU MLP) vs GoTorch's RoPE decoder-only model — same tensor shapes at the boundary, not the same architecture internals, and Go's number additionally includes per-forward tape/variable creation. Do not quote the decoder ratio as a like-for-like kernel comparison.

Interpretation, stated plainly:

- PyTorch eager beats the Go Pure Go reference by large factors on elementwise/reduction (storage-contract-bound scalar path) and by ~25× on 64×64 matmul (vendor BLAS vs scalar). Against Go's **SIMD staged** path the gap remains large for elementwise (torch 11.3 µs vs Go SIMD 1.24 ms at n=65536) because the Go SIMD backend stages through byte storage (read+decode+write per call, T12.1 measured staging ≈71% of staged relu time) while torch operates directly on contiguous tensor storage.
- For matmul256, torch eager (337,718 ns) vs Go SIMD (8,010,264 ns) is a vendor-BLAS vs naive-SIMD comparison; the like-for-like Go pairing is the OpenBLAS path, which was **not** measured on this host (no local OpenBLAS library; the CI OpenBLAS job on Linux measured different hardware and must not be paired numerically with these numbers).
- MLP forward is the closest pairing (28,388 vs 74,103 ns, ≈2.6×): both dispatch per-op kernels on contiguous tensors; the Go number additionally carries compute-dispatch/storage overhead per op.
- `torch.compile` steady-state was **slower** than eager for both matmul sizes measured (35,522 vs 9,198 at n=64; 394,540 vs 337,718 at n=256), before adding compile time (0.22 s / 0.11 s). At these tiny sizes compile overhead dominates any codegen benefit; no compile benefit is claimed.

## 3. Failed and unsupported cases (published, per checklist)

All recorded in `tools/pytorch-benchmark/results.json` with error text:

- `torch.compile` (Inductor CPU codegen) **failed for elementwise-add, elementwise-relu, reduction-sum, mlp-forward, and decoder-forward** on this Windows host: Inductor's compiler probe requires MSVC `cl` (absent); with `CC=gcc` it probes `g++ /help`, which exits non-zero on this MinGW g++. Generated-kernel workloads therefore have no compile-mode numbers here. Only matmul compiled (extern BLAS path, no generated kernel needed).
- **GPU: not measured.** `torch.cuda.is_available()` is false; there is no CUDA toolkit/device on the reference host. CPU and GPU results are kept separate by construction — no GPU number exists in this audit.
- **Burn/Candle (Rust): not run.** Optional per the checklist; no Rust harness was built in this change. This is recorded as an explicit non-goal of this session, not evidence about those frameworks.
- Go-side unpaired sizes: Go reference matmul benchmark tops out at n=64 (256 exists only in comparative/SIMD/OpenBLAS series); Go SIMD reduction has a backend but no benchmark series (T12.1 residual).

## 4. Commands run and raw evidence

```powershell
py tools\pytorch-benchmark\pytorch_benchmark.py --output tools\pytorch-benchmark\results.json
$env:GOEXPERIMENT='simd'; go test ./src/compute -run '^$' -bench 'BenchmarkCPUElementwise|BenchmarkCPUElementwiseUnary|BenchmarkCPUComparativeMatMul' -benchtime=100ms -count=3 -benchmem
go test ./src/compute -run '^$' -bench 'BenchmarkCPUElementwise|BenchmarkCPUElementwiseUnary|BenchmarkCPUReduction|BenchmarkCPUMatMulReference|BenchmarkCPUModelLevel' -benchtime=100ms -count=3 -benchmem
go test ./src/transformer -run '^$' -bench 'BenchmarkDecoderOnlyPrefill' -benchtime=100ms -count=1 -benchmem
```

Raw Go outputs retained locally for this session (`t12_5_go_compute.txt`, `t12_5_go_simd.txt`, `t12_5_go_decoder.txt` under the session temp directory); the PyTorch raw data is retained in-repo at `tools/pytorch-benchmark/results.json` (schema `pytorch-benchmark/1`, captured 2026-12-07T06:28:28Z).

## 5. T12.5 checklist status

- [x] Build isolated reference harness for PyTorch eager and `torch.compile` versions. (`tools/pytorch-benchmark/`, both modes; compile failures recorded per workload.)
- [x] Pin PyTorch, CUDA/CPU libraries, drivers, Python dependencies, and model revisions. (`requirements.txt` pin torch==2.12.0+cpu; environment block in results JSON records Python/torch/OS/threads/CUDA availability. No GPU driver exists on this host to pin — declared in section 3. Model "revisions": workloads are seeded constructions defined in the harness, versioned with the script.)
- [x] Use equivalent operator/model implementations, not dissimilar workloads. (Exact-math workloads verified against float64 references; decoder labeled shape-equivalent-approximate in every record.)
- [x] Record compile and warm-up cost, and separate CPU/GPU tests. (`compile_time_s` per compiled workload; warm-ups excluded from samples; CPU-only execution with CUDA absence recorded — no GPU numbers exist to mix.)
- [x] Optionally include Burn/Candle as Rust comparison without implying GoTorch is a Rust framework. (Not run; declared non-goal for this session in section 3. The toggle is optional in the checklist text.)
- [x] Publish failed/unsupported cases, not only successful fast cases. (Inductor compiler-probe failures, GPU absence, and unpaired Go sizes are in section 3 and in the results JSON.)
- [x] Review licenses and avoid bundling external benchmark frameworks in GoTorch core. (PyTorch is runtime-only and not vendored; harness is outside the Go module; see `tools/pytorch-benchmark/README.md`.)

Acceptance met: no public comparative chart is published from this work — the numbers live in an internal audit and a raw JSON artifact with scripts/configs/correctness checks attached, and the public-facing summary (T12.7) carries the same caveats. Any future public chart must be regenerated from these retained artifacts.
