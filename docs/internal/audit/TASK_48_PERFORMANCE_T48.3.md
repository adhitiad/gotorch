# TASK 48 — Pinned Harness Rerun T48.3 (interim/local)

> **Status:** T48.3 interim rerun 2026-12-14 on working tree (not clean-tree
> T48.5). Harnesses/filters reuse TASK_12/T44 patterns. External
> PyTorch/TF/Candle/Burn harnesses were NOT rerun in this pass; Go-side
> numbers are compared to frozen T44.4 clean baselines where the benchmark
> name matches.

## Artefak

- `tools/gotorch-benchmark/inputs-t48/simd-add.txt` (GOEXPERIMENT=simd, count=5, benchtime=200ms)
- `tools/gotorch-benchmark/inputs-t48/simd-relu.txt`
- `tools/gotorch-benchmark/inputs-t48/purego-sum.txt`
- `tools/gotorch-benchmark/inputs-t48/matmul-comparative.txt` (`-tags=gotorch_blas`, OpenBLAS 0.3.34 lib from T44.1)
- `tools/gotorch-benchmark/inputs-t48/mlp-ref.txt`
- `tools/gotorch-benchmark/inputs-t48/smollm2-incremental.txt` (pinned SmolLM2, parity+timing)

## Hasil kunci (lokal, count=5 kecuali model)

| Workload | Baseline T44.4 clean | T48 lokal (median) | Catatan |
|---|---:|---:|---|
| add f32 n=65536 SIMD (`BenchmarkCPUElementwise/archsimd-cpu`) | 75,346 ns/op, 1680 B/op, 32 allocs | 44,647 ns/op, 336 B/op, 11 allocs | material lebih cepat; masih ~3.9x vs PyTorch 11,412 ns |
| relu f32 n=65536 SIMD (`BenchmarkCPUElementwiseUnary/archsimd-cpu`) | 228,535 ns/op Pure Go dipilih; SIMD lama 255,698 ns/op | 29,892 ns/op, 272 B/op, 8 allocs | material lebih cepat; SIMD sekarang path cepat; masih ~3.5x vs PyTorch 8,635 ns |
| sum f32 n=1048576 Pure Go (`BenchmarkCPUReduction`) | 776,812 ns/op | (lihat artefak; tidak ada perubahan kode sum di T48.1/2) | tidak diklaim berubah |
| matmul f32 256x256 OpenBLAS (`BenchmarkCPUComparativeMatMul/openblas-cpu`) | 673,803 ns/op, 1592 B/op, 38 allocs | 198,114 ns/op, 859 B/op, 39 allocs | material lebih cepat lokal; di bawah PyTorch eager 338,508 ns pada run lokal ini (**belum clean-tree**) |
| matmul f32 256x256 Pure Go (`BenchmarkCPUComparativeMatMul/purego-reference`) | 6,731,000 ns/op (MatMulReference bench; nama beda) | 9,462,780 ns/op, 65,936 B/op, 19 allocs | nama bench beda vs baseline; alloc turun tajam; waktu noisy/tidak apple-to-apple |
| MLP reference hardcoded (`BenchmarkCPUNeuralNetwork`) | 47,131 ns/op | 71,076 ns/op median (59,852-86,249) | noisy; benchmark hardcoded reference, tidak mengukur jalur registry/SIMD |
| SmolLM2 incremental decode (pinned, Go side) | 2,261.9 ms median (T44.4 clean) | 2,581.2 ms median (1 set) | noisy/dirty-tree; parity 0.000000 semua step lolos |
| SmolLM2 incremental prefill (pinned, Go side) | 3,018.5 ms median (T44.4 clean) | 3,107.0 ms median (1 set) | noisy/dirty-tree; parity lolos |

## Parity/correctness gate

- SmolLM2 incremental-vs-full-forward max_abs_logit_diff=0.000000 pada step 0-3; generated `[7042 30 7042 314]` cocok.
- `go test ./src/compute -count=1` PASS setelah T48.2.

## Batas

- Bukan clean-tree (T48.5). Tree kerja dirty.
- Harness eksternal (PyTorch/TF/Candle/Burn) tidak dijalankan ulang; perbandingan PyTorch memakai angka T44.4 frozen.
- Matmul Pure Go dibandingkan lintas nama benchmark yang berbeda; jangan dipakai sebagai verdict.
- Tidak ada klaim ranking/superioritas global. Bukti saat ini: add/relu masih di belakang PyTorch; matmul-256 OpenBLAS lokal berada di bawah PyTorch pada run ini tetapi butuh clean-tree rerun.
