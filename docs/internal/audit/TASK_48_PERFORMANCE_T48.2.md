# TASK 48 — Matmul/Alloc Hot Path T48.2

> **Status:** T48.2 implemented and locally verified 2026-12-14 (not a
> clean-tree rerun). Reference remains the correctness oracle.

## Perubahan

- `src/compute/staged_matmul_typed.go` (baru): matmul rank-2 contiguous
  float32/float64 memakai direct typed view untuk input dan output ketika
  tersedia; akumulasi float32 tetap float64 (identik dengan jalur staging
  lama). Menghilangkan staging `[]float64` penuh untuk input/output pada
  jalur direct.
- `src/compute/staged_reference.go`: `executeMatMulContiguous` mencoba
  jalur typed dulu, fallback ke jalur staging lama.
- `src/compute/simd_backend.go`: direct-output untuk matmul SIMD (float32/64)
  saat output view tersedia dan tidak overlap input.
- (Dari T48.1, terukur bersamaan) `src/compute/blas_backend_openblas.go`:
  direct-output GEMM.

## Before/after (lokal, host sama)

| Benchmark | Sebelum | Sesudah | Delta |
|---|---:|---:|---:|
| Pure Go matmul f32 256x256 (`BenchmarkCPUComparativeMatMul`, `GOEXPERIMENT=simd`) | 10.02-11.47 ms/op, 1,638,803 B/op, 22 allocs | 8.84-10.36 ms/op (median ~8.95ms), 65,936 B/op, 19 allocs | -96% B/op, -14% allocs, waktu modest (~10-15%) |
| OpenBLAS matmul f32 256x256 (`-tags=gotorch_blas`, lib T44.1) | 673,803 ns/op, 1592 B/op, 38 allocs (T44.4 clean) | 183,188-201,596 ns/op, 858 B/op, 39 allocs (3 sampel lokal) | ~3.5x lebih cepat, -46% B/op |
| SIMD matmul f32 256x256 | 8.48-9.32 ms/op, 264,752 B/op, 22 allocs (sebelum direct-output) | 8.47-9.32 ms/op (noise), direct-output aktif saat view tersedia | alloc path berkurang; algoritma tetap bottleneck |
| MLP reference benchmark (`BenchmarkCPUNeuralNetwork`, hardcoded ref) | 47,131 ns/op (T44.4 clean) | 59,852-86,249 ns/op (lokal noisy) | tidak konklusif; benchmark ini tidak memakai jalur registry/SIMD |

## Catatan

- Peningkatan OpenBLAS matmul lokal membawa angka di bawah PyTorch eager
  338,508 ns/op (T44.4) untuk workload ini, tetapi ini **belum clean-tree
  rerun T48.5** dan belum diklaim sebagai kemenangan.
- Bottleneck tersisa untuk Pure Go/SIMD matmul 256 adalah algoritma scalar
  O(n^3) (bukan staging). Perbaikan lebih lanjut butuh blocking/packing
  atau tetap mengandalkan OpenBLAS untuk jalur besar.
- MLP end-to-end perlu diukur lewat jalur registry/selector (bukan benchmark
  hardcoded reference) untuk melihat efek SIMD relu/add yang sudah cepat.

## Verifikasi

- `gofmt` file berubah.
- `go test ./src/compute -run 'TestReferenceMatMul|TestBatchedMatMul|TestSIMDMatMul' -count=1` PASS.
- `go test ./src/compute -count=1` PASS.

## Post-review fix (2026-12-14)

- Fixed alias-safety bug: typed contiguous matmul direct path now falls back when output storage overlaps input storage (direct read/write overlap could corrupt unread inputs). Old staged path remains the safe fallback. See `src/compute/staged_matmul_typed.go`.
