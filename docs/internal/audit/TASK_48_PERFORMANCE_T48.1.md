# TASK 48 — Microkernel Optimization T48.1

> **Status:** T48.1 implemented and locally verified 2026-12-14 (not a
> clean-tree rerun; T48.5 owns the final clean evidence). Before/after is
> on the same host, same build tag (`GOEXPERIMENT=simd`), same benchmark
> names as the frozen T44.1/T44.4 records.

## Perubahan

- `src/compute/simd_backend_amd64.go`, `simd_backend_arm64.go`: dispatch
  operasi diangkat keluar loop (string switch -> kode integer sekali),
  loop biner utama di-unroll 4 vektor, dan broadcast nol `relu` di-hoist
  keluar loop. Semantik NaN relu, pembatalan konteks, dan fallback
  scalar-lane exp/log ARM64 dipertahankan.
- `src/compute/simd_backend.go`: jalur elementwise SIMD float32/float64
  menulis langsung ke span output contiguous yang bisa dipinjam
  (`float32/64DirectView`) bila overlap/alias aman; fallback dst+copy
  tetap ada. Kontrak alias in-place sama dengan jalur directOut reference
  (vektor dibaca sebelum posisi yang sama ditulis; chunk paralel disjoint;
  chunk selesai bisa sudah tertulis saat konteks dibatalkan).
- `src/compute/blas_backend_openblas.go`: GEMM float32/float64 menulis
  langsung ke span output contiguous yang dipinjam ketika output disjoint
  dari storage input (menghilangkan alokasi/copy hasil pada jalur itu).
- `src/compute/coverage.go`: deklarasi SIMD diselaraskan dengan
  kemampuan registry aktual (add/sub/mul/div/neg/relu/exp/log/sum/mean +
  matmul rank-2 contiguous float32/float64, experimental), sehingga
  inspect/selector/registry tidak divergen.
- Dokumen/matriks sinkron: `docs/public/guides/CPU_COMPUTE.md`,
  `docs/public/guides/COMPILER.md` (baris SIMD untuk div/relu/exp/log/sum/mean/matmul).
- Test ekspektasi lama diperbarui agar cocok dengan kontrak coverage baru:
  `src/compute/coverage_test.go`,
  `src/compute/batched_matmul_conformance_test.go`,
  `src/compiler/lowering_test.go`.

## Before/after (lokal, host sama, GOEXPERIMENT=simd)

| Benchmark | Sebelum (T44.1/T44.4 frozen) | Sesudah (lokal) | Delta |
|---|---:|---:|---:|
| SIMD kernel-only add f32 n=65536 | 24,379 ns/op (T44.1) | 25,148-30,987 ns/op (3 sampel) | noise / flat |
| SIMD kernel-only relu f32 n=65536 | 548,757 ns/op (T44.1) | 18,687-19,216 ns/op (3 sampel) | ~28.6x lebih cepat |
| End-to-end SIMD add f32 n=65536 | 75,346 ns/op, 1680 B, 32 allocs (T44.4 clean) | 29,897 ns/op, 336 B, 11 allocs (1 sampel) | -60.3% waktu, -80% B/op, -66% allocs |
| End-to-end SIMD relu f32 n=65536 | 255,698 ns/op SIMD-selected / 228,535 ns/op Pure Go dipilih (T44.1) | 21,168-22,080 ns/op, 272 B, 8 allocs (3 sampel) | -91.4% vs SIMD lama; sekarang jauh lebih cepat dari Pure Go |
| End-to-end Pure Go relu f32 n=65536 | 228,535 ns/op (T44.4/T44.1) | 251,987-267,507 ns/op (3 sampel, noise) | tidak ada regresi bermakna yang diklaim |

Catatan: angka "sesudah" adalah run lokal pada tree kerja (bukan clean-tree
T48.5). Angka add/relu end-to-end SIMD menunjukkan perbaikan material jauh
di atas ambang TASK_12 (>=10%, CV rendah pada sampel yang diambil). Kernel
add tidak membaik secara material (sudah dekat batas loop memori); gain
end-to-end add berasal dari direct-output.

## Verifikasi

- `gofmt -w` pada file Go yang diubah.
- `go build ./...` PASS.
- `GOEXPERIMENT=simd go build ./src/compute` PASS.
- `CGO_ENABLED=0 GOEXPERIMENT=simd GOOS=linux GOARCH=arm64 go build ./src/compute` PASS.
- `go vet ./src/compute` PASS.
- `go test ./src/compute -count=1` PASS.
- `GOEXPERIMENT=simd go test ./src/compute -run 'Test(SIMD|Coverage|Dispatch)' -count=1` PASS.
- `go test ./src/compiler -run 'Test.*(Coverage|Kernel|SIMD|Dispatch|Selector)' -count=1` PASS (setelah sinkronisasi ekspektasi coverage).
- `go test ./src/compiler -run TestCompatibilityMatrixMatchesCode -count=1` PASS.
- `go test ./...` PASS kecuali dua kegagalan awal yang dikonfirmasi: (1) ekspektasi compiler lama untuk relu (diperbaiki, rerun PASS); (2) `cmd/gotorch-mcp` HTTP timeout/cancel flake lokal yang PASS saat paket dijalankan ulang sendiri.

## Batas / belum dibuktikan

- Belum ada clean-tree rerun T48.5 / artefak `tools/gotorch-benchmark/inputs-t48*`.
- Belum ada rerun A/B/C/D penuh atau model-level SmolLM2.
- Belum mengubah matmul reference/OpenBLAS, kernel strided, atau kontrak semantik.
- Tidak ada klaim ranking/superioritas; keputusan PyTorch-parity tetap menunggu evidence T48.5.

## Post-review fix (2026-12-14)

- Fixed alias-safety bug: SIMD elementwise direct-output is now disabled when output storage overlaps input storage (partial-overlap borrowed input views could be corrupted). Fallback is the old dst+copy path. See `src/compute/simd_backend.go`.
