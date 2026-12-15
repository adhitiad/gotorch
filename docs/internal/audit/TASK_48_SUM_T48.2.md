# TASK 48 — Reduction Kernel + Differential Tests T48.1/T48.2 (local)

> **Status:** implemented and locally verified 2026-12-15 on Windows
> AMD64 host (Ryzen 5 5600G, Zen3, AVX2, Go 1.27.4, `GOEXPERIMENT=simd`).
> This is **not** a clean-tree T48.5 rerun: the host was not idle
> (parallel OpenCode/agent processes), so Go end-to-end samples carry
> extra variance and no pass verdict is claimed here. Kernel-only
> A/B medians below use the same protocol before/after
> (`-benchtime=1000x -count=5`, median of 5).

## Changes kept

- `src/compute/simd_backend_amd64.go`, `simd_backend_arm64.go`:
  `simdReduceSumFloat32` sekarang memakai empat pasangan akumulator
  float64 independen (lo/hi × 4 blok vektor) yang di-unroll, lalu
  satu loop blok tunggal untuk sisa, lalu horizontal-sum deterministik.
  Akumulasi tetap dilebarkan ke float64 per blok (kontrak regresi
  numerik A3 terhadap referensi Pure Go; parsial float32 tidak boleh
  overflow pada data adversarial). Urutan reassosiasi berubah, tetap
  deterministik per arsitektur/build; toleransi diferensial terhadap
  referensi sekuensial tidak berubah.
- Benchmark baru (`src/compute/compute_benchmark_simd_t12_1_test.go`):
  `BenchmarkCPUSIMDSumKernelOnly` (kernel-only sum f32/f64) dan
  `BenchmarkCPUReductionRegistry` (sum/mean end-to-end lewat registry
  default dengan bukti seleksi `BackendSIMD` dari `registry.Select`).
  Benchmark reduksi lama (`BenchmarkCPUReduction`, hanya backend
  referensi langsung) tidak diubah.
- Tes diferensial khusus T48.1
  (`src/compute/simd_t48_differential_test.go`):
  - Kernel langsung (melewati ambang `Supports` 32): binary
    add/sub/mul/div dan unary neg/relu/exp/log f32+f64 pada ukuran
    0..1000 termasuk semua batas lebar vektor/kelipatan unroll,
    subslice offset elemen 0/1/3/7, nilai khusus NaN/±0/±Inf/subnormal,
    dibandingkan aritmetika skalar / akumulasi float64 sekuensial.
  - Backend: relu/neg dan sum/mean f32+f64 pada ukuran batas unroll
    (32/33/63/64/65/96/97/128/1000) dengan storage sejajar, tak
    sejajar (offset 2 byte), dan non-direct (`hideDirect`): antar
    jalur storage harus bit-sama, terhadap referensi dalam toleransi.
  - Konkuren: relu dan sum f32 dari 8 goroutine × 10 iterasi pada
    backend yang sama (workers=4), hasil bit-sama dengan eksekusi
    tunggal.

## Experiments measured and reverted (per TASK_48 DoD: material ≥10% or revert)

| Experiment | Baseline median | Variant median | Decision |
|---|---:|---:|---|
| sum f32 kernel-only n=1048576, multi-accumulator | 164,958 ns/op | 144,054 ns/op (sesi pertama), 146,351 ns/op (sesi akhir) | **Kept** (-11…-13%) |
| sum f64 kernel-only n=1048576, multi-accumulator | 210,618 ns/op | 225,824 ns/op | Reverted (lebih lambat, register pressure) |
| relu f32 kernel-only n=65536, unroll 4 vektor | 17,901 ns/op | 18,333 ns/op | Reverted (datar) |
| add f32 kernel-only n=65536, unroll eksplisit tanpa loop-j | 24,165 ns/op | 23,822 ns/op (-1,4%) | Reverted (tidak material) |

A/B baseline diambil dengan `git stash push` satu file kernel yang
sama pada protokol identik, lalu `git stash pop`.

## Local re-measure vs pinned PyTorch (not a T48.5 verdict)

PyTorch harness sama seperti T44 (`tools/pytorch-benchmark`, venv
torch 2.15.0+cpu, eager, 1 thread, 9 samples, target 0,5s):
add 11,398 ns/op (CV 2,30%), relu 8,203 ns/op (CV 0,81%),
sum 94,925 ns/op (CV 2,05%). Tidak ada drift harness terhadap
baseline T44.4 (11,412 / 8,635 / 93,588).

Go (sesi lokal, host tidak idle):

| Workload | Go | PyTorch eager | Ratio |
|---|---:|---:|---:|
| sum f32 n=1048576 (registry, median 5×200) | 151,826 ns/op, 368 B/op | 94,925 | 1,60× di belakang (T44.4: 8,3×, Pure Go 776,812) |
| relu f32 n=65536 (kernel-only, median) | 17,901 ns/op | 8,203 | 2,18× di belakang |
| relu f32 n=65536 (end-to-end backend) | median 24,030 ns/op, sampel 19,9–35,6k (CV tinggi sesi ini) | 8,203 | tidak dipakai sebagai verdict |
| add f32 n=65536 (kernel-only, median) | 24,165 ns/op baseline | 11,398 | 2,12× di belakang |

Semua baris tetap **Partial** terhadap target PyTorch-parity.
Verdict clean-tree dengan sesi kedua tetap milik T48.5.

## Verification

- `GOEXPERIMENT=simd go test ./src/compute -run TestT48SIMD -count=1` PASS
  (3 tes baru).
- `GOEXPERIMENT=simd go test -race ./src/compute -run 'TestT48SIMDConcurrentReluSum|TestT442SIMDConcurrentTypedViews'`
  PASS dengan `CC=gcc`. Dengan `CC` default host ini (`zig cc`),
  link race gagal sebelum tes jalan (`unable to find dynamic system
  library "synchronization"`) — isu env lokal lama, bukan tes ini.
- `GOEXPERIMENT=simd go test ./src/compute -count=1` PASS;
  `go test ./src/compute ./src/compiler -count=1` PASS;
  `GOEXPERIMENT=simd go vet ./src/compute` PASS.
- Cross-build: linux/arm64 SIMD `go build ./src/compute` PASS dan
  `go test -c` (kompilasi binary tes arm64) PASS; linux/amd64 SIMD
  build PASS; windows `go build ./...` PASS. Perilaku arm64 sum f32
  multi-akumulator hanya terverifikasi kompilasi + simetri kode,
  belum terukur di perangkat keras ARM64.
- Tes regresi numerik yang sudah ada tetap PASS, termasuk
  `TestSIMDFloat32ReductionMatMulWideAccumulation` (A3) dan tes
  offset T442.
- `go test ./...` (build default): semua paket PASS kecuali
  `cmd/gotorch-mcp`, yang gagal pada tes yang sama persis dengan
  tree tracked bersih tanpa perubahan sesi ini (`unknown tool
  "run_bounded_inference"`, dari refactor paralel `7347d38`) —
  pre-existing, di luar diff sesi ini.
- `validate-docs.ps1` (PowerShell lokal; `pwsh` tidak terpasang di
  host ini): 78 masalah, semuanya trailing-whitespace pada file
  LICENSE di dalam `tools/**/.venv` yang gitignored; script tidak
  mengecualikan `.venv`. Nol masalah pada file repo, termasuk kedua
  file docs sesi ini. Di checkout CI yang bersih venv tidak ada.

## Owner review 2026-12-15 — rekonsiliasi coverage penuh

Owner menyetujui pelebaran penuh deklarasi coverage SIMD agar sama
dengan op yang benar-benar didukung backend (add/sub/mul/div, neg/relu/
exp/log, sum/mean, matmul; float32/float64 contiguous, experimental),
bukan dibatasi ke relu/sum saja. Rekonsiliasi T44.1 §2 dibuat eksplisit:

- `src/compute/coverage_test.go` memeriksa himpunan entri SIMD persis
  (11 op × 2 dtype contiguous) sehingga pelebaran tanpa review tidak
  mungkin lolos diam-diam.
- `src/compute/simd_t48_dispatch_test.go` membuktikan backend `Supports`
  menerima setiap op terdeklarasi, registry `Explain` memilih SIMD tanpa
  fallback untuk pemanggilan konkret ≥32 elemen, op tak terdeklarasi
  ditolak `Supports`, dan ukuran 31 (relu/sum/mean) jatuh ke reference
  dengan `Fallback=true`.
- `src/inspect/dispatch_simd_test.go` membuktikan snapshot dispatch
  memilih `simd` (coverage experimental) untuk relu/sum/mean pada build
  SIMD, dan memilih reference tanpa fallback pada build tanpa backend
  SIMD terdaftar.
- Komentar `src/compiler/selector.go` dan `docs/public/guides/COMPILER.md`
  disinkronkan dari daftar lama add/sub/mul.

## Boundaries / not done

- Butir T48.1 "native float32/float64 reference loops" tetap belum
  dikerjakan (jalur generik float64 referensi tidak diubah sesi ini).
- Dua butir yang direvert di atas didokumentasikan lewat komentar kode.
- Kandidat berikutnya yang dicatat, **tidak diimplementasikan**:
  akumulasi lane float32 dengan pelebaran berkala ke float64 +
  deteksi overflow dan recompute jalur lebar penuh. Ini bertabrakan
  dengan kontrak A3 kecuali deteksinya terbukti untuk semua data
  adversarial, jadi butuh bukti kebenaran tersendiri sebelum dicoba.
- Clean-tree qualification, artefak TASK_12, sesi kedua, dan native
  CI tetap T48.5 (host sesi ini tidak idle; push belum diotorisasi).
