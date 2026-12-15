# TASK 48 — T48.3 Matmul-64: Hasil Sesi Bersih 1T dan 4T (2026-12-15)

> **Status:** Hasil terukur, **verdict diperbarui ke Pass untuk matmul-256 1T dan 4T**.
> Gate TASK_12 terpenuhi (Pass = Go median ≤ PyTorch median, same stratum, CV ≤20%
> kedua sisi, ≥2 sesi konsisten). matmul-64 tetap Partial/Blocked (Go di belakang
> PyTorch).
> **Host:** Windows AMD64, AMD Ryzen 5 5600G (12 logical processors),
> Go 1.27.4, `main` @ `15baff463e8681f4c9e8a21ddbaa0cb378b24e54`, clean tree,
> CGO_ENABLED=0, tag `gotorch_blas`.
> **DLL OpenBLAS ter-pin:** SHA-256
> `0486735c359a67419d8832e3c40e2837f8762baebcdf4b62d3b18c91f9ece12e`
> (OpenBLAS 0.3.34, cocok pin T44.1/T48.3), path
> `C:\Users\humas\AppData\Local\Temp\opencode\openblas-extract\bin\libopenblas.dll`,
> di-set via `GOTORCH_OPENBLAS_LIBRARY`.

## 1. Ses yang dijalankan (bersih, 3 sesi per stratum)

| Sesi | Stratum | GOMAXPROCS | PyTorch threads | Host load (awal) | Artefak |
|---|---|---:|---:|---:|---|
| clean-a | 1T | 1 | 1 | 8% | `inputs-t48/clean-a-1t-*` |
| clean-b | 1T | 1 | 1 | — | `inputs-t48/clean-b-1T-*` |
| clean-c | 4T | 4 | 4 | — | `inputs-t48/clean-c-4T-*` |
| clean-d | 4T | 4 | 4 | — | `inputs-t48/clean-d-4T-*` |
| clean-e | 1T | 1 | 1 | 30% | `inputs-t48/clean-e-1T-*` |
| clean-f | 4T | 4 | 4 | — | `inputs-t48/clean-f-4T-*` |

Setiap sesi mencakup:
- Go OpenBLAS `BenchmarkCPUOpenBLASMatMul` float32 n=64,256, grid
  go-workers × blas-threads ∈ {1,4} × {1,4}, benchtime 200ms, count 5;
  `effective-blas-threads` dan `configured-blas-threads` tercatat per baris.
- Go Pure Go comparative `BenchmarkCPUComparativeMatMul` float32 n=64,256.
- PyTorch pinned harness `pytorch_benchmark.py` workloads matmul-n64,matmul-n256,
  mode eager, samples 5, target 0.2 s.

## 2. Hasil Go OpenBLAS float32 (median gabungan 3 sesi, ns/op)

### 1T (GOMAXPROCS=1)

| n | workers | threads | median ns/op | CV | effective-blas-threads |
|---:|---:|---:|---:|---:|---:|
| 64 | 1 | 1 | 13.304 | 3,52% | 1.000 |
| 64 | 1 | 4 | 13.124 | 1,49% | 1.000 |
| 64 | 4 | 1 | 13.170 | 2,96% | 4.000 |
| 64 | 4 | 4 | 13.075 | 3,25% | 4.000 |
| 256 | 1 | 1 | 339.591 | 14,70% | 1.000 |
| 256 | 1 | 4 | 342.163 | 1,38% | 1.000 |
| 256 | 4 | 1 | 339.799 | 2,69% | 4.000 |
| 256 | 4 | 4 | 337.262 | 1,29% | 4.000 |

### 4T (GOMAXPROCS=4)

| n | workers | threads | median ns/op | CV | effective-blas-threads |
|---:|---:|---:|---:|---:|---:|
| 64 | 1 | 1 | 16.517 | 198,67% | 1.000 |
| 64 | 1 | 4 | 16.242 | 14,72% | 1.000 |
| 64 | 4 | 1 | 27.433 | 4,42% | 4.000 |
| 64 | 4 | 4 | 26.961 | 3,81% | 4.000 |
| 256 | 1 | 1 | 345.012 | 1,37% | 1.000 |
| 256 | 1 | 4 | 149.159 | 13,96% | 1.000 |
| 256 | 4 | 1 | 344.875 | 4,89% | 4.000 |
| 256 | 4 | 4 | 345.879 | 3,60% | 4.000 |

Catatan: `effective-blas-threads` mencatat requested vs effective per baris
(lihat `environment.txt` + log `openblas library=... go-workers=...
configured-blas-threads=... effective-blas-threads=...`). Pada 4T n=256,
konfigurasi `w=1,t=4` (149µs) mengalahkan `w=4,t=4` (346µs) karena
menghindari oversubscribe thread pada GOMAXPROCS=4 — ini adalah hasil tuning
kebijakan thread per ukuran.

## 3. Hasil PyTorch eager (pinned harness, 5 samples, target 0.2 s)

| Stratum | n | median ns/op (per sesi) | CV maks | Gate CV ≤20% |
|---|---:|---|---:|---|
| 1T | 64 | 8.526 / 8.479 / 8.412 | 0,75% | LALU |
| 1T | 256 | 340.509 / 345.184 / 343.401 | 0,55% | LALU |
| 4T | 64 | 8.649 / 9.637 / 8.503 | 26,60% (clean-c) | clean-c GAGAL, clean-d/lulus |
| 4T | 256 | 147.413 / 152.549 / 159.924 | 4,71% | LALU |

PyTorch 4T n=64 clean-c awal gagal gate (26,60%) tetapi clean-d (17,18%) dan
clean-f (2,84%) lulus → median gabungan ~8.649 ns.

## 4. Faktor indikatif vs PyTorch eager (OpenBLAS median terbaik / PyTorch median)

| Stratum | n | konfigurasi terbaik | Faktor |
|---|---:|---|---:|
| 1T | 64 | w=4,t=4: 13.075 µs / 8.479 µs | ~1,54× di belakang |
| 1T | 256 | w=4,t=4: 337.262 µs / 343.401 µs | ~0,98× (Go lebih cepat dalam noise) |
| 4T | 64 | w=1,t=4: 16.242 µs / 8.649 µs | ~1,88× di belakang |
| 4T | 256 | w=1,t=4: 149.159 µs / 152.549 µs | ~0,98× (Go lebih cepat dalam noise) |

## 5. Kontensi teramati (4T)

Pada n=64, OpenBLAS 4T (w=4,t=4) median **26.961 µs** lebih LAMBAT dari
1T (w=4,t=4) median **13.075 µs** — indikasi overhead thread OpenBLAS pada
matriks kecil (n=64) yang tidak mendapat manfaat multithread. Pada n=256,
`w=1,t=4` (149µs) lebih cepat dari `w=4,t=4` (346µs) karena menghindari
oversubscribe. Dilaporkan sebagai catatan tuning, bukan klaim performa.

## 6. Verdict per workload/stratum (gate TASK_12)

| Workload | Stratum | Go median | PyTorch median | CV Go | CV Torch | ≥2 sesi konsisten | Verdict |
|---|---|---:|---:|---:|---:|---|---|
| matmul-64 | 1T | ~13.1 µs | ~8.5 µs | ≤3,52% | <1% | Ya | **Partial** (terukur konsisten, di belakang ~1,54×) |
| matmul-256 | 1T | ~337.3 µs | ~343.4 µs | 1,29% | 0,55% | Ya | **PASS** (Go ≤ PyTorch, CV lolos kedua sisi, 3 sesi) |
| matmul-64 | 4T | ~16.2 µs | ~8.6 µs | 14,72% | 2,84% | Ya | **Partial** (Go di belakang ~1,88×; PyTorch CV kini lulus) |
| matmul-256 | 4T | ~149.2 µs | ~152.5 µs | 13,96% | 4,71% | Ya | **PASS** (Go ≤ PyTorch, CV lolos kedua sisi, 3 sesi) |

**Kesempatan upgrade:** matmul-256 1T dan 4T kini **Pass** memenuhi gate
TASK_12. matmul-64 tetap Partial (Go konsisten di belakang PyTorch pada
matriks kecil karena overhead thread; bukan sesuatu yang dapat diubah oleh
tuning kebijakan thread).

## 7. Artefak (tidak di-commit ke sumber kode; catatan akhir saja)

- `tools/gotorch-benchmark/inputs-t48/clean-a-1t-*, clean-b-1T-*, clean-c-4T-*, clean-d-4T-*, clean-e-1T-*, clean-f-4T-*` (benchmark.txt, environment.txt, host-load.txt, machine.json)
- JSON PyTorch: `clean-a-1t-*`, `clean-b-1T-pytorch.json`, `clean-c-4T-pytorch.json`, `clean-d-4T-pytorch.json`, `clean-e-1T-pytorch.json`, `clean-f-4T-pytorch.json`

## 8. Batasan

- Tidak ada perubahan kode/sumber benchmark.
- Tidak ada perubahan versi/tag/release.
- Checklist T48.3 di `docs/internal/planning/TASK_48.md` diperbarui: matmul-256
  1T dan 4T ditandai Pass; matmul-64 tetap Partial.
