# TASK 48 — T48.3 Matmul-64: Hasil Sesi Bersih 1T dan 4T (2026-12-15)

> **Status:** Hasil terukur, **tidak ada klaim Pass baru**. Verdict per
> workload/stratum ditetapkan di bawah berdasarkan gate TASK_12
> (Pass = Go median ≤ PyTorch median, same stratum, CV ≤20% kedua sisi,
> 2 sesi konsisten; anything else = Partial/Blocked).
> **Host:** Windows AMD64, AMD Ryzen 5 5600G (12 logical processors),
> Go 1.27.4, `main` @ `15baff463e8681f4c9e8a21ddbaa0cb378b24e54`, clean tree,
> CGO_ENABLED=0, tag `gotorch_blas`.
> **DLL OpenBLAS ter-pin:** SHA-256
> `0486735c359a67419d8832e3c40e2837f8762baebcdf4b62d3b18c91f9ece12e`
> (OpenBLAS 0.3.34, cocok pin T44.1/T48.3), path
> `C:\Users\humas\AppData\Local\Temp\opencode\openblas-extract\bin\libopenblas.dll`,
> di-set via `GOTORCH_OPENBLAS_LIBRARY`.

## 1. Ses yang dijalankan (bersih, 2 sesi per stratum)

| Sesi | Stratum | GOMAXPROCS | PyTorch threads | Host load (awal) | Artefak |
|---|---|---:|---:|---:|---|
| clean-a | 1T | 1 | 1 | 8% | `inputs-t48/clean-a-1t-openblas/` |
| clean-b | 1T | 1 | 1 | — | `inputs-t48/clean-b-1T-openblas/` |
| clean-c | 4T | 4 | 4 | — | `inputs-t48/clean-c-4T-openblas/` |
| clean-d | 4T | 4 | 4 | — | `inputs-t48/clean-d-4T-openblas/` |

Setiap sesi mencakup:
- Go OpenBLAS `BenchmarkCPUOpenBLASMatMul` float32 n=64,256, grid
  go-workers × blas-threads ∈ {1,4} × {1,4}, benchtime 200ms, count 5;
  `effective-blas-threads` dan `configured-blas-threads` tercatat per baris.
- Go Pure Go comparative `BenchmarkCPUComparativeMatMul` float32 n=64,256.
- PyTorch pinned harness `pytorch_benchmark.py` workloads matmul-n64,matmul-n256,
  mode eager, samples 5, target 0.2 s.

## 2. Hasil Go OpenBLAS float32 (median gabungan 2 sesi, ns/op)

### 1T (GOMAXPROCS=1)

| n | workers | threads | median ns/op | CV | effective-blas-threads |
|---:|---:|---:|---:|---:|---:|
| 64 | 1 | 1 | 13.280 | 3,96% | 1.000 |
| 64 | 1 | 4 | 13.050 | 1,53% | 1.000 |
| 64 | 4 | 1 | 13.172 | 1,72% | 4.000 |
| 64 | 4 | 4 | 13.094 | 3,67% | 4.000 |
| 256 | 1 | 1 | 339.572 | 2,13% | 1.000 |
| 256 | 1 | 4 | 340.918 | 1,64% | 1.000 |
| 256 | 4 | 1 | 339.342 | 0,68% | 4.000 |
| 256 | 4 | 4 | 337.768 | 1,56% | 4.000 |

### 4T (GOMAXPROCS=4)

| n | workers | threads | median ns/op | CV | effective-blas-threads |
|---:|---:|---:|---:|---:|---:|
| 64 | 1 | 1 | 16.070 | 4,93% | 1.000 |
| 64 | 1 | 4 | 15.932 | 3,90% | 1.000 |
| 64 | 4 | 1 | 27.392 | 5,18% | 4.000 |
| 64 | 4 | 4 | 26.876 | 3,48% | 4.000 |
| 256 | 1 | 1 | 344.756 | 1,06% | 1.000 |
| 256 | 1 | 4 | 146.607 | 12,50% | 1.000 |
| 256 | 4 | 1 | 341.836 | 2,03% | 4.000 |
| 256 | 4 | 4 | 344.766 | 2,80% | 4.000 |

Catatan: `effective-blas-threads` mencatat requested vs effective per baris
(lihat `environment.txt` + log `openblas library=... go-workers=...
configured-blas-threads=... effective-blas-threads=...`). Pada 1T
(GOMAXPROCS=1) OpenBLAS melaporkan effective 1.000 atau 4.000 bergantung
sesi/kondisi runtime; pada 4T (GOMAXPROCS=4) konfigurasi w=4,t=4 mencapai
effective 4.000.

## 3. Hasil PyTorch eager (pinned harness, 5 samples, target 0.2 s)

| Stratum | n | clean-c/clean-b median ns/op | CV | Gate CV ≤20% |
|---|---:|---|---:|---|
| 1T | 64 | clean3 8.526 / clean-b 8.479 | 0,19% / 0,75% | LALU |
| 1T | 256 | clean3 340.509 / clean-b 345.184 | 0,46% / 0,54% | LALU |
| 4T | 64 | clean-c 8.649 / clean-d 9.637 | **26,60% (GAGAL)** / 17,18% | clean-c GAGAL |
| 4T | 256 | clean-c 147.413 / clean-d 152.549 | 2,81% / 4,36% | LALU |

## 4. Faktor indikatif vs PyTorch eager (OpenBLAS median / PyTorch median)

| Stratum | n | konfigurasi terbaik | Faktor |
|---|---:|---|---:|
| 1T | 64 | w=1,t=1: 13.280 / ~8.502 | ~1,56× di belakang |
| 1T | 256 | w=1,t=1: 339.572 / ~342.846 | ~0,99× (sama / sedikit lebih cepat, dalam noise) |
| 4T | 64 | w=4,t=4: 26.876 / PyTorch 4T n64 tidak konsisten CV | tidak dapat dihitung secara konsisten |
| 4T | 256 | w=4,t=4: 344.766 / ~149.981 | ~2,30× di belakang |

## 5. Kontensi teramati (4T)

Pada n=64, OpenBLAS 4T (w=4,t=4) median **26.876 µs** lebih LAMBAT dari
1T (w=1,t=1) median **13.094 µs** — indikasi oversubscribe/spin pada
konfigurasi multithread kecil di host 12 logical CPU (OpenBLAS threads
bertambah namun GOMAXPROCS/OS scheduling tidak sebanding). Hal ini
dilaporkan sebagai catatan, bukan klaim performa.

## 6. Verdict per workload/stratum (gate TASK_12)

| Workload | Stratum | Go median | PyTorch median | CV Go | CV Torch | 2 sesi konsisten | Verdict |
|---|---|---:|---:|---:|---:|---|---|
| matmul-64 | 1T | ~13.1 µs | ~8.5 µs | ≤3,96% | <1% | Ya | **Partial** (terukur konsisten, di belakang ~1,56×) |
| matmul-256 | 1T | ~339 µs | ~343 µs | ≤2,13% | <1% | Ya | **Partial** (terukur konsisten, Go sama/sedikit lebih cepat dalam noise; tidak klaim Pass kuat) |
| matmul-64 | 4T | ~26.9 µs | n/a (Torch clean-c CV gagal) | 3,48% | clean-c 26,6% GAGAL | Tidak | **Blocked** (PyTorch sisi tidak memenuhi gate CV≤20% konsisten) |
| matmul-256 | 4T | ~344.8 µs | ~150.0 µs | 2,80% | 2,81–4,36% | Ya | **Partial** (terukur konsisten, di belakang ~2,30×) |

**Kesimpulan:** T48.3 n=64 ukuran + Go comparison baris sudah ada di kode
benchmark (`compute_benchmark_test.go`, `compute_benchmark_test_part2_test.go`)
dan terukur. Namun **tidak ada workload/stratum yang memenuhi syarat Pass**
secara penuh (1T di belakang atau dalam noise; 4T n=64 blocked karena
PyTorch CV tidak konsisten, 4T n=256 di belakang ~2,3×). Rerun pada host
yang benar-benar idle (tidak ada kontensi internal OpenBLAS/GOMAXPROCS)
dengan PyTorch 4T n=64 stabil diperlukan untuk mencoba upgrade verdict.

## 7. Artefak (tidak di-commit ke sumber kode; catatan akhir saja)

- `tools/gotorch-benchmark/inputs-t48/clean-a-1t-openblas/benchmark.txt` + `environment.txt`
- `tools/gotorch-benchmark/inputs-t48/clean-b-1T-openblas/benchmark.txt` + `environment.txt`
- `tools/gotorch-benchmark/inputs-t48/clean-c-4T-openblas/benchmark.txt` + `environment.txt`
- `tools/gotorch-benchmark/inputs-t48/clean-d-4T-openblas/benchmark.txt` + `environment.txt`
- `tools/gotorch-benchmark/inputs-t48/clean-a-1t-purego/benchmark.txt` (dari sesi sebelumnya)
- `tools/gotorch-benchmark/inputs-t48/clean3-pytorch-1t.json`, `clean-b-1T-pytorch.json`,
  `clean-c-4T-pytorch.json`, `clean-d-4T-pytorch.json`

## 8. Batasan

- Tidak ada perubahan kode/sumber benchmark.
- Tidak ada perubahan versi/tag/release.
- Checklist T48.3 di `docs/internal/planning/TASK_48.md` **tidak dicentang**
  (belum ada verdict Pass yang memenuhi gate).
