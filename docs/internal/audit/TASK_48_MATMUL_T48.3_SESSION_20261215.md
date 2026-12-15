# TASK 48 — T48.3 Matmul Session Note (2026-12-15, lokal)

> **Status:** Partial/Blocked (tidak mengubah verdict T48.3). Sesi lokal
> ini hanya menghasilkan baris indikatif Pure Go + PyTorch 1T; baris
> OpenBLAS 1T/4T tidak dapat dijalankan karena library OpenBLAS ter-pin
> tidak tersedia di host ini.

## Konteks host

- Tanggal UTC pengukuran: 2026-12-15 (sesi lokal, branch `main`, HEAD saat
  pengukuran `15baff463e8681f4c9e8a21ddbaa0cb378b24e54`, clean tree).
- Host: Windows AMD64, AMD Ryzen 5 5600G, 12 logical processors,
  `go1.27.4 windows/amd64`.
- Beban host saat sesi: CPU total ~60-76% (bukan saturasi 1000% seperti
  catatan sebelumnya; proses "Internet Speed Monitor Lite" tidak
  terdeteksi). Host **tidak diklaim idle/bersih** setara gate TASK_12
  dua-sesi bersih; hasil ini indikatif saja.
- DLL OpenBLAS ter-pin (SHA-256
  `0486735c359a67419d8832e3c40e2837f8762baebcdf4b62d3b18c91f9ece12e`,
  path historis
  `C:\Users\humas\AppData\Local\Temp\opencode\openblas-t441\extracted\bin\libopenblas.dll`)
  **tidak ditemukan** di host (scan Temp/Downloads/E:\code terbatas).
  Akibatnya benchmark `BenchmarkCPUOpenBLASMatMul` (butuh
  `GOTORCH_OPENBLAS_LIBRARY` + tag `gotorch_blas`) tidak bisa dieksekusi.

## Yang dijalankan (bersih, 1T)

Perintah (direkam juga di environment/output):

```powershell
# PyTorch (pinned harness)
.venv\Scripts\python.exe pytorch_benchmark.py --workloads matmul-n64,matmul-n256 `
  --modes eager --threads 1 --samples 5 --target-seconds 0.2 `
  --output tools\gotorch-benchmark\inputs-t48\clean3-pytorch-1t.json

# Pure Go comparative (GOMAXPROCS=1, CGO_ENABLED=0)
go test -run=^$ -bench "BenchmarkCPUComparativeMatMul" -benchmem -benchtime 200ms -count 5 ./src/compute
```

Artefak:
- `tools/gotorch-benchmark/inputs-t48/clean3-pytorch-1t.json`
- `tools/gotorch-benchmark/inputs-t48/clean3-purego/benchmark.txt`
- `tools/gotorch-benchmark/inputs-t48/clean3-purego/environment.txt`

## Hasil (indikatif, bukan verdict)

### PyTorch eager 1T (pinned harness, 5 samples, target 0.2s)

| Workload | median ns/op | CV |
|---|---:|---:|
| matmul-n64 | 8.526 | 0,19% |
| matmul-n256 | 340.509 | 0,46% |

### Go Pure Go reference 1T (GOMAXPROCS=1, 5×200ms, float32)

| Workload | median ns/op | CV |
|---|---:|---:|
| matmul-n64 (f32) | 162.534 | 0,85% |
| matmul-n256 (f32) | 8.616.488 | 2,01% |

Faktor indikatif vs PyTorch eager 1T (Pure Go, bukan OpenBLAS):
- n=64: ~19,06× lebih lambat.
- n=256: ~25,30× lebih lambat.

Catatan: ini baris Pure Go (reference), bukan baris OpenBLAS yang diminta
T48.3 untuk keputusan. CV lolos gate (<20%), tetapi host tidak
diklaim idle dan hanya 1 sesi.

## Status terhadap checklist T48.3

- [x] Ukuran n=64 sudah ada di `BenchmarkCPUOpenBLASMatMul` dan
  `BenchmarkCPUComparativeMatMul` (kode sudah ada sebelum sesi ini;
  diverifikasi).
- [ ] Baris Go vs PyTorch untuk matmul-64 **OpenBLAS 1T**: **Blocked**
  (DLL OpenBLAS ter-pin tidak tersedia di host).
- [ ] Tuning kebijakan thread per ukuran vs PyTorch (MKL) 1T dan 4T,
  dengan requested vs effective threads tercatat: **Blocked** (butuh
  OpenBLAS ter-pin + host idle; 4T juga butuh harness PyTorch 4T stabil
  di host idle).
- [x] Re-evaluasi blocking matmul reference: tetap compute-bound
  (profil lama, n=64 96% cum MAC loop; tidak diubah) — sesuai audit
  T48.3.

## Langkah rerun yang dibutuhkan (owner/host idle)

1. Sediakan DLL OpenBLAS yang hash-nya sama dengan pin T44.1/T48.3
   (`0486735c359a67419d8832e3c40e2837f8762baebcdf4b62d3b18c91f9ece12e`)
   dan set `GOTORCH_OPENBLAS_LIBRARY`.
2. Pastikan host idle (tidak ada proses ~100% CPU), catat beban host.
3. Jalankan 2 sesi bersih 1T (OpenBLAS + Pure Go + PyTorch) dan 2 sesi
   4T dengan requested/effective threads tercatat:
   - Go OpenBLAS: `-NameFilter "^BenchmarkCPUOpenBLASMatMul/float32/n=(64|256)/go-workers=(1|4)/blas-threads=(1|4)$"` (grid sesuai T48.3 note), `CGO_ENABLED=0`, `GOMAXPROCS=1` untuk stratum 1T.
   - PyTorch: `--threads 1` dan `--threads 4` (harness ter-pin).
4. Simpan artefak collector + JSON PyTorch; hitung median/CV; putuskan
   Pass/Partial/Blocked per workload/stratum. Jangan klaim pass tanpa 2
   sesi bersih CV<=20% kedua sisi.

## Batasan

- Tidak ada perubahan kode/sumber benchmark.
- Tidak ada perubahan versi/tag/release.
- Tidak ada klaim performa baru yang lolos gate T48.5.
