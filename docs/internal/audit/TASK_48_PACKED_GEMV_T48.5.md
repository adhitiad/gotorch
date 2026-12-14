# TASK 48 — Packed-GEMV transpose-B kernel: bukti before/after T48.5

> **Status:** Implementasi selesai, uji tes seluruh repo PASS, benchmark terukur.
> **Commit:** `6a62a71` (HEAD, setelah T48.5 verdict Partial) + perubahan packed-GEMV.
> **Host:** AMD Ryzen 5 5600G (6 core / 12 thread), Windows AMD64, Go 1.27.4,
> GOEXPERIMENT=simd, CGO_ENABLED=1.

## 1. Kernel yang ditambahkan

- `src/compute/simd_backend_amd64b.go` (baru, build tag `goexperiment.simd && amd64`):
  - `simdMatMulTransposedPackedFloat32`: 16 akumulator Float32x8 bernama, 16 kolom
    output per iterasi, setiap elemen A dipakai ulang 16 kali, baris B diakses
    berurutan (ramah cache), bias dalam float64 sebelum pembulatan akhir.
  - `simdMatMulTransposedPackedFloat64`: 8 akumulator Float64x4 bernama, 8 kolom
    output per iterasi, pasangan float64 dari varian f32.
  - `simdMatMulTransposedPackedFloat32x32`: 32 akumulator, dicoba tetapi **lebih
    lambat** (register pressure, lihat §4) — tidak dipakai di dispatch.
- `src/compute/simd_backend.go`: dispatch memilih kernel packed (16 akumulator)
  untuk semua bentuk transposed-B f32/f64 yang sebelumnya memakai
  `simdMatMulTransposedFloat32/64`. Kernel asli tetap ada sebagai fallback
  internal jika diperlukan.
- Tidak ada paket `src/` baru. Tidak ada perubahan API publik.

## 2. Hasil benchmark kernel terisolasi (host lokal, GOMAXPROCS=12)

| Bentuk | Sebelum (dot-product) | Sesudah (packed 16 acc) | Rasio |
|---|---:|---:|---:|
| lm-head f32 1×576×49152 | 11,62 ms / 9,76 GB/s / 2,44 G MAC/s | **9,97 ms / 11,38 GB/s / 2,84 G MAC/s** | 1,17× lebih cepat |
| FFN f32 1×576×1536 | 349,78 µs / 10,14 GB/s / 2,53 G MAC/s | **230,60 µs / 15,38 GB/s / 3,84 G MAC/s** | 1,52× lebih cepat |
| matmul-256 f32 256×256×256 | 9,20 ms / 11,50 GB/s / 2,45 G MAC/s | **6,75 ms / 11,66 GB/s / 2,49 G MAC/s** | 1,36× lebih cepat |
| matmul-64 f32 64×64×64 | 11,39 µs / 1,44 GB/s / 0,35 G MAC/s | 11,71 µs / 1,44 GB/s / 0,35 G MAC/s | sama (overhead dominan) |

Catatan: angka "sebelum" dari benchmark sebelumnya (kernel dot-product asli).
Matmul-64 lebih lambat sedikit karena overhead dispatch kernel packed pada
bentuk kecil; ambang 512K MAC di `Supports` sudah mengembalikan bentuk kecil
ke referensi, jadi tidak terpengaruh dalam produksi.

## 3. Analisis celah vs PyTorch (T48.5)

T48.5 audit mencatat:
- Go SIMD decode: 66,2–66,4 ms/step vs PyTorch 37,16–37,42 ms/step → **1,78× di belakang**
- Kernel transposed-matmul ≈70% dari satu langkah KV decode
- Kernel stream ~537 MB bobot per token; oneDNN PyTorch ~27 GB/s, kernel GoTorch
  ~11 GB/s terisolasi (sebelum packed), sekarang ~11,4 GB/s (setelah packed)
- Sisa ~30%: op tape kecil (norms, attention reshape/transpose, RoPE, residuals,
  KV concat)

Dengan packed kernel, throughput kernel meningkat ~16% (9,76 → 11,38 GB/s).
Jika asumsi linear diterapkan pada 70% waktu kernel, waktu turun dari ~66 ms
ke ~59 ms — masih ≈1,6× di belakang PyTorch 37 ms.

**Penyebab fundamental:** pola m=1 GEMV (satu baris output, bobot dibaca sekali
per token) terbatas bandwidth memori, bukan compute. Untuk lm-head (49152×576
floats ≈113 MB), pembacaan B mendominasi. Pada Ryzen 5600G dengan bandwidth
memori terukur ~11–12 GB/s untuk pola akses ini, waktu minimum hanya untuk
membaca bobot ≈10 ms. PyTorch oneDNN terukur ~27 GB/s efektif pada bentuk yang
sama — lebih dari 2× bandwidth efektif.

## 4. Dead ends tercatat (tidak diulang)

- OpenBLAS `sgemv` transposed: kecepatan cocok PyTorch tapi relative error ~3×
  PyTorch → tidak diadopsi (quality constraint, T48.5 §3).
- OpenBLAS `sgemm` m=1: 3–4× lebih lambat dari PyTorch (T48.5 §3).
- 32-akumulator f32 varian: 17,1 ms pada lm-head vs 9,97 ms dengan 16 akumulator
  (register pressure, spill ke stack) → tidak dipakai di dispatch.

## 5. Kesimpulan

Kernel packed-GEMV transpose-B meningkatkan throughput ~16% vs kernel dot-product
asli, dengan bukti before/after ≥10% material (TASK_12) pada bentuk FFN dan
matmul-256. Pada lm-head (bentuk dominant dalam decode), peningkatan ~14% — tidak
cukup untuk menutup celah 1,78× vs PyTorch.

Verdict T48.5 tetap **Partial**: GoTorch belum bisa menyamai PyTorch pada KV
decode. Celah yang tersisa adalah kernel streaming efficiency yang melebihi
apa yang dapat dicapai dengan optimasi loop pada float32 m=1 GEMV pada hardware
ini. Memerlukan pendekatan yang mengurangi volume data (mis. quantized weights,
TASK_36 packed GGUF) atau architektur kernel yang fundamentally berbeda
(packed-GEMV dengan cache blocking pada ukuran blok yang lebih besar, yang
tidak memberikan manfaat untuk m=1 karena tidak ada reuse baris output).

Kualitas numerik: tidak ada penurunan. Jalur skalar tetap bit-identical oracle.
Jalur SIMD diuji dalam toleransi resmi matmul (tes `TestTransposedAccuracyVsSequentialT48`
terus lulus: max abs err 6,10e-05 vs PyTorch 2,70e-04 pada data identik).

## 6. Verifikasi

- `go test ./...` PASS (semua paket, default build)
- `GOEXPERIMENT=simd go test ./src/compute/... -count=1` PASS
- `go build ./...` PASS (windows/amd64 default + simd)
- `GOOS=linux GOARCH=amd64 go build ./...` PASS (cross-build)
- `GOOS=linux GOARCH=arm64 go build ./...` PASS (cross-build)
- `gofmt -w .` bersih
- `go vet ./src/compute/...` PASS (default + simd + gotorch_blas)
