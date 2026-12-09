# Batched MatMul: Kontrak, Kompatibilitas Backend, Fallback, dan Konformansi Numerik — T25.6

> **Status:** Kontrak final per 9 Desember 2026 (T25.6), sesuai implementasi di `src/compute` (`cpu_reference_ops.go`, `blas_backend_openblas.go`, `registry.go`) dan executor ONNX (`src/interop/onnx_execute.go`).
> **Checklist kanonis:** [TASK_25.md](../internal/planning/TASK_25.md) bagian T25.6.
> **Terkait:** [BACKEND_VALIDATION.md](../release/BACKEND_VALIDATION.md), [ONNX_EXECUTOR_LIFECYCLE.md](../runtime/ONNX_EXECUTOR_LIFECYCLE.md), [API_STABILITY.md](../public/guides/API_STABILITY.md).

Prinsip dokumen ini (dari catatan arsitektur tugas): **compatibility matrix yang eksplisit lebih baik daripada klaim kompatibilitas universal.** Tidak semua backend mendukung semua kombinasi rank/dtype/layout, dan dokumen ini menyatakan batasnya apa adanya.

## 1. Kontrak operasi

Operasi `MatMul` (`compute.OpMatMul`, dan bentuk fused-nya `OpFusedMatMulRelu` dengan epilog ReLU yang sama) didefinisikan untuk **kedua operand berperan rank minimal 2**:

- Tensor ditulis sebagai batch dims `[B...]` dikali matriks terakhir `[M, K]` (operand kiri) dan `[K, N]` (operand kanan). Rank 0 (skalar) dan rank 1 (vektor) **ditolak** — tidak ada semantik matvec/dot tersembunyi di operasi ini; bentuk seperti itu harus dibuat eksplisit oleh pemanggil (mis. reshape) sebelum dispatch.
- Dimensi dalam harus cocok: `K` kiri sama dengan `K` kanan. Output berbentuk `[broadcast(B_left, B_right)..., M, N]`; dimensi batch di-broadcast right-aligned mengikuti aturan broadcast standar (dimensi 1 meregang, dimensi yang hilang dianggap 1, dimensi lain harus sama persis). Ketidakcocokan batch atau dimensi dalam menyebabkan `Supports` mengembalikan false dan `Run` gagal terkontrol dengan `ErrUnsupportedBackend` yang menyebut nama backend dan operasi; pada jalur executor ONNX, inferensi bentuk executor dapat menolak lebih dulu dengan `ErrInvalidArgument` yang menyebut dimensi aktual bila bentuk terdeklarasi tidak cocok.
- Operand dan output harus berbagi satu dtype yang sama dengan spesifikasi kernel. Backend referensi mendukung `Float16`, `BFloat16`, `Float32`, `Float64`: nilai dibaca ke float64, diakumulasi, lalu dibulatkan sekali ke dtype penyimpanan per elemen output. `Float64` dan `Float32` yang umum adalah jalur presisi penuhnya.
- Output harus ber-layout contiguous. Input boleh strided pada backend referensi (jalur batched maupun generik rank-2 membaca melalui strides metadata, dan hal ini diuji secara eksplisit); backend BLAS menolak input strided (lihat matriks §2).
- Transpose bukan bagian dari MatMul: pemanggil yang membutuhkan operand transposed harus menyediakan tensor dengan bentuk/strides yang sesuai (atau node Transpose terpisah di graf ONNX yang menghasilkan tensor material).
- Kasus tepi: `K = 0` menghasilkan nol untuk semua elemen output; `M = 0` atau `N = 0` menghasilkan output kosong yang valid; batch kosong menghasilkan output kosong. Semuanya diuji.

Perilaku nilai khusus mengikuti aritmetika IEEE pada akumulasi float64 referensi: NaN pada input yang disentuh sebuah elemen output menyebar ke elemen itu; `Inf × 0` di dalam akumulasi menghasilkan NaN, bukan nol. Perbandingan toleransi memperlakukan NaN hanya sama dengan NaN dan infinity hanya sama bila tandanya sama (`Tolerance.Close`).

## 2. Backend compatibility matrix

| Kemampuan | Reference (Pure Go) | SIMD | OpenBLAS | Remote worker |
|---|---|---|---|---|
| MatMul rank-2 | ✅ | ❌ (tidak dinyatakan) | ✅ SGEMM/DGEMM | ✅ subset worker |
| MatMul batched rank≥3 | ✅ (broadcast penuh) | ❌ | ❌ ditolak terkontrol | Di luar subset worker: jatuh ke fallback referensi bila mendukung (lihat `remote_backend.go`) |
| dtype | F16, BF16, F32, F64 | — (hanya add/sub/mul untuk operasinya sendiri) | F32, F64 saja | F32/F64 pada subset worker |
| Layout input | Strided diterima | — | Contiguous saja | Contiguous pada subset |
| Layout output | Contiguous wajib | — | Contiguous wajib | Contiguous |
| Status coverage | `CoverageCPUReference` | Tidak ada entri MatMul | `CoverageCPUExperimental` | Eksperimental |

Sumber kebenaran matriks ini adalah `DefaultCPUCoverage()` di `src/compute/coverage.go`, yang diuji antara lain oleh `TestCoverageMatrixBatchedMatMulDeclarations`: SIMD secara eksplisit **tidak** mendeklarasikan MatMul, BLAS mendeklarasikannya eksperimental untuk F32/F64 contiguous, dan referensi mendeklarasikannya untuk keempat dtype float.

Konsekuensi praktis yang paling penting: **hari ini, batched MatMul hanya dijalankan oleh backend referensi Pure Go.** Itu bukan kegagalan diam-diam — pemilihan dan fallback dirancang agar hal itu terjadi secara eksplisit (§3), dan setiap backend lain menolak batched shape melalui `Supports` sebelum satu byte pun dieksekusi.

## 3. Pemilihan backend dan fallback

### 3.1 Registry (jalur seleksi)

Registry komputasi memilih backend pertama yang `Supports` invokasi konkret dalam urutan precedence eksplisit: OpenBLAS (10), SIMD (20), Referensi (30); urutan pendaftaran memecahkan seri. `Explain` mengembalikan keputusan terstruktur (backend yang dipertimbangkan, status dukungannya, yang dipilih, dan flag `Fallback` yang bernilai true bila yang dipilih adalah referensi setelah kandidat lain dipertimbangkan dan ditolak). Karena seleksi hanya berdasarkan `Supports`, fallback pada level ini terjadi **sebelum** eksekusi apa pun — tidak ada pekerjaan yang terulang dan tidak ada kegagalan runtime yang disembunyikan. `ExecuteWithBackendPreference` memakai urutan yang sama dengan kind pilihan pemanggil di depan (untuk keselarasan dengan plan compiled), tetap hanya memilih backend yang mendukung invokasi konkret.

Batas yang dinyatakan: bila backend terpilih kemudian **gagal saat eksekusi**, Registry tidak mencoba ulang diam-diam ke backend lain; errornya diteruskan apa adanya. Satu-satunya pengecualian yang disengaja adalah `RemoteBackend`, yang kontraknya secara eksplisit menjalankan fallback yang dikonfigurasi bila panggilan remote gagal (dan hanya bila fallback mendukung spesifikasi yang sama).

### 3.2 `compute.Run` langsung

`Run` tidak melakukan fallback apa pun: ia memvalidasi spesifikasi dan invokasi, memeriksa `Supports`, dan mengembalikan `ErrUnsupportedBackend` (dengan nama backend dan operasi) bila tidak didukung. Pemanggil yang menginginkan fallback harus memilihnya secara eksplisit (melalui Registry, RemoteBackend, atau pola executor di bawah). Tidak ada penularan diam-diam ke backend lain pada jalur ini.

### 3.3 Executor ONNX (jalur yang relevan untuk batched MatMul)

Executor memanggil kernel compute untuk node-node graf (termasuk `MatMul` dan reduce). Sejak T25.6, dispatch-nya adalah:

1. Bila backend utama mendukung invokasi konkret → jalankan di backend utama.
2. Bila tidak, dan backend utama bukan referensi, dan referensi internal mendukungnya → jalankan di referensi internal, naikkan pencacah `FallbackCount()` (dapat dibaca pemanggil untuk audit), dan hanya gagal bila fallback itu sendiri gagal — dengan pesan yang menyebut kedua backend.
3. Bila tidak ada yang mendukung → error kanonik dari `compute.Run` pada backend utama diteruskan.

Fallback hanya bersifat **seleksi** (sebelum eksekusi dimulai); kegagalan eksekusi runtime tidak pernah diulang pada backend lain. Dengan demikian executor yang dikonstruksi dengan backend BLAS akan tetap menjalankan MatMul batched ONNX secara benar lewat referensi, sementara MatMul rank-2 tetap di BLAS — dan jumlah pengalihan selalu dapat diaudit lewat `FallbackCount()`.

## 4. Konformansi numerik

Baseline pembanding adalah (a) loop naif independen di dalam suite konformansi dan (b) backend referensi itu sendiri untuk perbandingan antar-backend.

Toleransi yang dipakai adalah anggaran yang terdokumentasi di `compute.DefaultTolerance(OpMatMul, dtype)`, dengan kriteria `|got − want| ≤ Abs + Rel × max(|got|, |want|)`:

| dtype | Abs | Rel |
|---|---|---|
| Float64 | 1e-10 | 1e-9 |
| Float32 | 5e-5 | 5e-5 |
| Float16 | 32/1024 (epsilon format ×32) | 32/1024 |
| BFloat16 | 32/128 | 32/128 |

Sifat numerik per jalur:

- **Referensi:** akumulasi serial per dimensi-K dalam float64 untuk semua dtype (dibatasi pembulatan akhir), traversal paralel hanya antar baris/batch — elemen output yang sama selalu menerima urutan akumulasi yang sama, sehingga jalur batched dan jalur rank-2 menghasilkan nilai yang sama per batch.
- **OpenBLAS:** SGEMM/DGEMM memblokir dan mengurutkan ulang akumulasi; hasil rank-2 berbeda dari referensi pada orde toleransi di atas, bukan bit-identik. Perbedaan itu diperbolehkan secara terdokumentasi dan diuji terhadap toleransi yang sama (`TestOpenBLASMatMulDifferentialAgainstReference`).
- **SIMD:** tidak memiliki jalur MatMul, sehingga tidak ada divergensi numerik yang mungkin — invokasi MatMul selalu berakhir di referensi (executor/registry) dengan hasil referensi persis.
- **Executor batched via fallback:** hasil adalah hasil referensi apa adanya (bit-identik dengan menjalankan node yang sama pada backend referensi langsung).

Suite konformansi (`src/compute/batched_matmul_conformance_test.go`, plus `blas_batched_matmul_test.go` di bawah build tag `gotorch_blas`) mencakup: batch eksak dan broadcast (termasuk rank-4), fused MatMul+ReLU batched, penolakan terkontrol untuk rank-1/`K` tidak cocok/batch tak kompatibel/output salah bentuk, `K=0` dan `M=0`, nilai negatif/positif/nol-mendekati untuk F32 dan F64, propagasi NaN dan `Inf×0`, input strided (B transposed), seleksi registry (batched → referensi dengan `Fallback=true`; rank-2 → BLAS tanpa fallback), dan penolakan batched oleh backend BLAS. Suite executor (`src/interop/onnx_batched_matmul_test.go`) mencakup fallback batched pada backend rank-2-only, jalur rank-2 tanpa fallback, dan penolakan bentuk salah tanpa fallback terhitung.

## 5. Benchmark

Benchmark yang dapat direproduksi (sudah ada untuk rank-2 dan BLAS di `compute_benchmark_test.go`; baru untuk batched referensi di `batched_matmul_benchmark_test.go`):

```bash
go test ./src/compute/ -run '^$' -bench 'BenchmarkCPUReferenceBatchedMatMul' -benchmem
go test ./src/compute/ -run '^$' -bench 'BenchmarkCPUMatMulReference' -benchmem
# OpenBLAS asli (membutuhkan library termuat):
GOTORCH_OPENBLAS_LIBRARY=<path-libopenblas> go test -tags=gotorch_blas ./src/compute/ -run '^$' -bench 'BenchmarkCPUOpenBLASMatMul' -benchmem
```

Hasil lokal 9 Desember 2026 (Windows AMD64, Ryzen 5 5600G, Go 1.27.4, `-benchtime=20x`):

| Konfigurasi | ns/op | FLOP/s | peak heap | allocs/op |
|---|---:|---:|---:|---:|
| F32 batch=8 n=32 workers=1 | 10,220,690 | 51,297,259 | 2,473,984 B | 29 |
| F32 batch=8 n=64 workers=1 | 79,746,695 | 52,595,399 | 3,620,864 B | 29 |
| F32 batch=8 n=32 workers=4 | 11,293,110 | 46,425,825 | 2,547,712 B | 50 |
| F32 batch=8 n=64 workers=4 | 89,595,760 | 46,813,693 | 2,359,296 B | 49 |
| F64 batch=8 n=32 workers=1 | 10,355,680 | 50,628,550 | 2,613,248 B | 29 |
| F64 batch=8 n=64 workers=1 | 81,047,510 | 51,751,240 | 2,449,408 B | 29 |
| F64 batch=8 n=32 workers=4 | 10,927,500 | 47,979,296 | 2,712,400 B | 49 |
| F64 batch=8 n=64 workers=4 | 90,555,650 | 46,317,253 | 4,431,872 B | 49 |

Pembacaan jujur angka ini: jalur referensi Pure Go yang skalar berada di kisaran ±50 MFLOP/s pada ukuran ini, dan menambah worker pada ukuran tersebut tidak mempercepat (overhead paralelisasi mendominasi) — angka-angka ini adalah baseline pengukuran, bukan klaim performa. Tidak ada regresi pemilihan backend yang dapat diklaim dari pengukuran ini: seleksi backend tidak berubah oleh benchmark mana pun. Benchmark BLAS asli memerlukan library OpenBLAS pada mesin pengukur (dijalankan CI pada job `openblas-bench`); tidak ada angka BLAS yang diklaim dari mesin tanpa library tersebut.

## 6. Pemetaan terhadap acceptance criteria T25.6

- [x] Batched MatMul memenuhi kontrak operasi — §1, ditegakkan `Supports`/`matMulShapeOK` dan inferensi bentuk executor.
- [x] Seluruh backend yang menyatakan dukungan lulus pengujian — referensi (suite konformansi penuh) dan BLAS rank-2 (differential yang sudah ada + penolakan batched di bawah tag).
- [x] Broadcasting bekerja sesuai spesifikasi — kasus batch eksak, broadcast 1-lawan-4, dan rank-4 pada suite konformansi.
- [x] Hasil numerik antar-backend memenuhi toleransi — §4 dengan toleransi terdokumentasi per dtype; BLAS vs referensi diuji terhadap toleransi yang sama.
- [x] Fallback bekerja ketika backend utama tidak tersedia — seleksi registry (§3.1) dan fallback executor (§3.3), keduanya teruji termasuk pencacahan fallback.
- [x] Tidak ada silent fallback yang menyembunyikan kegagalan — fallback seleksi dapat diaudit (`Explain`, `FallbackCount`); kegagalan eksekusi tidak pernah diulang diam-diam (§3).
- [x] Benchmark tersedia dan dapat direproduksi — §5 dengan perintah dan angka lokal tercatat.
- [x] Tidak ada klaim performa tanpa bukti pengukuran — §5 menyatakan keterbatasan pengukuran secara eksplisit.
