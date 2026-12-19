# Compute Kernel Operations — Spesifikasi per Operasi

Dokumen ini mendefinisikan spesifikasi lengkap untuk setiap operasi kernel CPU compute yang terdaftar di `src/compute/cpu_reference.go`. Setiap operasi mencakup input, output, arity, dtype, rank, shape, layout, stride, aliasing, dan batas ukuran.

Ini adalah spesifikasi referensi untuk implementasi Pure Go. Jalur optimasi (SIMD, BLAS) harus differential-tested terhadap spesifikasi ini dan tidak boleh melanggar kontrak yang tercantum di bawah.

## Tabel operasi yang didukung

| Operasi | Kode | Kategori | Dtype | Rank input | Rank output | Layout | Aliasing input/output | Backend referensi | Backend SIMD |
|---------|------|----------|-------|------------|-------------|--------|------------------------|-------------------|--------------|
| add | `add` | Element-wise biner | float32, float64 | ≥0 (sama semua input) | Sama dengan input | Contiguous | Tidak diizinkan | Ya | Ya (contiguous) |
| sub | `sub` | Element-wise biner | float32, float64 | ≥0 (sama semua input) | Sama dengan input | Contiguous | Tidak diizinkan | Ya | Ya (contiguous) |
| mul | `mul` | Element-wise biner | float32, float64 | ≥0 (sama semua input) | Sama dengan input | Contiguous | Tidak diizinkan | Ya | Ya (contiguous) |
| div | `div` | Element-wise biner | float32, float64 | ≥0 (sama semua input) | Sama dengan input | Contiguous | Tidak diizinkan | Ya | Tidak |
| neg | `neg` | Element-wise unar | float32, float64 | ≥0 | Sama dengan input | Contiguous | Tidak diizinkan | Ya | Tidak |
| exp | `exp` | Element-wise unar | float32, float64 | ≥0 | Sama dengan input | Contiguous | Tidak diizinkan | Ya | Tidak |
| log | `log` | Element-wise unar | float32, float64 | ≥0 | Sama dengan input | Contiguous | Tidak diizinkan | Ya | Tidak |
| relu | `relu` | Aktivasi unar | float32, float64 | ≥0 | Sama dengan input | Contiguous | Tidak diizinkan | Ya | Tidak |
| sum | `sum` | Reduksi semua elemen | float32, float64 | ≥0 | 0 (skalar) | Contiguous | Tidak berlaku (output 1 elemen) | Ya | Tidak |
| mean | `mean` | Reduksi semua elemen | float32, float64 | ≥0 | 0 (skalar) | Contiguous | Tidak berlaku (output 1 elemen) | Ya | Tidak |
| matmul | `matmul` | Perkalian matriks batched | float32, float64 | ≥2 (dua input, batch broadcast) | ≥2 | Contiguous | Tidak diizinkan | Ya | Tidak |
| transpose | `transpose` | Permutasi sumbu (`Axes`) | float32, float64 | ≥0 | Sama dengan input | Contiguous output | Tidak diizinkan | Ya | Tidak |
| reshape | `reshape` | Ubah shape (numel sama) | float32, float64 | ≥0 | Shape output persis | Contiguous output | Tidak diizinkan | Ya | Tidak |
| conv2d | `conv2d` | Konvolusi NCHW (tanpa bias) | float32, float64 | 4 (x dan w) | 4 | Contiguous | Tidak diizinkan | Ya | Tidak |
| softmax | `softmax` | Aktivasi ternormalisasi | float32, float64 | ≥0 | Sama dengan input | Contiguous output | Tidak diizinkan | Ya | Tidak |
| abs | `abs` | Element-wise unar | float32, float64 | ≥0 | Sama dengan input | Contiguous output | Tidak diizinkan | Ya | Tidak |
| sqrt | `sqrt` | Element-wise unar | float32, float64 | ≥0 | Sama dengan input | Contiguous output | Tidak diizinkan | Ya | Tidak |
| sigmoid | `sigmoid` | Aktivasi unar | float32, float64 | ≥0 | Sama dengan input | Contiguous output | Tidak diizinkan | Ya | Tidak |
| tanh | `tanh` | Aktivasi unar | float32, float64 | ≥0 | Sama dengan input | Contiguous output | Tidak diizinkan | Ya | Tidak |
| gt | `gt` | Comparison biner | float32, float64 | ≥0 broadcast | Shape hasil broadcast | Contiguous output | Tidak diizinkan | Ya | Tidak |
| lt | `lt` | Comparison biner | float32, float64 | ≥0 broadcast | Shape hasil broadcast | Contiguous output | Tidak diizinkan | Ya | Tidak |
| eq | `eq` | Comparison biner | float32, float64 | ≥0 broadcast | Shape hasil broadcast | Contiguous output | Tidak diizinkan | Ya | Tidak |
| max | `max` | Element-wise biner | float32, float64 | ≥0 broadcast | Shape hasil broadcast | Contiguous output | Tidak diizinkan | Ya | Tidak |
| min | `min` | Element-wise biner | float32, float64 | ≥0 broadcast | Shape hasil broadcast | Contiguous output | Tidak diizinkan | Ya | Tidak |
| sum_axes | `sum_axes` | Reduksi axis-aware | float32, float64 | ≥0 | Bergantung axes/keepDims | Contiguous output | Tidak diizinkan | Ya | Tidak |
| mean_axes | `mean_axes` | Reduksi axis-aware | float32, float64 | ≥0 | Bergantung axes/keepDims | Contiguous output | Tidak diizinkan | Ya | Tidak |
| concat | `concat` | Shape/indexing | float32, float64 | sama rank kecuali axis | gabungan axis | Contiguous output | Tidak diizinkan | Ya | Tidak |
| stack | `stack` | Shape/indexing | float32, float64 | shape sama | rank+1 | Contiguous output | Tidak diizinkan | Ya | Tidak |
| split | `split` | Shape/indexing | float32, float64 | 1 input | N output | Contiguous output | Tidak diizinkan | Ya | Tidak |
| where | `where` | Mask/select | float32, float64 | 3 input same-shape | Sama dengan input | Contiguous output | Tidak diizinkan | Ya | Tidak |
| gather | `gather` | Indexing | float32, float64 data, int32/int64 index | 2 input | shape index | Contiguous output | Tidak diizinkan | Ya | Tidak |
| scatter | `scatter` | Indexing | float32, float64 data/src, int32/int64 index | 3 input | shape data | Contiguous output | Tidak diizinkan | Ya | Tidak |

> **Catatan:** Comparison `gt/lt/eq` mengembalikan mask float 0/1 pada dtype yang sama (kontrak bool-mask end-to-end belum tersedia). `gather/scatter` menerima index `int32/int64`; index negatif dinormalisasi dan bounds dicek. Katalog/prioritas operasi dipelihara di dokumen perencanaan maintainer internal.

---

## 1. add — Penjumlahan elemen-wise

| Aspek | Spesifikasi |
|-------|-------------|
| **Nama operasi** | `add` |
| **Kategori** | Element-wise biner |
| **Arity** | 2 input, 1 output |
| **Input** | Dua tensor dengan dtype dan shape yang sama |
| **Output** | Satu tensor dengan dtype dan shape yang sama sebagai input |
| **Dtype** | `float32`, `float64` (keduanya harus sama) |
| **Rank** | ≥0 (skalar hingga rank sembarang), semua input harus rank yang sama |
| **Shape** | Same-shape, atau broadcast-compatible untuk operasi biner yang mendukung broadcasting; output harus shape hasil broadcast |
| **Layout** | `Contiguous` saja |
| **Stride** | Input/output harus contiguous (stride standar row-major); non-contiguous ditolak |
| **Aliasing** | Input dan output tidak boleh alias storage yang sama; output adalah alokasi independen |
| **Batas ukuran** | `numel` dan byte span dicek overflow sebelum alokasi; `ErrShapeOverflow` jika melebihi `math.MaxInt64` |
| **Error** | `ErrInvalidArgument` jika arity tidak 2, `ErrUnsupportedBackend` jika shape tidak sama (dilihat oleh `Supens`), `ErrUnsupportedDType` jika bukan float16/bfloat16/float32/float64, `ErrInvalidLayout` jika bukan contiguous |
| **Numerik** | IEEE-754, urutan elemen row-major deterministik |
| **Toleransi (Abs / Rel)** | float32: 1e-6 / 1e-5; float64: 1e-12 / 1e-10 |
| **Edge case** | Skalar (rank-0) OK; dimensi nol (numel=0) tidak melakukan komputasi; shape tidak cocok → `ErrUnsupportedBackend`; dtype tidak didukung → `ErrUnsupportedDType` |
| **Referensi autograd** | `addBackward`: grad ke masing-masing input sama dengan upstream gradient (grad × 1, grad × 1) |

---

## 2. sub — Pengurangan elemen-wise

| Aspek | Spesifikasi |
|-------|-------------|
| **Nama operasi** | `sub` |
| **Kategori** | Element-wise biner |
| **Arity** | 2 input, 1 output |
| **Input** | Dua tensor dengan dtype dan shape yang sama |
| **Output** | Satu tensor dengan dtype dan shape yang sama sebagai input |
| **Dtype** | `float32`, `float64` |
| **Rank** | ≥0, semua input rank yang sama |
| **Shape** | Semua input dan output shape sama persis |
| **Layout** | `Contiguous` saja |
| **Stride** | Contiguous; non-contiguous ditolak |
| **Aliasing** | Input dan output tidak boleh alias |
| **Batas ukuran** | Overflow check pada `numel` dan byte span |
| **Error** | Sama dengan `add` |
| **Numerik** | IEEE-754, deterministik |
| **Toleransi (Abs / Rel)** | float32: 1e-6 / 1e-5; float64: 1e-12 / 1e-10 |
| **Edge case** | Skalar (rank-0) OK; dimensi nol (numel=0) tidak melakukan komputasi; shape tidak cocok → `ErrUnsupportedBackend`; dtype tidak didukung → `ErrUnsupportedDType` |
| **Referensi autograd** | Belum terdaftar di autograd builtin (hanya add, mul, sum) |

---

## 3. mul — Perkalian elemen-wise

| Aspek | Spesifikasi |
|-------|-------------|
| **Nama operasi** | `mul` |
| **Kategori** | Element-wise biner |
| **Arity** | 2 input, 1 output |
| **Input** | Dua tensor dengan dtype dan shape yang sama |
| **Output** | Satu tensor dengan dtype dan shape yang sama |
| **Dtype** | `float32`, `float64` |
| **Rank** | ≥0 |
| **Shape** | Equal-shape semua operand |
| **Layout** | `Contiguous` saja |
| **Stride** | Contiguous |
| **Aliasing** | Tidak boleh alias input/output |
| **Batas ukuran** | Overflow check |
| **Error** | Sama dengan `add` |
| **Numerik** | IEEE-754, deterministik |
| **Toleransi (Abs / Rel)** | float32: 1e-6 / 1e-5; float64: 1e-12 / 1e-10 |
| **Edge case** | Skalar (rank-0) OK; dimensi nol (numel=0) tidak melakukan komputasi; shape tidak cocok → `ErrUnsupportedBackend`; dtype tidak didukung → `ErrUnsupportedDType` |
| **Referensi autograd** | `mulBackward`: grad ke input ke-1 = upstream × input ke-2, grad ke input ke-2 = upstream × input ke-1 |

---

## 4. div — Pembagian elemen-wise

| Aspek | Spesifikasi |
|-------|-------------|
| **Nama operasi** | `div` |
| **Kategori** | Element-wise biner |
| **Arity** | 2 input, 1 output |
| **Input** | Dua tensor dengan dtype dan shape yang sama |
| **Output** | Satu tensor dengan dtype dan shape yang sama |
| **Dtype** | `float32`, `float64` |
| **Rank** | ≥0 |
| **Shape** | Equal-shape |
| **Layout** | `Contiguous` saja |
| **Stride** | Contiguous |
| **Aliasing** | Tidak boleh alias |
| **Batas ukuran** | Overflow check |
| **Error** | `ErrInvalidArgument` arity, `ErrUnsupportedBackend` shape tidak sama, `ErrUnsupportedDType`, `ErrInvalidLayout`; pembagian dengan nol mengikuti perilaku IEEE-754 (Inf, NaN) tanpa error runtime |
| **Numerik** | IEEE-754 division; nol pembawa hasil Inf/NaN sesuai standar |
| **Toleransi (Abs / Rel)** | float32: 1e-6 / 1e-5; float64: 1e-12 / 1e-10 |
| **Edge case** | Skalar (rank-0) OK; dimensi nol (numel=0) tidak melakukan komputasi; shape tidak cocok → `ErrUnsupportedBackend`; dtype tidak didukung → `ErrUnsupportedDType`; x=0 → +Inf atau -Inf sesuai tanda x; x<0 → NaN |
| **Referensi autograd** | Belum terdaftar di autograd builtin |

---

## 5. neg — Negasi unar

| Aspek | Spesifikasi |
|-------|-------------|
| **Nama operasi** | `neg` |
| **Kategori** | Element-wise unar |
| **Arity** | 1 input, 1 output |
| **Input** | Satu tensor |
| **Output** | Satu tensor dengan shape dan dtype yang sama |
| **Dtype** | `float32`, `float64` |
| **Rank** | ≥0 |
| **Shape** | Output shape sama dengan input |
| **Layout** | `Contiguous` saja |
| **Stride** | Contiguous |
| **Aliasing** | Tidak boleh alias input/output |
| **Batas ukuran** | Overflow check |
| **Error** | `ErrInvalidArgument` arity, `ErrUnsupportedDType`, `ErrInvalidLayout` |
| **Numerik** | `-x`, IEEE-754, `-(-0) = -0`, `NaN` tetap `NaN` |
| **Toleransi (Abs / Rel)** | float32: 1e-6 / 1e-5; float64: 1e-12 / 1e-10 |
| **Edge case** | Skalar (rank-0) OK; dimensi nol (numel=0) tidak melakukan komputasi; dtype tidak didukung → `ErrUnsupportedDType`; `-0` tetap `-0`; `NaN` tetap `NaN` |
| **Referensi autograd** | Belum terdaftar di autograd builtin |

---

## 6. exp — Eksponensial unar

| Aspek | Spesifikasi |
|-------|-------------|
| **Nama operasi** | `exp` |
| **Kategori** | Element-wise unar (math) |
| **Arity** | 1 input, 1 output |
| **Input** | Satu tensor |
| **Output** | Satu tensor dengan shape dan dtype yang sama |
| **Dtype** | `float32`, `float64` |
| **Rank** | ≥0 |
| **Shape** | Output sama dengan input |
| **Layout** | `Contiguous` saja |
| **Stride** | Contiguous |
| **Aliasing** | Tidak boleh alias |
| **Batas ukuran** | Overflow check |
| **Error** | `ErrInvalidArgument`, `ErrUnsupportedDType`, `ErrInvalidLayout` |
| **Numerik** | `math.Exp(x)`; overflow ke `Inf`, underflow ke `0` sesuai IEEE-754 |
| **Toleransi (Abs / Rel)** | float32: 2e-6 / 2e-5; float64: 2e-12 / 2e-10 |
| **Domain** | Semua nilai float valid; tidak ada pembatasan domain |
| **Edge case** | Skalar (rank-0) OK; dimensi nol (numel=0) tidak melakukan komputasi; dtype tidak didukung → `ErrUnsupportedDType`; overflow → `+Inf`; underflow → `0`; `NaN` tetap `NaN` |
| **Referensi autograd** | Belum terdaftar di autograd builtin |

---

## 7. log — Logaritma natural unar

| Aspek | Spesifikasi |
|-------|-------------|
| **Nama operasi** | `log` |
| **Kategori** | Element-wise unar (math) |
| **Arity** | 1 input, 1 output |
| **Input** | Satu tensor |
| **Output** | Satu tensor dengan shape dan dtype yang sama |
| **Dtype** | `float32`, `float64` |
| **Rank** | ≥0 |
| **Shape** | Output sama dengan input |
| **Layout** | `Contiguous` saja |
| **Stride** | Contiguous |
| **Aliasing** | Tidak boleh alias |
| **Batas ukuran** | Overflow check |
| **Error** | `ErrInvalidArgument`, `ErrUnsupportedDType`, `ErrInvalidLayout` |
| **Numerik** | `math.Log(x)`; `x <= 0` menghasilkan `-Inf` atau `NaN` sesuai IEEE-754 |
| **Toleransi (Abs / Rel)** | float32: 2e-6 / 2e-5; float64: 2e-12 / 2e-10 |
| **Domain** | `x > 0` untuk hasil finite; `x <= 0` menghasilkan `-Inf` (x=0) atau `NaN` (x<0) |
| **Edge case** | Skalar (rank-0) OK; dimensi nol (numel=0) tidak melakukan komputasi; dtype tidak didukung → `ErrUnsupportedDType`; `log(0)` = `-Inf`; `log(negatif)` = `NaN`; `NaN` tetap `NaN` |
| **Referensi autograd** | Belum terdaftar di autograd builtin |

---

## 8. relu — Rectified Linear Unit

| Aspek | Spesifikasi |
|-------|-------------|
| **Nama operasi** | `relu` |
| **Kategori** | Aktivasi unar |
| **Arity** | 1 input, 1 output |
| **Input** | Satu tensor |
| **Output** | Satu tensor dengan shape dan dtype yang sama |
| **Dtype** | `float32`, `float64` |
| **Rank** | ≥0 |
| **Shape** | Output sama dengan input |
| **Layout** | `Contiguous` saja |
| **Stride** | Contiguous |
| **Aliasing** | Tidak boleh alias |
| **Batas ukuran** | Overflow check |
| **Error** | `ErrInvalidArgument`, `ErrUnsupportedDType`, `ErrInvalidLayout` |
| **Numerik** | `max(0, x)`; `NaN` dipropagasi (`NaN` input → `NaN` output) |
| **Toleransi (Abs / Rel)** | float32: 1e-6 / 1e-5; float64: 1e-12 / 1e-10 |
| **Edge case** | Skalar (rank-0) OK; dimensi nol (numel=0) tidak melakukan komputasi; dtype tidak didukung → `ErrUnsupportedDType`; `NaN` input → `NaN` output; `-0` → `-0` (max(0, -0) = 0) |
| **Referensi autograd** | Belum terdaftar di autograd builtin |

---

## 9. sum — Reduksi semua elemen ke skalar

| Aspek | Spesifikasi |
|-------|-------------|
| **Nama operasi** | `sum` |
| **Kategori** | Reduksi |
| **Arity** | 1 input, 1 output |
| **Input** | Satu tensor |
| **Output** | Satu tensor rank-0 (skalar, 1 elemen) |
| **Dtype** | `float32`, `float64` |
| **Rank** | Input ≥0; output selalu 0 |
| **Shape** | Input bentuk sembarang; output `[ ]` (rank 0) |
| **Layout** | `Contiguous` untuk input; output contiguous |
| **Stride** | Input contiguous |
| **Aliasing** | Output adalah alokasi independen 1 elemen |
| **Batas ukuran** | Overflow check pada `numel` input; `ErrShapeOverflow` |
| **Error** | `ErrInvalidArgument` arity, `ErrUnsupportedDType`, `ErrInvalidLayout`; `sum` pada tensor kosong = 0 (tidak error); `mean` pada tensor kosong = `ErrInvalidArgument` |
| **Numerik** | Akumulasi dalam `float64`, cast sekali ke output dtype; urutan traversal row-major deterministik |
| **Toleransi (Abs / Rel)** | float32: 2e-5 / 2e-5; float64: 2e-11 / 2e-10 |
| **Empty input** | `sum` pada tensor kosong = 0; `mean` pada tensor kosong mengembalikan `ErrInvalidArgument` |
| **Edge case** | Skalar (rank-0) OK; dimensi nol (numel=0) → sum = 0, mean = error; dtype tidak didukung → `ErrUnsupportedDType` |
| **Referensi autograd** | `sumBackward`: grad ke input = gradient skalar yang dibroadcast ke semua elemen input |

---

## 10. mean — Rata-rata semua elemen ke skalar

| Aspek | Spesifikasi |
|-------|-------------|
| **Nama operasi** | `mean` |
| **Kategori** | Reduksi |
| **Arity** | 1 input, 1 output |
| **Input** | Satu tensor |
| **Output** | Satu tensor rank-0 (skalar) |
| **Dtype** | `float32`, `float64` |
| **Rank** | Input ≥0; output selalu 0 |
| **Shape** | Input sembarang; output `[ ]` |
| **Layout** | `Contiguous` |
| **Stride** | Input contiguous |
| **Aliasing** | Output independen |
| **Batas ukuran** | Overflow check pada `numel` |
| **Error** | `ErrInvalidArgument` jika arity salah atau input kosong (mean of empty) |
| **Numerik** | Akumulasi `float64`, bagi dengan `n`, cast ke output dtype |
| **Toleransi (Abs / Rel)** | float32: 2e-5 / 2e-5; float64: 2e-11 / 2e-10 |
| **Empty input** | `ErrInvalidArgument: mean of empty tensor` |
| **Edge case** | Skalar (rank-0) OK; dimensi nol (numel=0) → `ErrInvalidArgument`; dtype tidak didukung → `ErrUnsupportedDType` |
| **Referensi autograd** | Tidak terpisah dari sum di autograd builtin |

---

## 11. matmul — Perkalian matriks rank-2

| Aspek | Spesifikasi |
|-------|-------------|
| **Nama operasi** | `matmul` |
| **Kategori** | Aljabar linear |
| **Arity** | 2 input, 1 output |
| **Input** | Dua tensor rank-2: `A [m, k]`, `B [k, n]` |
| **Output** | Satu tensor rank-2: `C [m, n]` = `A @ B` |
| **Dtype** | `float32`, `float64` |
| **Rank** | Kedua input harus rank-2; output rank-2 |
| **Shape** | `A[1] == B[0]` (dimensi dalam cocok); output `[A[0], B[1]]` |
| **Layout** | `Contiguous` saja |
| **Stride** | Contiguous row-major untuk semua tensor |
| **Aliasing** | Output tidak boleh alias input apa pun |
| **Batas ukuran** | Overflow check pada `m*k`, `k*n`, `m*n` dan byte span |
| **Error** | `ErrInvalidArgument` arity/rank, `ErrUnsupportedBackend` jika dimensi dalam tidak cocok, `ErrUnsupportedDType`, `ErrInvalidLayout` |
| **Numerik** | Akumulasi `float64`, cast sekali ke output dtype; urutan row-major deterministik |
| **Toleransi (Abs / Rel)** | float32: 5e-5 / 5e-5; float64: 1e-10 / 1e-9 |
| **Edge case** | Skalar tidak berlaku (rank-2 wajar); dimensi nol (mis. [2,0] @ [0,3] = [2,3] nol); shape tidak cocok → `ErrUnsupportedBackend`; dtype tidak didukung → `ErrUnsupportedDType` |
| **Referensi autograd** | Belum terdaftar di autograd builtin |

---

## Kontrak final per operasi declared (compute reference)

Kontrak ini berlaku untuk implementasi yang dideklarasikan di `src/compute/cpu_reference.go` dan `DefaultCPUCoverage`. Jika perilaku belum diimplementasikan/dideklarasikan, statusnya bukan supported.

| Op | Arity | Shape input | Shape output | Dtype | Error/domain | Empty/edge case |
|---|---:|---|---|---|---|---|
| `add,sub,mul,div,max,min` | 2 | broadcast-compatible | shape hasil broadcast | float16/bfloat16/float32/float64 | shape tidak kompatibel -> `ErrUnsupportedBackend`; dtype/layout tidak didukung -> `ErrUnsupportedBackend` via Supports | numel 0: no-op; `div` by zero mengikuti IEEE-754 (`Inf/NaN`) |
| `gt,lt,eq` | 2 | broadcast-compatible | shape hasil broadcast, dtype sama dengan input | float16/bfloat16/float32/float64 | sama seperti biner | mask float 0/1; NaN mengikuti perbandingan Go/IEEE-754 (`eq` NaN==NaN false) |
| `neg,abs,exp,log,sqrt,sigmoid,tanh,relu` | 1 | sama dengan output | sama dengan input | float16/bfloat16/float32/float64 | invalid input/layout/dtype -> error bertipe/unsupported | `log(0)=-Inf`, `log(<0)=NaN`, `sqrt(<0)=NaN`, `relu(NaN)=NaN` (IEEE-754/math) |
| `sum` | 1 | rank >= 0 | rank-0 scalar | float16/bfloat16/float32/float64 | unsupported/invalid -> error bertipe | sum empty = 0 |
| `mean` | 1 | rank >= 0 | rank-0 scalar | float16/bfloat16/float32/float64 | empty -> `ErrInvalidArgument` | mean empty error |
| `sum_axes,mean_axes` | 1 | rank >= 0 | reduced shape berdasarkan `Axes`,`KeepDims` | float16/bfloat16/float32/float64 | axis invalid/duplikat/out-of-range -> `ErrInvalidArgument`; shape mismatch -> `ErrUnsupportedBackend` | `Axes` kosong = semua axis; axis negatif dinormalisasi; mean atas reduksi kosong -> `ErrInvalidArgument` |
| `matmul` | 2 | rank>=2 `[...,m,k]`,`[...,k,n]` batch broadcast-compatible | `[batch...,m,n]` | float16/bfloat16/float32/float64 | inner mismatch/batch mismatch -> `ErrUnsupportedBackend` | dim nol mengikuti aritmatika matriks (hasil nol bila dim reduksi nol); backend SIMD/BLAS tetap rank-2 saja |
| `transpose` | 1 | rank >= 0; `Axes` = permutasi valid | dims terpermutasi sesuai `Axes` | float16/bfloat16/float32/float64 | permutasi tidak valid -> `ErrUnsupportedBackend` | permutasi identitas = salinan |
| `reshape` | 1 | numel input == numel output | shape output persis | float16/bfloat16/float32/float64 | numel mismatch -> `ErrUnsupportedBackend` | urutan elemen row-major dipertahankan |
| `conv2d` | 2 | x `[N,Cin,H,W]`, w `[Cout,Cin/groups,KH,KW]`; `Stride/Padding/Dilation/Groups` di `KernelSpec` | `[N,Cout,Hout,Wout]` | float16/bfloat16/float32/float64 | channel/groups/shape mismatch -> `ErrUnsupportedBackend` | tanpa bias (tambahkan sebagai add terpisah); akumulasi float64 urutan ic,kh,kw |
| `softmax` | 1 | rank >= 0; `Axes` kosong = sumbu terakhir, atau satu sumbu | sama dengan input | float16/bfloat16/float32/float64 | axis invalid -> `ErrUnsupportedBackend` | stabil numerik (maks per irisan dikurangkan) |
| `layer_norm` | 3 (x,gamma,beta) | x rank >= 1; gamma/beta rank-1 sepanjang dimensi terakhir x | sama dengan x | float16/bfloat16/float32/float64, dtype sama | `Epsilon` wajib positif finite; shape/dtype mismatch -> `ErrUnsupportedBackend` | varian biased: mean, mean((x-mean)^2), inverse = 1/sqrt(var+eps); akumulasi float64 |
| `fused_layer_norm_matmul` | 4 (x,gamma,beta,w) | x rank-2 `[m,k]`; gamma/beta `[k]`; w `[k,n]` | `[m,n]` | float16/bfloat16/float32/float64, dtype sama | `Epsilon` wajib positif finite; shape mismatch -> `ErrUnsupportedBackend` | satu dispatch; nilai ternormalisasi dibulatkan ke dtype storage sebelum akumulasi matmul, sehingga identik dengan layer_norm lalu matmul |
| `fused_add_relu`, `fused_add_add`, `fused_mul_add`, `fused_mul_mul`, `fused_elementwise_chain` | 2-3 | broadcast-compatible seperti op biner/terner terkait | shape broadcast hasil | float16/bfloat16/float32/float64 | sama seperti padanan unfused | satu dispatch tanpa tensor intermediate; `fused_matmul_relu` = matmul (termasuk batched) + epilog relu |
| `concat` | N>=1 | rank sama, semua dim sama kecuali axis | dim axis = jumlah input | float16/bfloat16/float32/float64 | axis/shape mismatch -> `ErrUnsupportedBackend` | N>=1; axis negatif dinormalisasi |
| `stack` | N>=1 | shape sama persis | rank+1, dim axis = N | float16/bfloat16/float32/float64 | axis/shape mismatch -> `ErrUnsupportedBackend` | axis dalam `[0,rank]` |
| `split` | 1 in, N>=1 out | rank sama; dim non-axis sama | jumlah dim axis output == dim axis input | float16/bfloat16/float32/float64 | mismatch -> `ErrUnsupportedBackend` | multi-output; output contiguous |
| `where` | 3 | same-shape cond,x,y | same-shape | float16/bfloat16/float32/float64 | shape mismatch -> `ErrUnsupportedBackend` | mask float: `cond!=0 ? x : y` |
| `gather` | 2 (data,index) | data/index rank sama; dim non-axis sama | shape index | data float16/bfloat16/float32/float64; index int32/int64 | index out-of-bounds -> `ErrOutOfBounds`; shape/dtype mismatch -> `ErrUnsupportedBackend` | index negatif dinormalisasi; bounds dicek |
| `scatter` | 3 (data,index,src) | rank sama; index/src shape sama; non-axis cocok data | shape data | data/src float16/bfloat16/float32/float64; index int32/int64 | index out-of-bounds -> `ErrOutOfBounds` | output copy data lalu scatter src; index negatif dinormalisasi |

### Keputusan kontrak comparison bool-mask

- Kontrak compute reference saat ini adalah float16/bfloat16/float32/float64. `gt/lt/eq` mengembalikan **mask float 0/1** pada dtype yang sama.
- Float16/BFloat16 dibaca ke float64, dioperasikan, lalu dibulatkan **round-to-nearest-even** ke dtype storage satu kali per elemen output (akumulasi float64 untuk reduksi dan matmul). SIMD dan OpenBLAS tetap float32/float64 saja. Autograd, NN, dan tensor arithmetic belum menerima Float16/BFloat16.
- Bool-mask end-to-end baru bisa menjadi kontrak final setelah output bool didukung oleh compute/tensor/autograd/registry/serialization secara konsisten. Sampai saat itu, bool-mask tidak diklaim.

## Kontrak lintas semua operasi

### 1. Input dan output

- Setiap operasi menerima `[]Argument` input dan `[]Argument` output (lihat `compute.Invocation`).
- Output dialokasi oleh pemanggil; backend hanya menulis ke output yang disediakan.
- Backend tidak boleh menahan `Invocation`, slices, atau storage handle setelah `Execute` kembali.

### 2. Arity

- Arity didefinisikan per operasi di tabel di atas (1 untuk unar, 2 untuk biner/reduksi).
- Backend memvalidasi `len(call.Inputs)` sebelum eksekusi.

### 3. Dtype

- Hanya `float32` dan `float64` yang didukung untuk komputasi referensi.
- `dtype.DType.Valid()` harus mengembalikan `true`.
- Semua input dan output dalam satu pemanggilan harus memiliki dtype yang sama.

### 4. Rank

- Rank adalah jumlah dimensi di `shape.Shape`.
- Operasi elemen-wise menerima rank ≥0 (skalar hingga rank sembarang).
- `matmul` mengharuskan rank-2 untuk kedua input.
- `sum`/`mean` menerima rank ≥0, output selalu rank-0.

### 5. Shape

- Bentuk input dan output ditetapkan per operasi di tabel di atas.
- Bentuk tidak cocok menghasilkan `errs.ErrUnsupportedBackend` (karena `Backend.Supens` dievaluasi sebelum eksekusi dalam `compute.Run`).
- Operasi biner reference (`add,sub,mul,div,max,min,gt,lt,eq`) mendukung broadcasting multidimensi; output harus shape hasil broadcast. Operasi lain mengikuti kontrak shape spesifiknya.

### 6. Layout

- Hanya `tensor.LayoutContiguous` yang didukung oleh backend referensi.
- `LayoutStrided` diterima oleh metadata tetapi ditolak oleh `Supports()` untuk semua kernel saat ini.

### 7. Stride

- Stride diukur dalam elemen.
- Negative strides tidak didukung.
- Contiguous berarti stride adalah standar row-major: `strides[i] = product(dims[i+1:])`.

### 8. Aliasing

- Input dan output dalam satu pemanggilan tidak boleh merujuk ke storage yang sama.
- View tensor (Slice, Narrow, Select, Reshape, Transpose, BroadcastTo)Retain storage yang sama dengan induk; mutasi melalui satu terlihat melalui alias lainnya.
- `Copy` dan `Contiguous` selalu mengembalikan alokasi independen.

### 9. Batas ukuran (overflow)

- `numel`, byte span, offset, dan perhitungan alokasi dicek untuk overflow signed integer sebelum alokasi atau slicing.
- `byteOffset` menolak `base > (MaxInt64 - delta) / width` pattern.
- `ErrShapeOverflow` dikembalikan saat deteksi overflow.

### 10. Konteks dan cancellation

- Setiap `Execute` menerima `context.Context`.
- Cancellation diperiksa pada batas aman (setiap 1024 elemen untuk loop elemen-wise, setiap baris untuk matmul).
- Jika context sudah dibatalkan sebelum eksekusi, `ctx.Err()` dikembalikan segera.

### 11. Error

- Semua error mengikuti `errs` sentinel dan mendukung `errors.Is`/`errors.As`.
- Input pengguna yang tidak valid menghasilkan error, bukan panic.
- Kategori error: input (`ErrInvalidArgument`, `ErrInvalidShape`, `ErrInvalidLayout`), unsupported (`ErrUnsupportedDType`, `ErrUnsupportedOperation`, `ErrUnsupportedBackend`), resource (`ErrResourceExhausted`), internal (`ErrInternal`).

---

## Status implementasi saat ini

| Operasi | Referensi Pure Go | SIMD | Autograd backward |
|---------|-------------------|------|-------------------|
| add | ✅ | ✅ | ✅ |
| sub | ✅ | ✅ | ❌ |
| mul | ✅ | ✅ | ✅ |
| div | ✅ | ❌ | ❌ |
| neg | ✅ | ❌ | ❌ |
| exp | ✅ | ❌ | ❌ |
| log | ✅ | ❌ | ❌ |
| relu | ✅ | ❌ | ❌ |
| sum | ✅ | ❌ | ✅ |
| mean | ✅ | ❌ | ❌ |
| matmul | ✅ | ❌ | ❌ |

---

## Catatan

- Spesifikasi ini mencakup semua operasi yang terdaftar di `compute.OpAdd` hingga `compute.OpMatMul`.
- Autograd builtin saat ini hanya mendaftarkan `add`, `mul`, dan `sum` (lihat `src/autograd/ops.go`). Operasi lain dapat ditambahkan dalam tugas Autograd berikutnya.
- SIMS backend hanya mendukung `add`, `sub`, `mul` dengan layout contiguous dan ukuran ≥ `simdMinElements` (32 elemen); di bawah ambang tersebut fallback ke referensi Pure Go.
- Dokumentasi broadcasting tersedia di `docs/public/guides/CORE_CONTRACTS.md` (bagian Broadcasting rules).

---

## Differential Testing — Optimized vs Reference

Setiap backend optimasi (SIMD, BLAS) harus differential-tested terhadap Pure Go reference dengan fixture deterministik. Toleransi per operasi/dtype didefinisikan di `src/compute/tolerance.go` dan tercantum di spesifikasi di atas.

| Backend | Operasi yang diuji differential | File test | Status |
|---------|--------------------------------|-----------|--------|
| SIMD (amd64/arm64, GOEXPERIMENT=simd) | add, sub, mul (float32/float64) | `src/compute/simd_backend_test.go:TestSIMDBackendDifferentialAgainstReference` | ✅ |
| OpenBLAS (gotorch_blas tag) | matmul (float32/float64) | `src/compute/blas_backend_test.go:TestOpenBLASMatMulDifferentialAgainstReference` | ✅ |
| Referensi Pure Go (semua operasi) | add, sub, mul, div, neg, exp, log, relu, sum, mean, matmul | `src/compute/cpu_reference_test.go` | ✅ |

Operasi yang belum memiliki backend optimasi (div, neg, exp, log, relu, mean, matmul di SIMD; semua di BLAS selain matmul) tidak memiliki jalur optimasi yang perlu differential-tested. Saat backend optimasi baru ditambahkan, differential test terhadap referensi harus ditambahkan dalam perubahan yang sama.

Fixture deterministik mencakup:
- Nilai acak dengan magnitudo bervariasi (10^-6 hingga 10^6)
- Nilai edge IEEE-754: -0, +Inf, -Inf, NaN, smallest non-zero float64
- Ukuran yang melewati ambang SIMD (32 elemen) dengan sisa skalar
- Urutan akumulasi deterministik (row-major, float64 untuk reduksi)

