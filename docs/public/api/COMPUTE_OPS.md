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
| matmul | `matmul` | Perkalian matriks rank-2 | float32, float64 | 2 (dua input) | 2 | Contiguous | Tidak diizinkan | Ya | Tidak |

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
| **Shape** | Semua input dan output harus memiliki shape yang sama persis (equal-shape, tidak ada broadcasting) |
| **Layout** | `Contiguous` saja |
| **Stride** | Input/output harus contiguous (stride standar row-major); non-contiguous ditolak |
| **Aliasing** | Input dan output tidak boleh alias storage yang sama; output adalah alokasi independen |
| **Batas ukuran** | `numel` dan byte span dicek overflow sebelum alokasi; `ErrShapeOverflow` jika melebihi `math.MaxInt64` |
| **Error** | `ErrInvalidArgument` jika arity tidak 2, `ErrUnsupportedBackend` jika shape tidak sama (dilihat oleh `Supens`), `ErrUnsupportedDType` jika bukan float32/float64, `ErrInvalidLayout` jika bukan contiguous |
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
- Tidak ada broadcasting di jalur referensi saat ini.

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

