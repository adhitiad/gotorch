# TASK 4 — Dtype and Numerical Policy Matrix (T4.2)

> **Status:** Draft audit/policy artifact for TASK_4 T4.2
> **Tanggal:** 2026-12-04
> **Sumber kanonik:** `src/dtype/dtype.go`, `src/tensor/data.go`, `src/tensor/cast.go`, `src/compute/cpu_reference.go`, `src/compute/coverage.go`, `src/autograd/tape.go`, `src/autograd/rules.go`, `docs/public/api/COMPUTE_OPS.md`, `docs/public/api/AUTOGRAD_API.md`
> **Batas:** Dokumen ini mendeskripsikan perilaku yang dapat diverifikasi di source saat ini. Klaim dukungan hanya berlaku jika ada implementasi, tes, dan kontrak yang sesuai.

## 1. Matriks dtype otoritatif

| DType | Storage/bit representation | Tensor Read/Write | Tensor Cast | CPU Compute reference | SIMD/BLAS | Autograd differentiable | Quantization/numerical path | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Bool` | 1 byte, nilai 0/1 | Ya (`bool`) | Ya (eksplisit, lossy rules) | Tidak | Tidak | Tidak | N/A | Storage/interop only |
| `Int8` | 1 byte signed | Ya | Ya | Tidak | Tidak | Tidak | Quantized/interop use cases | Storage/cast only |
| `Int16` | 2 byte signed | Ya | Ya | Tidak | Tidak | Tidak | N/A | Storage/cast only |
| `Int32` | 4 byte signed | Ya | Ya | Tidak | Tidak | Tidak | N/A | Storage/cast only |
| `Int64` | 8 byte signed | Ya | Ya | Tidak | Tidak | Tidak | N/A | Storage/cast only |
| `Uint8` | 1 byte unsigned | Ya | Ya | Tidak | Tidak | Tidak | N/A | Storage/cast only |
| `Uint16` | 2 byte unsigned | Ya | Ya | Tidak | Tidak | Tidak | N/A | Storage/cast only |
| `Uint32` | 4 byte unsigned | Ya | Ya | Tidak | Tidak | Tidak | N/A | Storage/cast only |
| `Uint64` | 8 byte unsigned | Ya | Ya | Tidak | Tidak | Tidak | N/A | Storage/cast only |
| `Float16` | 2 byte IEEE 754 binary16 bit pattern (`tensor.Float16Bits`) | Ya (raw bits) | Ya (round-to-nearest-even) | Ya (reference CPU; akumulasi float64, satu pembulatan RNE per output) | Tidak | Tidak | Ada konversi/storage di quantization/training | Reference compute + storage/cast |
| `BFloat16` | 2 byte bfloat16 bit pattern (`tensor.BFloat16Bits`) | Ya (raw bits) | Ya (round-to-nearest-even) | Ya (reference CPU; akumulasi float64, satu pembulatan RNE per output) | Tidak | Tidak | Ada konversi/storage | Reference compute + storage/cast |
| `Float32` | 4 byte IEEE 754 binary32 | Ya | Ya | Ya (op terdaftar) | Add/Sub/Mul contiguous experimental; MatMul OpenBLAS experimental | Ya (op terdaftar) | Ya | Supported baseline (scoped ops) |
| `Float64` | 8 byte IEEE 754 binary64 | Ya | Ya | Ya (op terdaftar) | Add/Sub/Mul contiguous experimental; MatMul OpenBLAS experimental | Ya (op terdaftar) | Ya (terbatas) | Supported baseline (scoped ops) |
| `Complex64` | 8 byte (2x float32) | Ya | Tidak (ditolak eksplisit oleh `tensor.Cast`) | Tidak | Tidak | Tidak | N/A | Storage/interop only, no numeric compute contract |
| `Complex128` | 16 byte (2x float64) | Ya | Tidak (ditolak eksplisit oleh `tensor.Cast`) | Tidak | Tidak | Tidak | N/A | Storage/interop only, no numeric compute contract |

## 2. Kebijakan konversi dan rounding (`tensor.Cast`)

`tensor.Cast(src, target)` bersifat eksplisit, mengembalikan tensor baru, dan tidak memutasi sumber. Cast dtype yang sama mengembalikan salinan.

| Sumber -> Target | Semantik | Lossy | Catatan |
| --- | --- | --- | --- |
| Real numeric -> same dtype | Copy nilai logis | Tidak | - |
| Float32 <-> Float64 | Konversi IEEE-754 | Float64->Float32 lossy | Pembulatan mengikuti konversi float Go/runtime. |
| Float32/Float64 <-> Float16 | Konversi melalui bit pattern binary16, round-to-nearest-even | Umumnya lossy | Overflow float16 -> +/-Inf; underflow kecil -> 0 bertanda; NaN -> quiet NaN; subnormal didukung. |
| Float32/Float64 <-> BFloat16 | Konversi melalui bit pattern bfloat16, round-to-nearest-even | Umumnya lossy | Range mirip float32, presisi mantissa lebih rendah; subnormal di-decode eksak. |
| Float -> Int | `math.Trunc` lalu saturasi ke min/max target | Ya | NaN -> 0; +Inf -> max; -Inf -> min. |
| Float -> Uint | `math.Trunc`; nilai <0 atau NaN -> 0; +Inf -> max | Ya | Saturasi. |
| Int/Uint/Bool -> Float | Konversi numerik | Bisa lossy untuk int besar ke float32/float16/bfloat16 | Nilai besar dapat kehilangan presisi representasi float. |
| Bool -> numeric | false->0, true->1 | Tidak | - |
| Numeric -> Bool | `x != 0 && !NaN` | Ya | NaN menjadi false. |
| Complex64/128 -> any / any -> Complex64/128 | Ditolak | N/A | `ErrUnsupportedDType`; perlu kontrak terpisah. |

**Non-goal T4.2:** Cast belum mencakup semua pasangan dtype yang mungkin secara matematis; pasangan yang tidak didefinisikan harus ditolak eksplisit, bukan di-coerce diam-diam.

## 3. NaN, Inf, signed zero, subnormal, overflow, underflow, div-by-zero

### 3.1 Compute reference (`src/compute/cpu_reference.go`)

| Operasi | NaN | +/-Inf | Signed zero | Subnormal | Overflow/Underflow | Div-by-zero / domain |
| --- | --- | --- | --- | --- | --- | --- |
| `add/sub/mul` | Propagasi IEEE-754 | Propagasi IEEE-754 | Sesuai IEEE-754 | Sesuai Go/math float | Sesuai IEEE-754 | N/A |
| `div` | Propagasi IEEE-754 | Sesuai IEEE-754 | Sesuai IEEE-754 | Sesuai IEEE-754 | Sesuai IEEE-754 | **Tidak error runtime**; mengikuti IEEE-754 (`x/0` -> +/-Inf, `0/0` -> NaN). |
| `neg` | NaN tetap NaN | Inf berubah tanda | Signed zero berubah tanda | Sesuai IEEE-754 | N/A | N/A |
| `exp` | NaN | `exp(+Inf)=+Inf`, `exp(-Inf)=0` | `exp(+0)=1` | Sesuai `math.Exp` | Overflow -> +Inf; underflow -> 0 | N/A |
| `log` | NaN | `log(+Inf)=+Inf` | `log(+0)=-Inf` (IEEE-754) | Sesuai `math.Log` | Sesuai `math.Log` | **Tidak error runtime** di compute; `log(0)=-Inf`, `log(x<0)=NaN`. |
| `relu` | NaN dipertahankan (`isNaN || x>0`) | +Inf tetap +Inf | 0 | Sesuai perbandingan float | N/A | N/A |
| `sum` | Jika ada NaN, hasil NaN (akumulasi float) | Sesuai akumulasi IEEE-754 | 0 | Sesuai akumulasi | Overflow/Inf mungkin | N/A |
| `mean` | NaN propagasi | Sesuai akumulasi | 0 | Sesuai akumulasi | Overflow/Inf mungkin | **Error**: mean tensor kosong -> `ErrInvalidArgument`. |
| `matmul` | NaN propagasi | Sesuai IEEE-754 | Sesuai IEEE-754 | Sesuai IEEE-754 | Overflow/Inf mungkin | N/A |

### 3.2 Autograd builtins (`src/autograd`)

| Operasi | Domain/edge behavior saat ini | Catatan drift vs compute |
| --- | --- | --- |
| `Add/Sub/Mul` | Equal-shape float32/float64, broadcast reduction di backward untuk broadcast path yang didukung rule | Compute reference saat ini equal-shape contiguous; perlu harmonisasi kontrak broadcast. |
| `Div` | IEEE-754: zero denominator menghasilkan `Inf/NaN`, bukan error runtime | Diselaraskan dengan compute reference (T4.3.4). |
| `Log` | IEEE-754: `log(0)=-Inf`, `log(negatif)=NaN` | Diselaraskan dengan compute reference (T4.3.4). |
| `Exp/Neg` | Mengikuti math float | Selaras umum dengan IEEE-754. |
| `Sum/Mean` | Scalar reduction; mean empty perlu dicek konsisten | Mean empty error selaras. |
| `MatMul` | Rank-2 float32/float64 | Batched/broadcast belum diklaim. |

**Temuan T4.2 (ditutup T4.3.4):** Drift semantik domain-error `div`/`log` antara compute reference dan autograd telah diselaraskan ke IEEE-754. Kontrak final tetap harus dijaga di API docs dan test parity.

## 4. FP16/BF16 compute policy

- `Float16`/`BFloat16` adalah dtype storage/bit pattern yang valid di metadata tensor.
- `tensor.Cast` memakai konversi eksplisit round-to-nearest-even; helper `Float32ToFloat16Bits`, `Float16BitsToFloat32`, `Float32ToBFloat16Bits`, dan `BFloat16BitsToFloat32` diekspor dari `src/tensor`.
- **Ada** dukungan kernel compute reference CPU untuk float16/bfloat16 di `src/compute/cpu_reference.go`: input di-decode ke float64, dioperasikan, lalu dibulatkan RNE satu kali per elemen output. Akumulasi reduksi/matmul adalah float64. SIMD dan BLAS tetap float32/float64.
- Autograd, NN, dan tensor arithmetic belum menerima float16/bfloat16; tidak ada klaim gradient support.
- Toleransi numerik format-spesifik didefinisikan di `src/compute/tolerance.go` berbasis epsilon format (2^-10 dan 2^-7), dan coverage reference dideklarasikan di `src/compute/coverage.go`.
- **Tidak boleh diklaim** compute support di luar reference CPU (SIMD, BLAS, autograd) dari keberadaan implementasi reference ini.

## 5. FP8 policy

- Tidak ada dtype FP8 generik di `dtype.DType` saat ini.
- FP8 **tidak boleh** ditambahkan sebagai janji generik tunggal. Jika/ketika diimplementasikan, harus sebagai format berbeda dengan metadata eksplisit (mis. E4M3/E5M2 atau format vendor), skala, aturan saturasi/NaN/Inf, dan kontrak serialization/versioning.
- TASK_41 T41.6 (2026-12-12) menghadirkan kontrak format-spesifik tersebut sebagai **decoder referensi** di `src/quantization` (`FP8E4M3FN`/`FP8E5M2` sebagai format berbeda dengan skala eksplisit, MXFP4 microscaling OCP sebagai varian tersendiri bukan FP4 blocked TASK_4, NVFP4 referensi-dekode saja), terverifikasi terhadap tabel golden PyTorch untuk FP8 penuh 256 nilai. Token storage SafeTensors `F8_E4M3`/`F8_E5M2` dan ONNX `FLOAT8E4M3FN`/`FLOAT8E5M2` kini diterima sebagai byte `uint8` di matriks dtype interop. Ini tidak mengubah aturan di atas: tetap tidak ada dtype FP8 generik, tidak ada klaim compute/autograd/SIMD/BLAS, dan tidak ada assembly/eksekusi model FP8/MXFP4/NVFP4 yang diklaim — statusnya adalah reference-decode saja sampai bukti assembly terpisah ada.

## 6. Complex/string policy

- `Complex64/Complex128` memiliki representasi storage dan Read/Write tensor, tetapi tidak memiliki kontrak compute/autograd numerik yang lengkap. `tensor.Cast` menolak konversi complex secara eksplisit.
- String dtype tidak ada di `dtype.DType` dan tidak didukung.
- Dukungan complex/string baru hanya setelah kontrak operasi, layout, serialization, autograd, error, dan tes lengkap disetujui.

## 7. Tindakan lanjutan

1. Tambah golden tests untuk konversi Cast (NaN/Inf/signed zero/subnormal/overflow/underflow/saturasi integer).
2. [Selesai T4.3.4] Kontrak domain `div`/`log` diselaraskan ke IEEE-754 di compute dan autograd; tes dan docs diperbarui.
3. Tambah dtype support matrix publik setelah perilaku dinyatakan stabil (T4.10).
4. [Selesai] Kernel compute FP16/BF16 reference CPU ditambahkan setelah kontrak konversi/rounding, tes format-spesifik, toleransi, dan coverage matrix tersedia. SIMD/BLAS/autograd tetap tidak mendukung.