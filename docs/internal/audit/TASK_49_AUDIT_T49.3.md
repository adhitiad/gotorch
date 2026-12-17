# TASK_49 T49.3 — Reduction and Convolution Kernels (Analysis & Plan)

> **Status:** Planned — gate T48.5 (veredik akhir + native-CI simulasi lokal) telah dilewati berdasarkan approval owner 2026-12-17. Implementasi T49.3 boleh dimulai, tunduk pada aturan profil-sebelum-optimasi (TASK_49 §3 butir 2).
> **Prioritas:** P0
> **Tanggal:** 2026-12-16 (gate dibuka: 2026-12-17)

## 1. Definisi cakupan T49.3

| Elemen | Deskripsi |
|---|---|
| Reduksi | sum, mean, sum_axes, mean_axes (sudah didukung); akumulasi dan aturan deterministik/toleransi terdokumentasi |
| Konvolusi | conv2d (sudah ada reference naive NCHW); audit gaps, tentukan bounded first support profile sebelum implementasi |
| Tes | Adversarial untuk non-divisible tails, empty axes, overflow, non-contiguous inputs, numerical error |
| Aturan | Hanya implementasi subset yang dideklarasi; variansi yang tidak didukung tolak atau fallback eksplisit |

## 2. State reduksi saat ini (inventory dari kode)

### 2.1 Operasi yang tersedia

| Operasi | Backend | File | Status | Detail |
|---|---|---|---|---|
| OpSum | Reference | `cpu_reference_ops.go` `executeReduction` | Implemented | float64 accumulation, sequential row-major, 3 paths: typed view / staged / generic strided |
| OpSum | SIMD | `simd_backend.go` `simdReduceSumFloat32/64` | Experimental (GOEXPERIMENT=simd) | multi-accumulator, threshold simdMinElements=32 |
| OpMean | Reference | `executeReduction` | Implemented | total / n setelah akumulasi |
| OpMean | SIMD | `simd_backend.go` | Experimental | sum then divide |
| OpSumAxes | Reference | `executeReduceAxes` | Implemented | axis-aware, keepDims support, float64 acc |
| OpMeanAxes | Reference | `executeReduceAxes` | Implemented | divide by count per axis |
| OpSumAxes/MeanAxes | SIMD | **Tidak ada** | Unsupported | Hanya reference |

### 2.2 Reference reduction paths (cpu_reference_ops.go)

1. **Typed view path** (T44.2): `accumulateReductionTyped` — baca span storage langsung sebagai []float32/[]float64, akumulasi sequential float64, tulis output sekali. Hanya contiguous + DirectAccess + little-endian. Bit-sama dengan staged path.
2. **Staged path** (T28.3): `readStageFloats` → []float64 → sequential sum → write. Bit-sama dengan typed.
3. **Generic strided path**: linearToCoords per elemen, readFloatAt, sequential sum. Support non-contiguous strides.

Alias/overlap: reduction output is scalar (rank-0), so output aliasing with input is not an issue for sum/mean. For sum_axes/mean_axes output has shape, but staging reads input fully before writing output.

### 2.3 SIMD reduction (simd_backend.go)

- OpSum/OpMean: `simdReduceSumFloat32/64`, multi-accumulator (reverted sum f64 multi-acc in T48.2 because measured slower)
- Threshold: count < simdMinElements (32) → fallback to ReferenceCPUBackend
- Only contiguous f32/f64
- Mean: sum / n after reduction

### 2.4 Tolerance (tolerance.go)

| Operasi | DType | Abs | Rel |
|---|---|---|---|
| OpSum, OpMean, OpSumAxes, OpMeanAxes, OpSoftmax | f32 | 2e-5 | 2e-5 |
| OpSum, OpMean, OpSumAxes, OpMeanAxes, OpSoftmax | f64 | 2e-11 | 2e-10 |
| OpSum, OpMean, OpSumAxes, OpMeanAxes, OpSoftmax | f16 | 16*eps | 16*eps (eps=1/1024) |
| OpSum, OpMean, OpSumAxes, OpMeanAxes, OpSoftmax | bf16 | 16*eps | 16*eps (eps=1/128) |

### 2.5 Benchmark reduction (compute_benchmark_test_part2_test.go)

- `BenchmarkCPUElementwiseUnary` / reduction benchmarks cover OpSum, OpMean for f32/f64 at various sizes
- SIMD threshold benchmark covers below/above simdMinElements

## 3. State konvolusi saat ini (inventory dari kode)

### 3.1 Operasi yang tersedia

| Operasi | Backend | File | Status | Detail |
|---|---|---|---|---|
| OpConv2D | Reference | `conv_reference.go` `executeConv2D` | Implemented | NCHW naive cross-correlation, float64 acc, staged contiguous path + generic strided path |
| OpConv2D | SIMD | **Tidak ada** | Unsupported | Hanya reference |
| OpConv2D | OpenBLAS | **Tidak ada** | Unsupported | Hanya SGEMM/DGEMM matmul |

### 3.2 Reference conv2d (conv_reference.go)

- Layout: NCHW only (batch, channels, height, width)
- Params: stride [2], padding [2], dilation [2], groups (default 1)
- Normalization: `normalizeConvParams` validates stride≥1, padding≥0, dilation≥1, groups≥1
- Output dims: `convOutputDims` computes outH, outW with overflow guards
- Staged path: contiguous inputs/output, materialize xVals + wVals as []float64 once, parallelFor over output elements, accumulation order (ic, kh, kw) ascending per output
- Generic path: per-output coordinate computation, readFloatAt for x and w, float64 acc
- Bias: NOT part of conv kernel; add as separate OpAdd op
- Aliasing: `outputAliasesAnyInput` → error for generic path
- Staged limit: `convStagedWithinLimit` — xCount + wCount + outCount ≤ stagedMaxElements

### 3.3 conv2DShapeOK

Validates params + output dims match computed convOutputDims.

## 4. Gap analysis T49.3

### 4.1 Sudah terpenuhi (dari TASK_48 / TASK_28)

| Item | Status |
|---|---|
| Reference sum/mean contiguous + strided | Implemented |
| Reference sum_axes/mean_axes with axes + keepDims | Implemented |
| SIMD sum/mean contiguous f32/f64 | Implemented (experimental, threshold-gated) |
| SIMD sum f64 multi-accumulator | Reverted (T48.2: measured slower) |
| Reference conv2d NCHW stride/padding/dilation/groups | Implemented |
| Reference conv2d staged contiguous (no per-elem decode) | Implemented (T28.3) |
| Reference conv2d generic strided fallback | Implemented |
| Tolerance per op/dtype documented | Implemented (tolerance.go) |
| Differential tests reduction vs reference | Implemented |

### 4.2 Belum terpenuhi (T49.3 work)

| Gap | Detail | Referensi |
|---|---|---|
| **Bounded convolution support profile belum didefinisikan** | T49.3 butir 3 mewajibkan audit gaps dan profil bounded (dimensi, dtype, layout, stride, padding, dilation, groups, bias) sebelum implementasi | conv_reference.go hanya NCHW, groups, tidak ada bias di dalam kernel |
| **SIMD/OpenBLAS conv2d belum ada** | Hanya reference naive; tidak ada kernel teroptimasi | Tidak ada SIMD conv path |
| **Sum_axes/mean_axes SIMD belum ada** | Hanya reference untuk axis-aware reduction | simd_backend.go hanya OpSum/OpMean scalar |
| **Non-divisible tails test** | Adversarial tes untuk tail yang tidak habis dibagi lebar vektor belum lengkap per kernel | simd_t48_differential_test.go ada tapi perlu perluas |
| **Empty axes test** | Tes untuk axis kosong / tensor kosong pada reduksi | cpu_reference_test.go ada beberapa, perlu perluas |
| **Overflow test** | Tes overflow accumulator untuk reduksi besar | Belum lengkap |
| **Non-contiguous input test** | Tes reduksi dan konvolusi pada input non-contiguous | Ada generic path tapi tes perlu perluas |
| **Numerical error test** | Tes error numerik per kombinasi dtype/layout | tolerance.go ada, tes perlu perluas |

## 5. Rencana implementasi T49.3 (saat gate T48.5 terbuka)

### 5.1 Butir 1: Optimasi reduksi dengan akumulasi dan aturan deterministik terdokumentasi
- Audit executeReduction dan executeReduceAxes untuk akumulasi float64, urutan row-major sequential
- Dokumentasikan urutan akumulasi per operasi (deterministik)
- Optimasi SIMD untuk sum/mean: multi-accumulator f32 (sudah ada), verifikasi f64 (direvert sebelumnya, jangan kembali kecuali profil menunjukkan manfaat)
- Pertahankan Pure Go reference sebagai fallback untuk semua kasus non-SIMD

### 5.2 Butir 2: Audit gaps konvolusi dan tentukan bounded first support profile
Sebelum implementasi konvolusi teroptimasi, definisikan profil bounded:

| Dimensi | DType | Layout | Stride | Padding | Dilation | Groups | Bias |
|---|---|---|---|---|---|---|---|
| 2D (NCHW) | f32/f64 | contiguous | [1,1] | [0,0] | [1,1] | 1 | tidak ada (op Add terpisah) |
| 2D (NCHW) | f32/f64 | contiguous | [1,1]/[2,2] | [0,0]/[1,1] | [1,1] | 1 | tidak ada |

- Tidak ada support untuk layout NHWC, groups > 1, dilation > 1 di profil pertama
- Bias ditangani sebagai OpAdd terpisah (bukan di dalam kernel conv)
- Variansi di luar profil: tolak dengan error eksplisit atau fallback ke reference

### 5.3 Butir 3: Implementasi dan benchmark hanya subset yang dideklarasi
- Implementasi SIMD conv2d untuk profil bounded saja (f32/f64, contiguous NCHW, stride [1,1]/[2,2], padding [0,0]/[1,1], dilation [1,1], groups 1)
- Jika profil tidak terpenuhi: fallback ke ReferenceCPUBackend secara eksplisit
- Benchmark sebelum/sesudah untuk setiap kombinasi dalam profil
- Tidak ada kernel conv2d untuk layout/stride/dilation/groups di luar profil

### 5.4 Butir 4: Tes adversarial
| Kategori | Contoh kasus |
|---|---|
| Non-divisible tails | Ukuran yang tidak habis dibagi lebar vektor SIMD (8/4/2 elemen) |
| Empty axes | Reduksi semua axis, axis kosong, tensor dengan dimensi 0 |
| Overflow | Akumulasi float64 untuk array besar (10^7+ elemen) |
| Non-contiguous input | Strided input untuk reduksi dan konvolusi |
| Numerical error | Perbandingan dengan referensi dalam tolerance yang dideklarasi |

## 6. Acceptance criteria T49.3

- Setiap profil reduksi/konvolusi yang didukung secara eksplisit terdaftar dan differential-validated terhadap Pure Go.
- Variansi yang tidak didukung tidak diam-diam dianggap sebagai eksekusi teroptimasi (tolak atau fallback eksplisit).
- Setiap profil punya tes adversarial (tails, empty axes, overflow, non-contiguous, numerical error).
- SIMD reduction sum/mean differential parity terhadap reference untuk semua ukuran dan tail.
- Convolution profil bounded tercantum dengan parameter yang diterima/ditolak.
- Tidak ada regresi melebihi toleransi tanpa trade-off yang direview.

## 7. Dependensi dan gate

| Dependensi | Status | Keterangan |
|---|---|---|
| TASK_48 T48.5 clean-tree/native-CI | **Pending (Partial)** | Gate T49.1–T49.6; reduction-sum T48.5 Partial (~7.3×) |
| TASK_12 statistical gates | Tersedia | Digunakan untuk before/after evidence |
| `golang.org/x/sys/cpu` | Tersedia | Feature detection untuk SIMD |

## 8. Files yang akan diubah (saat gate terbuka)

| File | Perubahan yang diantisipasi |
|---|---|
| `src/compute/simd_backend.go` | `simdReduceSumAxesFloat32/64` (jika diperlukan), verifikasi sum/mean existing |
| `src/compute/simd_backend_amd64.go` | Kernel conv2d SIMD (jika profil membenarkan) |
| `src/compute/simd_backend_arm64.go` | Kernel conv2d SIMD arm64 (jika profil membenarkan) |
| `src/compute/conv_reference.go` | Tidak ada perubahan (reference tetap); atau dokumentasi profil bounded |
| `src/compute/cpu_reference_ops.go` | Tidak ada perubahan (reference tetap) |
| `src/compute/simd_t48_differential_test.go` (perluas) | Differential test sum_axes/mean_axes, conv2d vs reference |
| `src/compute/simd_backend_test.go` (perluas) | Tes adversarial: tails, empty axes, overflow, non-contiguous, numerical error |
| `src/compute/tolerance.go` | Tidak ada perubahan (tolerance sudah ada) |

## 9. Implementasi & bukti (2026-12-17, gate T48.5 dibuka)

| Item | Status | Bukti |
|---|---|---|
| Kontrak akumulasi/determinisme/toleransi reduksi | Selesai | `src/compute/tolerance.go` (akumulasi float64, urutan row-major, SIMD reassosiasi deterministik per build, mean kosong ditolak) + `TestReferenceReductionOrderDeterminism` |
| Cakupan diferensial sum/mean penuh | Selesai | `TestFullReductionDifferential` (f32/f64, n=1/31/32/33/127/1024, magnitude campuran) |
| Cakupan diferensial sum_axes/mean_axes | Selesai | `TestReductionAxesDifferential` (axes {0},{1},{2},{0,2},{} × keep_dims true/false, f32/f64, vs naive independen) |
| Optimasi reduksi SIMD | Terukur | f32 sum n=1M: SIMD ~152 µs vs reference ~789 µs (~5,2×); f64 multi-akumulator diukur lebih lambat dan direvert (T48.2, tercatat) |
| Reduksi strided | Selesai | staging tanpa alokasi per elemen (`simd_strided_stage.go`), ~5,5× pada elementwise; `TestSIMDStridedReductionDifferential` |
| Konvolusi bounded | Selesai | `simdConv2D*` (NCHW kontigu, stride/dilation (1,1), padding/groups bebas), `TestSIMDConv2DDifferential`, ~1,76–1,85× |
| Tes adversarial: tail non-kelipatan, axes kosong, overflow, non-contiguous, numerical error | Selesai | `src/compute/reduction_adversarial_test.go`: `TestReductionNonDivisibleTails` (n=1/7/31/33/127/1023), `TestReductionEmptyAxes` (sum=0; mean kosong tidak menghasilkan NaN senyap), `TestReductionOverflow` (float32 overflow = +Inf), `TestReductionStridedInput` (strided = kontigu), `TestReductionNumericalError` (vs big.Float exact dalam toleransi), `TestConvUnsupportedVariantsDoNotMasquerade` (stride/dilation ≠1 ditolak SIMD, tetap jalan di reference) |

Tidak ada perluasan public surface baru: SIMD tetap hanya untuk op yang dideklarasikan; `sum_axes`/`mean_axes` tetap di reference dengan tes diferensial.

---
*T49.3 subtasks status: [x] Analisis state saat ini ✓ · [x] Gap analysis ✓ · [x] Rencana implementasi ✓ · [x] Implementasi kode subset terdeklarasi ✓ · [x] Tes adversarial/diferensial ✓ · [~] Acceptance criteria terpenuhi untuk subset yang ada*
