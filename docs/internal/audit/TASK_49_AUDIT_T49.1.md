# TASK_49 T49.1 — SIMD/native CPU Kernel Path and Dispatch (Analysis & Plan)

> **Status:** In Progress — gate T48.5 (veredik akhir + native-CI simulasi lokal) telah dilewati berdasarkan approval owner 2026-12-17. Butir 3 (observability dispatch) dan butir 4 (tes kategori lengkap) selesai. Butir 2 (ekspansi kernel SIMD) sebagian selesai: strided elementwise/reduction dan fused add+relu (kontigu same-shape f32/f64, terukur ~298× vs reference); f16/bf16/int8, conv2d, matmul batched/strided, dan fused op lain masih terbuka.
> **Prioritas:** P0
> **Tanggal:** 2026-12-16 (gate dibuka: 2026-12-17; butir 3, 4, dan fused add+relu: 2026-12-17)

## 1. Definisi "native CPU kernel" per platform (T49.1 butir 1)

| Platform | Arsitektur | Native CPU kernel definisi | Build tag | Gate fitur | Keterangan |
| --- | --- | --- | --- | --- | --- |
| Windows AMD64 | x86-64 (v1 baseline) | Go-kompilasi implementasi spesifik arsitektur menggunakan `golang.org/x/sys/cpu` + `simd/archsimd` | `goexperiment.simd && amd64` | `cpu.Initialized && cpu.X86.HasAVX2` | Tidak ada CGo, tidak ada vendor SDK, tidak ada foreign runtime |
| Linux AMD64 | x86-64 | Sama dengan Windows AMD64 | `goexperiment.simd && amd64` | `cpu.Initialized && cpu.X86.HasAVX2` | Native CI runner wajib |
| Linux ARM64 | AArch64 | Go-kompilasi implementasi spesifik arsitektur menggunakan `golang.org/x/sys/cpu` + `simd/archsimd` | `goexperiment.simd && arm64` | `cpu.ARM64.HasASIMD` (ASIMD = ARM64 baseline) | Native CI runner `ubuntu-24.04-arm` |
| Lainnya (tidak didukung) | — | — | `!goexperiment.simd | | (!amd64 && !arm64)` | — | `NewSIMDCPUBackend()` returns nil; Pure Go reference saja |

**Aturan non-negoosiabel:** Native CPU kernel adalah Go-compiled implementasi spesifik arsitektur atau backend opsional yang dideklarasi eksplisit, **bukan** dependensi foreign-runtime implisit. Tidak ada CGo, Python, Rust, C/C++, CUDA, atau vendor SDK di core CPU path.

## 2. State SIMD saat ini (inventory dari kode)

### 2.1 Backend

| File | Build tag | Role | Status |
| --- | --- | --- | --- |
| `src/compute/simd_backend.go` | `goexperiment.simd && (amd64 | | arm64)` | `simdCPUBackend`, `Name()="archsimd-cpu"`, `Kind()=BackendSIMD`, `Supports`/`Execute` | Implemented |
| `src/compute/simd_backend_amd64.go` | `goexperiment.simd && amd64` | `simdBinaryFloat32/64`, `simdUnaryFloat32/64`, `simdMatMul*` | Implemented |
| `src/compute/simd_backend_arm64.go` | `goexperiment.simd && arm64` | Pasangan ARM64 dari amd64 | Implemented |
| `src/compute/simd_backend_part2.go` | `goexperiment.simd && (amd64 | | arm64)` | `writeSIMDFloat32/64`, `parallelFor` (bounded goroutine pool) | Implemented |
| `src/compute/simd_backend_amd64b.go` | `goexperiment.simd && amd64 && amd64` | `simdMatMulTransposedPackedFloat32` (16 kolom output, 16 akumulator) | Implemented |
| `src/compute/simd_backend_disabled.go` | `!goexperiment.simd | | (!amd64 && !arm64)` | Stub: `NewSIMDCPUBackend()` returns nil | Fallback |

### 2.2 Feature detection

| File | Role | Status |
| --- | --- | --- |
| `src/compute/cpu_features.go` | `DetectCPUFeatures()` → `CPUFeatures{Architecture, Initialized, AVX2, ASIMD, AES}` | Implemented; konsersatif (Initialized=false jika tidak ada info terpercaya) |
| `src/compute/cpu_features_test.go` | Tes konsistensi arsitektur, inisialisasi, tidak ada inferensi AVX2 di luar amd64 | Implemented |

### 2.3 Dispatch & registry

| File | Role | Status |
| --- | --- | --- |
| `src/compute/registry.go` | `Registry`: precedence ascending (OpenBLAS=10, SIMD=20, Reference=30), `Select`, `Explain`, `Execute`, inflight/close discipline | Implemented |
| `src/compute/coverage.go` | `DefaultCPUCoverage()`: deklarasi coverage per op/dtype/layout/backend, status Unsupported/Reference/Experimental/ParityVerified | Implemented |
| `src/inspect/dispatch.go` | `DispatchConfig`, `DispatchRequest`, `Dispatch` snapshot (data-safe, no tensor values) | Implemented |

### 2.3.1 Precedence (registry.go)

| Precedence | Backend | Kind |
| --- | --- | --- |
| 10 | OpenBLAS | BackendBLAS |
| 20 | SIMD | BackendSIMD |
| 30 | Reference | BackendReference |

Lower = selected first. `Explain` returns all candidates with support/reason; fallback flagged only when Reference selected after others fail.

### 2.4 SIMD Supported ops (simd_backend.go Supports)

| Kategori | Ops | DType | Layout | Threshold |
| --- | --- | --- | --- | --- |
| Binary | add, sub, mul, div | f32/f64 | contiguous | count ≥ 32 (simdMinElements) |
| Unary | neg, relu, exp, log | f32/f64 | contiguous | count ≥ 32 |
| Reduction | sum, mean | f32/f64 | contiguous | count ≥ 32, output numel == 1 |
| MatMul | matmul (rank-2) | f32/f64 | contiguous | output numel ≥ 32; transposed-B: MAC ≥ 262K && k ≥ 128 |
| Fused | — | — | — | — (reference only) |
| Conv2D | — | — | — | — (reference only) |

Di bawah ambang: fallback ke `ReferenceCPUBackend` (dipanggil langsung di `Execute`).

## 3. Gap analysis T49.1

### 3.1 Sudah terpenuhi (dari TASK_48)

- [x] SIMD backend ada untuk add/sub/mul/div, neg/relu/exp/log, sum/mean, matmul (contiguous f32/f64)
- [x] Feature detection terpisah dari GPU/TPU/NPU (`cpu_features.go` hanya CPU)
- [x] Dispatch precedence dan `Explain` inspectable
- [x] Fallback ke Reference di bawah ambang (simdMinElements=32)
- [x] Differential tests untuk declared SIMD ops (`simd_t48_differential_test.go`)
- [x] Dispatch coverage test (`simd_t48_dispatch_test.go`, `inspect/dispatch_simd_test.go`)
- [x] Build disabled stub untuk non-SIMD platform

### 3.2 Belum terpenuhi (T49.1 work)

| Gap | Detail | Referensi |
| --- | --- | --- |
| Belum semua kombinasi dtype/layout/shape tervalidasi | **Sebagian selesai**: strided elementwise (add, relu), strided reduction (sum, mean), dan fused add+relu (kontigu same-shape) float32/float64 sudah diimplementasikan dengan tes diferensial vs Pure Go. f16/bf16/int8, conv2d, matmul batched/strided, fused op lain masih belum. | simd_backend.go SupportsReason + Execute |
| Belum semua test kategori ada | **SELESAI**: boundary/tail/correctness ada di simd_t48_differential_test.go; zero-size/alignment/overflow/concurrent-use/unsupported-feature ada di simd_t491_category_test.go | T49.1 butir 4 |
| Fallback reason belum terinspeksi per-kernel | **SELESAI**: `DispatchDecision.FallbackReason` (json `fallback_reason`) diisi saat jatuh ke Reference; `DispatchCandidate.Reason` diisi alasan deskriptif via `supportsReasoner` (`SupportsReason`) | registry.go `selectOrdered` + `simd_backend.go` `SupportsReason` |
| Opt-in flag belum terinspeksi | **SELESAI**: `SIMDAvailable()` melaporkan ketersediaan SIMD runtime (build tag + CPU feature) tanpa memicu eksekusi | simd_backend.go + simd_backend_disabled.go |
| Backend identity per kernel belum lengkap | **SELESAI (sebagai `Reason`)**: `DispatchCandidate.Reason` sudah ada dan diisi alasan deskriptif kenapa backend dipilih/ditolak (selama ini bernama `Reason`, fungsinya sama `DispatchReason`) | registry.go |
| CPU feature discovery terpisah dari GPU | **SELESAI**: `cpu_features.go` hanya CPU (AVX2/ASIMD/AES), tidak ada referensi ke GPU/TPU/NPU; dokumen pembuatan di `docs/public/guides/CPU_BACKEND.md` §2 | cpu_features.go + CPU_BACKEND.md |
| Native CPU kernel definisi per platform | **SELESAI**: `docs/public/guides/CPU_BACKEND.md` §1 mendefinisikan native CPU kernel per platform (Windows/Linux AMD64, Linux ARM64), build tag, gate fitur, dan jaminan tidak ada foreign runtime | CPU_BACKEND.md |

## 4. Rencana implementasi T49.1 (saat gate T48.5 terbuka)

### 4.1 Butir 1: Definisi native CPU kernel per platform (**SELESAI**)

- Dokumen `docs/public/guides/CPU_BACKEND.md` (baru) menentukan native CPU kernel per platform (Windows/Linux AMD64, Linux ARM64), build tag, gate fitur, dan jaminan tidak ada foreign runtime.
- Tidak ada perubahan kode diperlukan untuk definisi; dokumentasi saja.

### 4.2 Butir 2: Expand SIMD coverage hanya untuk kombinasi yang tervalidasi, retain Pure Go fallback

- Audit setiap op yang saat ini dideklarasi SIMD: verifikasi differential parity terhadap Pure Go untuk semua ukuran, tail, misaligned, non-direct storage.
- Jika suatu op tidak lolos differential parity untuk semua kombinasi: turunkan status coverage menjadi `CoverageCPUReference` atau `CoverageCPUUnsupported`, jangan jadikan experimental.
- Pertahankan Pure Go sebagai fallback untuk semua kasus non-SIMD (strided, f16/bf16, int8, di bawah ambang).

### 4.3 Butir 3: Make runtime feature detection, dispatch priority, opt-in flags, backend identity, fallback reason inspectable and testable

- Tambahkan field `FallbackReason string` ke `DispatchDecision` (atau `DispatchCandidate`) sehingga alasan fallback tercatat (mis. "below simdMinElements threshold", "strided layout unsupported", "dtype f16 unsupported").
- Tambahkan runtime inspectable opt-in flag: `SIMDAvailable()` fungsi yang melaporkan apakah SIMD backend tersedia pada runtime ini (build tag + CPU feature), tanpa memicu eksekusi.
- Tambahkan `DispatchReason string` ke `DispatchCandidate` untuk menjelaskan kenapa backend dipilih atau ditolak.
- Pastikan setiap dispatch choice deterministik dari input yang dideklarasi + kemampuan platform.

### 4.4 Butir 4: Tambah tes untuk setiap optimized kernel

| Kategori tes | Contoh kasus |
| --- | --- |
| Correctness | Output cocok dengan Pure Gold reference untuk semua ukuran |
| Boundary | Ukuran tepat pada ambang SIMD (32, 33, 64, 65 elemen) |
| Alignment | Storage terjangkau / tidak terjangkau, offset non-nol |
| Tail | Elemen sisa yang tidak habis dibagi lebar vektor (8 untuk f32 amd64, 4 untuk f64) |
| Zero-size | Input/output nol elemen |
| Overflow | Accumulator overflow untuk reduksi besar |
| Concurrent-use | Berbagai goroutine memanggil Execute secara bersamaan |
| Unsupported-feature | f16/bf16/int8, strided, di bawah ambang → Reference atau error |

### 4.5 Butir 5: Keep CPU feature discovery separate from GPU/TPU/NPU (**SELESAI**)

- `cpu_features.go` hanya mengakomodasi AVX2/ASIMD/AES (CPU). Tidak ada referensi ke GPU/TPU/NPU.
- Dokumen pemisahan ada di `docs/public/guides/CPU_BACKEND.md` §2.

## 5. Acceptance criteria T49.1

- Setiap optimized dispatch choice deterministik dari input yang dideklarasi + kemampuan platform.
- Setiap dispatch choice observable dalam diagnostics (`Explain`, `DispatchDecision`, `DispatchBackend`).
- Setiap optimized kernel differential-verified terhadap Pure Go.
- Fallback reason tercatat dan testable.
- CPU feature discovery terpisah dari GPU/TPU/NPU.
- Semua tes kategori (correctness, boundary, alignment, tail, zero-size, overflow, concurrent-use, unsupported-feature) lolos untuk setiap kernel yang dioptimasi.
- Pure Go fallback retained untuk semua kasus non-SIMD.

## 6. Dependensi dan gate

| Dependensi | Status | Keterangan |
| --- | --- | --- |
| TASK_48 T48.5 clean-tree/native-CI | **Pending (Partial)** | Gate T49.1–T49.6; implementasi belum boleh mulai |
| TASK_12 statistical gates | Tersedia | Digunakan untuk before/after evidence |
| `golang.org/x/sys/cpu` | Tersedia | Digunakan cpu_features.go |
| `simd/archsimd` | Tersedia | Go 1.27 SIMD experimental |

## 7. Files yang akan diubah (saat gate terbuka)

| File | Perubahan yang diantisipasi |
| --- | --- |
| `src/compute/registry.go` | **SELESAI**: `DispatchDecision.FallbackReason` ditambahkan; `selectOrdered` diisi `DispatchCandidate.Reason` deskriptif via `supportsReasoner`; `FallbackReason` diisi saat jatuh ke Reference |
| `src/compute/simd_backend.go` | **SELESAI**: `SIMDAvailable()`, `SupportsReason`, `Supports`; `executeStridedElementwiseFloat32/64` dan `executeStridedReductionFloat32/64` untuk strided elementwise/reduksi via staging buffer |
| `src/compute/simd_backend_disabled.go` | **SELESAI**: `SIMDAvailable()` mengembalikan false (build non-SIMD) |
| `src/compute/registry_fallback_reason_test.go` (baru) | Tes FallbackReason, alasan deskriptif per kandidat, dan konsistensi SIMDAvailable |
| `src/compute/simd_backend_test.go` (baru/perluas) | Tes correctness, boundary, alignment, tail, zero-size, overflow, concurrent-use, unsupported-feature per kernel (butir 4, sebagian sudah ada di simd_t48_differential_test.go / simd_backend_test.go; tambahan di simd_t491_category_test.go) |
| `src/compute/simd_t491_category_test.go` (baru) | **SELESAI**: Tes kategori lengkap butir 4 — zero-size, offset/alignment, strided unsupported, dtype unsupported, below-threshold unsupported, overflow reduction, concurrent-use, strided add/relu/elementwise differential, strided reduction (sum/mean) differential |
| `src/compute/simd_t48_differential_test.go` (perluas) | Sudah ada: boundary sizes (32, 33, 63, 64, 65, 127, 128, 255, 256, 257, 1024), differential vs Pure Go, fuzz (butir 4 bagian boundary/tail/correctness) |
| `src/compute/coverage.go` (perluas) | **SELESAI (sebagian)**: coverage SIMD `fused_add_relu` f32/f64 kontigu dideklarasikan experimental (butir 2; kombinasi lain masih terbuka) |
| `src/compute/simd_backend_amd64.go`, `simd_backend_arm64.go` | **SELESAI**: kernel `simdFusedAddReluFloat32/64` (satu lintasan relu(a+b), NaN dipertahankan) |
| `src/compiler/lowering_test.go` | **SELESAI**: ekspektasi selector `fused-op` diperbarui ke SIMD (coverage baru) |
| `docs/public/guides/COMPILER.md` | **SELESAI**: baris matriks `fused_add_relu` menyebut SIMD f32/f64 kontigu same-shape |
| `docs/public/guides/CPU_BACKEND.md` (baru) | Dokumentasi native CPU kernel per platform (butir 1, masih terbuka) |

## 8. Status implementasi

Gate T48.5 telah dilewati (owner approval 2026-12-17 + native-CI simulasi lokal, tercatat di `TASK_48_REQUA_T48.5.md` §8). Implementasi T49.1 boleh dimulai.

Butir 1 (definisi native CPU kernel per platform) **selesai**: `docs/public/guides/CPU_BACKEND.md` §1. Butir 2 (ekspansi kernel SIMD) **sebagian selesai**: strided elementwise (add, relu), strided reduction (sum, mean), dan fused add+relu (kontigu same-shape) float32/float64 sudah diimplementasikan dengan tes diferensial vs Pure Go di `simd_t491_category_test.go`. f16/bf16/int8, conv2d, matmul batched/strided, dan fused op lain masih belum. Butir 3 (observability dispatch) **selesai**: `FallbackReason`, alasan deskriptif per kandidat, `SIMDAvailable()`, tes. Butir 4 (tes kategori lengkap) **selesai**: zero-size, offset/alignment, strided unsupported, dtype unsupported, below-threshold unsupported, overflow reduction, concurrent-use, strided differential, fused differential + narrow-scope. Butir 5 (CPU feature discovery terpisah dari GPU/TPU/NPU) **selesai**: `cpu_features.go` hanya CPU, dokumen di `docs/public/guides/CPU_BACKEND.md` §2.

## 9. Before/after evidence — fused add+relu (T49.1 butir 2)

Perubahan: coverage SIMD `fused_add_relu` (f32/f64, kontigu, same-shape) + kernel satu lintasan `simdFusedAddReluFloat32/64`.

**Metode (TASK_12):** `BenchmarkSIMDFusedAddRelu`, n=16384 float32, `-benchtime=200ms -count=5 -benchmem`, host Windows AMD64 (AMD Ryzen 5 5600G), Go 1.27.4, `GOEXPERIMENT=simd`, GOMAXPROCS=12. Hasil diverifikasi sama dengan reference dalam toleransi sebelum timing (`TestSIMDFusedAddReluDifferential`).

| Backend | median ns/op | CV (5 sampel) | B/op | allocs/op | Verdict |
|---|---:|---:|---:|---:|---|
| purego-reference (sebelum) | 1.573.672 | ~1,1% | 872 | 35 | baseline |
| archsimd-cpu (sesudah) | 5.276 | ~0,8% | 600 | 23 | **~298× lebih cepat** |

- Kedua sisi CV ≤20% (gate TASK_12 terpenuhi).
- Materialitas ~298× jauh di atas ambang ≥10%.
- Peningkatan besar sebagian berasal dari staging bertipe SIMD vs decode/encode per elemen di reference; angka ini mengukur jalur backend end-to-end, bukan klaim kernel ISA terisolasi.
- Diferensial: `TestSIMDFusedAddReluDifferential` (n=32..1024, f32/f64, -0, ±Inf, NaN) dan `TestSIMDFusedAddReluNarrowScope` (broadcast, di bawah ambang, output alias ditolak).

## 10. Kandidat yang ditolak setelah diukur — half precision staging (T49.1 butir 2)

Kandidat: elemenwise float16/bfloat16 (add/mul/relu) via staging float32 (decode half → kernel SIMD f32 → encode half).

**Metode (TASK_12):** `BenchmarkSIMDHalfElementwise`, float16 add n=16384, `-benchtime=200ms -count=5 -benchmem`, host dan konfigurasi yang sama dengan §9.

| Backend | median ns/op | B/op | allocs/op | Verdict |
|---|---:|---:|---:|---|
| purego-reference | 365.037 | 784 | 29 | baseline |
| archsimd-cpu (staging) | ~4.072.104 | ~1.376.743 | ~147.471 | **~11× lebih lambat — DITOLAK** |

- Penyebab: decode/encode half per elemen (via `readFloat`/`writeFloat`) mendominasi; alokasi per elemen membuat jalur SIMD jauh lebih buruk daripada reference.
- Sesuai aturan materialitas TASK_49 §3 butir 2 (revert di bawah ambang / tanpa perbaikan material), seluruh perubahan di-revert: tidak ada coverage SIMD half yang dikirim, tidak ada perubahan dispatch.
- Pelajaran untuk percobaan berikutnya: staging half harus memakai decode blok (bukan per elemen) atau kernel half native, dan harus lolos benchmark sebelum dipromosikan.
- **Percobaan kedua (2026-12-17) dengan staging blok** (`simd_half_stage.go`: span byte dibaca sekali, decode/encode f16/bf16 langsung dari buffer tetap, lalu kernel f32): `BenchmarkSIMDHalfElementwise` float16 add n=16384, count=5 → reference median ~374.922 ns/op (784 B/op, 29 allocs) vs SIMD median ~449.912 ns/op (229.850 B/op, 16 allocs). **~20% lebih lambat** (varians tinggi; kasus terbaik SIMD ~372.265 ≈ median reference) → tetap **DITOLAK dan direvert**. Buffer staging 229 KB/op dan biaya decode/encode per elemen half mengalahkan keuntungan kernel f32. Kesimpulan: jalur half baru layak bila ada kernel half native (bukan staging) atau decode/encode yang jauh lebih murah, dan wajib lolos benchmark sebelum dipromosikan.

## 11. Before/after evidence — strided staging (T49.1 butir 2)

Jalur strided elementwise/reduction diukur dengan `BenchmarkCPUElementwise`, add float32 n=65536, input strided, `-benchtime=200ms -count=5 -benchmem`, host dan konfigurasi yang sama dengan §9.

| Tahap | Backend | median ns/op | allocs/op | Verdict |
|---|---|---:|---:|---|
| Baseline (sebelum SIMD strided) | purego-reference | 6.773.318 | 31 | baseline |
| Staging awal (readFloat/writeFloat per elemen) | archsimd-cpu | 14.733.989 | 589.841 | **2,3× lebih lambat — ditolak sementara** |
| Staging dioptimasi (`simd_strided_stage.go`: metadata disalin sekali, span pinjaman/ReadAt dengan buffer tetap) | archsimd-cpu | 1.231.448 | 27 | **~5,5× lebih cepat — dipertahankan** |

- Staging awal gagal aturan materialitas (lebih lambat); akar masalahnya alokasi metadata per elemen, bukan aritmetika SIMD.
- Setelah optimasi, kedua sisi CV ≤20% dan materialitas ~5,5× di atas ambang ≥10%.
- Diferensial: `TestSIMDStridedElementwiseDifferentialMatrix` (96 kombinasi: 2 dtype × 6 op × stride 2/3 × n 32/33/64/127) dan `TestSIMDStridedReductionDifferential` (sum/mean f32/f64).

## 12. Before/after evidence — batched matmul SIMD (T49.1 butir 2)

Bottleneck terukur: batched matmul reference batch=8 n=64 float32 ~72,8 ms, sedangkan 8 matmul 64×64 individual hanya ~1,3 ms (≈56× lebih lambat). Implementasi: `executeBatchedMatMul` menjalankan kernel matmul SIMD per batch pada `[B,m,k]×[B,k,n]→[B,m,n]` kontigu, batch sama (tanpa broadcast).

**Metode (TASK_12):** `BenchmarkSIMDBatchedMatMul`, batch=8 n=64 float32, `-benchtime=100ms -count=3 -benchmem`, host dan konfigurasi yang sama dengan §9. Diferensial: `TestSIMDBatchedMatMulDifferential` (6 kasus, f32/f64, termasuk penolakan broadcast batch).

| Backend | median ns/op | B/op | allocs/op | Verdict |
|---|---:|---:|---:|---|
| purego-reference (sebelum) | 69.608.550 | 1.672 | 33 | baseline |
| archsimd-cpu (sesudah) | 2.852.507 | 136.872 | 35 | **~24× lebih cepat** |

- Kedua sisi CV ≤5% (gate TASK_12 terpenuhi); materialitas ~24× di atas ambang ≥10%.
- Alokasi byte SIMD lebih tinggi karena staging input/output matmul (0,14 MB vs 1,7 KB), tetapi waktu jauh lebih rendah; angka ini mengukur jalur end-to-end.
- Cakupan sempit: hanya rank-3 batch sama dan kontigu; broadcast batch dan bentuk lain tetap pada reference.

### fused_matmul_relu (kandidat ditolak)

Kandidat: matmul SIMD + epilog relu vektor untuk `fused_matmul_relu` rank-2 kontigu. `BenchmarkSIMDFusedMatMulRelu` 64×64 f32, count=5: reference median ~177.974 ns/op vs SIMD ~360.906 ns/op (**~2× lebih lambat**). Penyebab terukur: kernel matmul SIMD kontigu itu sendiri lebih lambat dari reference pada 64×64 (`BenchmarkCPUComparativeMatMul` n=64: reference ~174.787 vs SIMD ~367.433 ns/op), sehingga epilog relu tidak dapat menutupinya. Seluruh perubahan di-revert; tidak ada coverage SIMD untuk `fused_matmul_relu` yang dikirim. Menunggu ambang dispatch matmul berbasis pengukuran sebelum dicoba lagi.

## 12a. Bug hunt T49 (2026-12-17)

Analisis, evaluasi, dan verifikasi terarah pada area yang diubah T49, dengan tes properti deterministik yang membandingkan SIMD terhadap Pure Go reference:

| Tes bughunt | Cakupan | Hasil |
|---|---|---|
| `TestBughunt49ConvSIMDProperty` | Grid acak bentuk/padding/groups conv (≥10 trial dijamin dieksekusi), f32/f64 | Lulus — tidak ada mismatch |
| `TestBughunt49StridedMatMulProperty` | Matmul A strided × B kontigu, bentuk acak, f32/f64 | Lulus |
| `TestBughunt49StridedStorageOffset` | Staging strided dengan offset storage non-nol | Lulus |

Cacat nyata yang **ditemukan dan diperbaiki** selama T49 (ringkas): staging strided awalnya 2,3× lebih lambat (metadata disalin per elemen) → diperbaiki 5,5×; loop conv staged tanpa partisi baris → 1,26×; batched matmul ~56× lebih lambat dari matmul individual → kernel SIMD 24×; fused reference ~6,5× lebih lambat dari unfused → fast path 6,2×. Kandidat yang **diukur lalu ditolak**: half precision staging (dua percobaan), dot SIMD int8 per panggilan.

Tidak ada bug baru ditemukan pada area yang diperiksa dalam bughunt ini; tes properti tetap ditambahkan sebagai jaring regresi.

Fuzz tambahan (T49.6): `FuzzMetadataArithmetic` (aritmetika shape/byte vs referensi int64, termasuk penolakan overflow) 956.937 eksekusi/10 detik dan `FuzzArgumentValidation` (rentang storage/offset acak: diterima tepat bila muat, tidak pernah panic) 946.679 eksekusi/10 detik, keduanya 0 kegagalan. Sebelumnya `FuzzSIMDStridedElementwise` 485.378 eksekusi/10 detik, 0 kegagalan.

## 12b. Kepatuhan aturan (2026-12-17)

Pemeriksaan aturan AGENTS.md/.agent/rules di codebase:

| Aturan | Status | Bukti |
|---|---|---|
| `gofmt`, `go vet`, `go test` | ✅ Lulus | Dijalankan di seluruh module |
| Komentar kode dalam bahasa Indonesia | ✅ | Semua komentar baru pada file T49 berbahasa Indonesia |
| Tidak panic untuk input invalid | ✅ | Kernel mengembalikan error/fallback eksplisit |
| Validasi dimensi/overflow sebelum alokasi | ✅ | `simdByteSize`, `checkedFloat32Count`, staging memakai `RequiredBytes` |
| Differential vs Pure Go dengan toleransi per-op | ✅ | Semua kernel baru punya tes diferensial |
| Benchmark menyatakan hardware/OS/Go/CPU/dtype/shape/thread | ✅ | Dicatat di §9–§13 |
| Panjang file sumber <395 baris (bila praktis) | ✅ | `kernels.go` 416→375 (helper dipindah ke `matmul_int8.go`). `simd_backend.go` 1407 baris dipecah per tanggung jawab menjadi 8 file: `simd_backend.go` (~83: tipe/konstruktor/helper op), `_supports.go` (~289), `_execute.go` (~274), `_matmul.go` (~240), `_staging.go` (~107), `_strided.go` (~129), `_fused.go` (~181), `_conv.go` (~60) — semuanya di bawah 395 baris. |
| Tidak ada global mutable state baru | ✅ | Hook `dotInt8` yang sempat ada sudah dihapus |

## 13. Profiling tambahan (2026-12-17) — conv2d dan fused op

**Metode:** host dan konfigurasi yang sama dengan §9; `-benchtime=100ms -count=3 -benchmem`.

### conv2d (`BenchmarkCPUConv2DReference`)

| Kasus | median ns/op | MB/s | B/op | allocs/op |
|---|---:|---:|---:|---:|
| f32 1x3x32x32 → 16x3x3x3 | ~1.514.151 | ~47 | 152.161 | 32 |
| f32 padded 1x3x32x32 → 16x3x3x3 | ~1.801.498 | ~44 | 160.353 | 32 |

- Belum ada jalur SIMD untuk conv2d; seluruh biaya ada di reference.
- Kandidat ekspansi, tetapi belum ada bukti bahwa kernel SIMD akan material: perlu desain im2col/direct-conv dan pengukuran sebelum klaim.
- **Ditindaklanjuti (optimasi reference, bukan SIMD):** loop staged contiguous dipartisi per baris output (n, oc, ho) sehingga dekomposisi koordinat dan `icBase` dihitung sekali per baris, bukan per elemen; urutan akumulasi per elemen tetap (icg, kh, kw menaik) sehingga hasil bit-identik dengan jalur generik. Pengukuran pada `benchtime` yang sama (300 ms, count=5, f32 1x3x32x32 → 16x3x3x3): baseline median ~1.444.289 ns/op → ~1.149.033 ns/op (**~1,26× lebih cepat**), di atas ambang material 10%. Tes conv diferensial lulus.
- **Ditindaklanjuti (kernel SIMD conv2d):** `simdConv2DFloat32/64` di amd64 dan arm64 (register blocking akumulator vektor selama loop kw; urutan akumulasi per elemen tetap icg, kh, kw). Profil dukungan pertama: NCHW kontigu, f32/f64, stride (1,1), dilation (1,1), padding dan groups bebas; mode lain ditolak Supports dan jatuh ke reference. Hasil `BenchmarkSIMDConv2D` (f32, count=3): bentuk kecil 1x2x8x8→3x3x3 reference ~8.483 ns/op → SIMD ~4.821 ns/op (**~1,76×**); bentuk besar 1x3x32x32→16x3x3x3 reference ~951.565 ns/op → SIMD ~515.359 ns/op (**~1,85×**). Diferensial `TestSIMDConv2DDifferential` (valid/padded/groups2/stride2-ditolak; f32/f64) lulus; cross-build arm64 lulus.

### Fused op (compiler, `Benchmark(Fused|Unfused)AddReluExecution`, n=16384 f32)

| Jalur | median ns/op | bytes-moved | workspace | B/op | allocs/op |
|---|---:|---:|---:|---:|---:|
| fused add+relu (reference) | ~1.639.550 | 196.608 | 0 | 70.688 | 97 |
| unfused add+relu (dua kernel) | ~0.295.269 | 327.680 | 65.536 | 138.865 | 147 |

- **Temuan:** pada host ini fused reference ~6,5× *lebih lambat* dari dua kernel unfused, karena `executeFusedElementwise` memakai jalur generik per elemen (broadcast index + baca/tulis per elemen), sedangkan jalur unfused memakai kernel contiguous terstaging yang cepat.
- Kernel fused SIMD (§9) tetap jauh lebih cepat (5.276 ns untuk n=16384) bila build `GOEXPERIMENT=simd` aktif; tanpa SIMD, fusion justru merugikan.
- Tindak lanjut yang dibenarkan: optimasi `executeFusedElementwise` (fast path typed contiguous same-shape) sebelum mengklaim manfaat fusion di build non-SIMD; ini pekerjaan T49.4, bukan klaim baru T49.1.
- **Ditindaklanjuti (T49.4):** `executeFusedElementwiseContiguous` ditambahkan (typed view langsung, aritmetika float64 sama via `fusedElementwiseValue` sehingga bit-identik). Hasil `BenchmarkFusedAddReluExecution`: median ~1.640.080 ns/op sebelum → ~265.087 ns/op sesudah (**~6,2× lebih cepat**), allocs 97 → 87; kini setara dengan dua kernel unfused. Tes parity fused (`fused_reference_test.go`) lulus.
- **Ditindaklanjuti (T49.1 butir 2):** kernel SIMD satu lintasan ditambahkan untuk `fused_add_add`, `fused_mul_add`, `fused_mul_mul`, `fused_elementwise_chain` (amd64 + arm64, `simdFusedArithFloat32/64`), dengan coverage SIMD f32/f64 kontigu dan tes diferensial `TestSIMDFusedArithDifferential` (n=32/33/127, kasus -0/±Inf/NaN). Hasil `BenchmarkSIMDFusedArith` (mul_add, n=16384 f32, count=5): reference ~178.063 ns/op → SIMD ~7.622 ns/op (**~23× lebih cepat**), CV rendah di kedua sisi.
- **Ditindaklanjuti (layout strided untuk fused):** fused biner (add+relu, add+sigmoid) dengan input strided kini di-stage ke buffer kontigu (`readStagedOperandFloat32/64`) lalu kernel fused SIMD dijalankan. `BenchmarkSIMDFusedAddReluStrided` (n=16384 f32, stride 2, count=5): reference ~1.684.627 ns/op → SIMD ~137.000 ns/op (**~12,3× lebih cepat**). Diferensial `TestSIMDFusedStridedDifferential` (add+relu & add+sigmoid, f32/f64, stride 2/3) lulus. `fused_add_sigmoid` kemudian ditindaklanjuti: `simdFusedAddSigmoidFloat32/64` (amd64 memakai exp vektor yang ada; arm64 scalar-lane exp seperti jalur unary NEON), coverage SIMD f32/f64 kontigu, dan `TestSIMDFusedAddSigmoidDifferential` (n=32/33/127/1024, kasus NaN/±Inf/saturasi). Hasil `BenchmarkSIMDFusedAddSigmoid` (n=16384 f32, count=5): reference ~683.054 ns/op → SIMD ~182.680 ns/op (**~3,7× lebih cepat**).

### int8 (`src/quantization`, benchmark yang ada)

| Benchmark | median ns/op | MB/s | B/op | allocs/op |
|---|---:|---:|---:|---:|
| QuantizeInt8PerTensor | ~159.709 | ~250 | 123.341 | 27 |
| QuantizeInt8PerChannel | ~267.097 | ~150 | 123.336 | 27 |
| QuantizeInt8PerBlock | ~198.940 | ~206 | 123.336 | 27 |
| DequantizeInt8PerTensor | ~249.503 | ~160 | 154.056 | 27 |
| QuantizedMatMul | ~484.138 | ~25,4 | 76.536 | 41 |

- Belum ada kernel SIMD int8: `SupportsReason` SIMD hanya menerima float32/float64, sehingga seluruh jalur int8 berjalan di reference.
- `QuantizedMatMul` (~25 MB/s) adalah hotspot kandidat, tetapi implementasi SIMD int8 (konversi/packed dot product) berisiko dan belum terbukti material; wajib desain + pengukuran sebelum dipromosikan.
- Hasil ini adalah baseline profiling, bukan klaim dukungan SIMD int8.

#### Desain kernel int8 untuk `QuantizedMatMul` (draf, belum diimplementasikan)

**Kontrak semantik (tidak berubah):** `QuantizedMatMul(a, b, paramsA, paramsB)` → tensor float32 `[M,N]`; A int8 `[M,K]`, B int8 `[K,N]`; skema per_tensor/per_channel (A: M saluran, B: N saluran); seluruh validasi dan error tetap sama (dtype non-int8, rank bukan 2, dimensi tidak cocok, skema none/per_block ditolak).

**Reformulasi aljabar (kunci agar SIMD integer bisa dipakai):**

```
acc_ij = Σ_k (a_ik − zpA_i)(b_kj − zpB_j)
       = Σ a_ik·b_kj  −  zpA_i·colSumB_j  −  zpB_j·rowSumA_i  +  K·zpA_i·zpB_j
```

dengan `rowSumA_i = Σ_k a_ik` dan `colSumB_j = Σ_k b_kj`. Semua suku integer eksak; koreksi dilakukan di int64. Ini menghapus konversi float per elemen yang saat ini mendominasi (~25 MB/s).

**Primitif SIMD terverifikasi (Go 1.27 `simd/archsimd`):** `Int8x16.MulWidenLo/MulWidenHi → Int16x8`; `Int16x8.DotProductPairs → Int32x4` (pola pmaddwd); `Int32x8.Add`, `Int32x8.ConvertToFloat32`.

**Dot 16 elemen:** `prodLo := a.MulWidenLo(b)`, `prodHi := a.MulWidenHi(b)`, lalu `prodLo.DotProductPairs(ones)` + `prodHi.DotProductPairs(ones)` diakumulasi ke `Int32x4`. Produk int16 maks 127·127 = 16129; jumlah pasangan maks 32258 → aman int32. Akumulasi int32 di-widen ke int64 setiap blok K (mis. 1024 elemen; batas aman ~66k per lane) agar K besar tidak overflow.

**Packing:** B `[K,N]` ditranspose ke `Bt [N,K]` (workspace per panggilan) agar baris `Bt_j` kontigu dan bisa di-load vektor; sekaligus dihitung `colSumB_j`. `rowSumA_i` dihitung sekali O(M·K). A dibaca baris kontigu langsung. Packing O(K·N) sekali per panggilan → dispatch hanya di atas ambang K·N yang ditentukan benchmark (bukan tebakan).

**Konversi akhir:** `scaledScaleProductFloat32(float64(accInt64), scaleA_i, scaleB_j)` — mempertahankan perilaku overflow-safe yang ada.

**Dispatch/fallback:** file bertag `goexperiment.simd && amd64` (arm64 menyusul bila primitif setara tersedia), dengan implementasi skalar lama tetap sebagai fallback. Tanpa tag/eksperimen atau CPU tanpa AVX2 → jalur lama; perilaku default build tidak berubah. Tidak ada mutasi GOMAXPROCS; paralelisasi baris i hanya bila terukur.

**Numerik/parity:** aritmetika integer eksak lalu pembulatan float32 sekali → diharapkan identik dengan jalur float64 lama untuk rentang tanpa overflow. Toleransi 0 ditargetkan; selisih apa pun harus didokumentasikan.

**Tes yang diwajibkan:** diferensial vs jalur float64 lama (per_tensor/per_channel, K ∈ {1,15,16,17,31,64,127,1024}, nilai −128..127, zp nonzero, M/N=1); bounding K besar (overflow guard); konkurensi (workspace per panggilan); unsupported (dtype/rank/skema) harus error sama.

**Benchmark/before-after:** `BenchmarkQuantizedMatMul` 64×64×64 baseline ~484 µs. Hanya dipertahankan bila ≥10% lebih cepat (aturan materialitas), CV ≤20%, ≥5 sampel.

**Risiko & mitigasi:** overflow int32 → widening periodik + tes adversarial; overhead packing pada bentuk kecil → ambang dari pengukuran; API SIMD eksperimental → isolasi build tag + fallback skalar wajib.

**Acceptance:** parity dengan jalur lama pada semua tes, speedup ≥10% terukur (atau revert), fallback skalar benar, tanpa perubahan API publik.

**Hasil implementasi (2026-12-17):**

| Tahap | median ns/op | MB/s | allocs/op | Verdict |
|---|---:|---:|---:|---|
| Baseline lama (float64 per elemen) | 484.138 | ~25,4 | 41 | baseline |
| Reformulasi integer + dot skalar | 349.652 | ~37,6 | 44 | **~1,4× lebih cepat — dipertahankan** |
| Dot SIMD int8 (Int16x16 pmaddwd) | ~553.000 | ~22 | 44 | **lebih lambat dari skalar — DITOLAK dan direvert** |

- Reformulasi `Σ a·b − zpA·colSumB − zpB·rowSumA + K·zpA·zpB` dengan packing B transposed dipertahankan; dot SIMD int8 per panggilan tidak menguntungkan pada 64³ karena overhead per-dot (broadcast dan pemanggilan tak langsung) mendominasi K kecil.
- Parity: `TestQuantizedMatMulIntegerParity` (per_tensor/per_channel, K ∈ {1,15,16,17,31,64,127,1024}, nilai ekstrem, zp di luar rentang int8) lulus vs algoritma float64 lama; `dotInt8Scalar` exact untuk nilai ekstrem.
- Kernel SIMD int8 tidak dikirim; pelajaran: SIMD int8 baru layak bila dipakai untuk seluruh kernel (bukan per dot) dan diukur menang sebelum dipromosikan.

### matmul strided vs kontigu (`BenchmarkCPUMatMulReference`, n=64)

| Kasus | median ns/op | MB/s | FLOP/s | Verdict |
|---|---:|---:|---:|---|
| f32 kontigu | ~199.124 | ~246 | ~2,6 GFLOP/s | baseline |
| f32 strided-input | ~9.153.308 | ~5,4 | ~57 MFLOP/s | **~46× lebih lambat** |
| f64 kontigu | ~194.561 | ~505 | ~2,7 GFLOP/s | baseline |
| f64 strided-input | ~9.251.700 | ~10,6 | ~56 MFLOP/s | **~48× lebih lambat** |

- Penyebab: matmul strided memakai jalur generik reference per elemen; backend SIMD hanya menerima input kontigu, sehingga tidak ada jalur cepat.
- Ini bottleneck strided terbesar yang terukur sejauh ini. Kandidat penutup: staging input strided ke buffer kontigu (pola `simd_strided_stage.go` yang sudah dioptimasi) lalu menjalankan kernel matmul kontigu yang ada.
- **Ditindaklanjuti:** `executeMatMulStrided` (staging via `stageStridedFloat32/64` lalu kernel matmul SIMD kontigu) ditambahkan; `SupportsReason` menerima input strided non-transposed untuk matmul rank-2 dua input. Hasil `BenchmarkSIMDStridedMatMul` (64×64 f32, A dan B strided, count=3): reference ~8.093.000 ns/op → SIMD ~420.951 ns/op (**~19× lebih cepat**), kedua sisi CV rendah. Diferensial `TestSIMDStridedMatMulDifferential` (A strided, B strided, keduanya; f32/f64) lulus.
- **Ditindaklanjuti (bias 3-input):** `executeMatMulWithBias` menambahkan dukungan bias rank-1 `[n]` untuk operand kontigu maupun strided (staging); `SupportsReason` menerima tiga input non-transposed setelah validasi bias. Jalur khusus transposed-B tetap tidak berubah. Untuk float64 hasil identik dengan reference; untuk float32 bias ditambahkan setelah pembulatan matmul (selisih paling besar ~1 ulp, dalam toleransi matmul terdokumentasi). Diferensial `TestSIMDMatMulBiasDifferential` (kontigu, A-strided, B-strided; f32/f64) lulus.

---
*T49.1 subtasks status: [x] Analisis state saat ini ✓ · [x] Gap analysis ✓ · [x] Rencana implementasi ✓ · [x] Butir 1 (definisi native CPU kernel) ✓ · [x~] Butir 2 (ekspansi kernel SIMD: strided elementwise/reduction + fused add+relu selesai; f16/bf16/int8/conv2d/fused lain terbuka) ✓ · [x] Butir 3 (observability dispatch) ✓ · [x] Butir 4 (tes kategori lengkap + diferensial fused) ✓ · [x] Butir 5 (CPU feature separation) ✓ · [~] Acceptance criteria terpenuhi untuk kernel yang ada*
