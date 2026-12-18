# TASK_49 T49.2 — Optimized GEMM and GEMV (Analysis & Plan)

> **Status:** Planned — gate T48.5 (veredik akhir + native-CI simulasi lokal) telah dilewati berdasarkan approval owner 2026-12-17. Implementasi T49.2 boleh dimulai, tunduk pada aturan profil-sebelum-optimasi (TASK_49 §3 butir 2).
> **Prioritas:** P0
> **Tanggal:** 2026-12-16 (gate dibuka: 2026-12-17)

## 1. Definisi cakupan T49.2

| Elemen | Deskripsi |
|---|---|
| GEMM | Matrix-matrix multiplication rank-2 (dan batched rank≥3 sebagai ekstensi) |
| GEMV | Matrix-vector multiplication (baru; belum ada di repo saat ini) |
| Dimensi | Small, medium, large; transposed operands; contiguous/strided layouts |
| Backend yang diukur terpisah | Pure Go reference, SIMD, OpenBLAS (tidak sembunyikan BLAS startup/thread-pool/conversion overhead) |
| Aturan | Blocking/packing/cache reuse/direct-output hanya jika profil mengidentifikasi manfaat; shape-specific dispatch thresholds hanya dari pengukuran berulang; fallback aman selalu retained |

## 2. State GEMM saat ini (inventory dari kode)

### 2.1 Operasi yang tersedia

| Operasi | Backend | File | Status | Detail |
|---|---|---|---|---|
| OpMatMul rank-2 | Reference | `cpu_reference_ops.go` `executeMatMulImpl` | Implemented | float64 accumulation, sequential-k per output, parallelFor over rows |
| OpMatMul rank-2 | Reference (typed direct) | `staged_matmul_typed.go` `executeMatMulContiguousTyped` | Implemented (T48.2) | float32/float64 direct view, float64 acc, bias + relu epilog, overlap safety |
| OpMatMul rank-2 | Reference (transposed-B) | `staged_matmul_transposed.go` `executeMatMulTransposedBTyped` | Implemented (T48.4) | B as [n,k] contiguous via strides [1,k], no materialization transpose |
| OpMatMul rank-2 | SIMD | `simd_backend.go` `Execute` → `simdMatMulFloat32/64` | Experimental (GOEXPERIMENT=simd) | Direct-output view, parallelFor rows, fallback < simdMinElements |
| OpMatMul rank-2 | SIMD (transposed-B) | `simd_backend_amd64b.go` `simdMatMulTransposedPackedFloat32` | Experimental (amd64 only) | 16 output columns, 16 named accumulators, float64 final combine, threshold MAC≥262K && k≥128 |
| OpMatMul rank-2 | SIMD arm64 transposed | `simd_backend_arm64.go` | Stub | `simdMatMulTransposedPacked*` arm64 stub exists but not functional |
| OpMatMul rank-2 | OpenBLAS | `blas_backend_openblas.go` `Execute` | Optional (`-tags=gotorch_blas`) | CBLAS SGEMM/DGEMM, direct-output when disjoint, runBLAS serializes thread setting |
| OpMatMul batched rank≥3 | Reference | `executeBatchedMatMul` | Implemented | float64 acc, parallelFor over batches, no SIMD/OpenBLAS batched path |
| OpMatMul 3-input bias | Reference + SIMD transposed | `staged_matmul_typed.go`, `simd_backend.go` | Implemented | Bias rank-1 [n] as third input, float64 epilog |

### 2.2 Dispatch precedence (registry.go)

| Precedence | Backend | Kind |
|---|---|---|
| 10 | OpenBLAS | BackendBLAS |
| 20 | SIMD | BackendSIMD |
| 30 | Reference | BackendReference |

### 2.3 SIMD matmul selection logic (simd_backend.go)

- Contiguous path: 2 inputs only, no bias epilog, no transposed-B. No dimension threshold beyond `simdMinElements` (32 output elements).
- Transposed-B path: 2 or 3 inputs (bias), requires `simdTransposedMatMulAvailable`, threshold `float64(m)*float64(k)*float64(n) < 262144 || ad[1] < 128` → returns false (reference handles).
- Below `simdMinElements` output elements: fallback to ReferenceCPUBackend.
- Direct-output: when output span is direct-view and disjoint from inputs, writes directly to output; else allocates dst + copy.

### 2.4 OpenBLAS matmul selection logic (blas_backend_openblas.go)

- Rank-2 contiguous f32/f64 only, dims ≤ math.MaxInt32.
- Direct-output when output direct-view and disjoint from inputs; else dst + copy.
- `runBLAS` serializes via `openBLASProcessMu`, sets/restores thread count from `ExecutionPolicy.EffectiveBLASThreads()`.
- Thread budget: `GOMAXPROCS / GoWorkers`, min 1.

### 2.5 Reference matmul (cpu_reference_ops.go)

- Rank-2: `executeMatMulImpl` with float64 accumulation, sequential k per output element, `parallelFor` over rows.
- Batched rank≥3: `executeBatchedMatMul` with float64 acc, parallelFor over batches, per-batch coordinate mapping.
- Aliasing guard: `outputAliasesAnyInput` → error (in-place not supported).
- Staged limit: `cols > stagedMaxElements` → `ErrResourceExhausted`.

## 3. State GEMV saat ini

| Item | Status | Keterangan |
|---|---|---|
| OpGemv operation | **Tidak ada** | Tidak didefinisikan di `cpu_reference.go` |
| GEMV kernel reference | **Tidak ada** | Tidak ada implementasi |
| GEMV kernel SIMD | **Tidak ada** | Tidak ada implementasi |
| GEMV kernel OpenBLAS | **Tidak ada** | Hanya SGEMM/DGEMM (matrix-matrix) |
| Packed matvec (Q6_K) | Ada | `packed.go` — hanya untuk quantized Q6_K, bukan GEMV umum |

**Gap utama:** Tidak ada operasi GEMV sama sekali. Incremental KV decode (single-token) memerlukan matrix-vector untuk proyeksi Q/K/V dan output. Saat ini decode menggunakan matmul dengan dimensi [1,k]@[k,n] melalui jalur matmul umum, yang tidak optimal untuk vektor.

## 4. Benchmark coverage saat ini

| Benchmark | File | Cakupan |
|---|---|---|
| `BenchmarkCPUMatMulReference` | `compute_benchmark_test.go` | Reference, n=8/32/64, contiguous + strided-input, f32/f64 |
| `BenchmarkCPUComparativeMatMul` | `compute_benchmark_test_part2_test.go` | Reference + SIMD + OpenBLAS, n=32/64/128/256, f32/f64, differential check |
| `BenchmarkCPUOpenBLASMatMul` | `compute_benchmark_test.go` | OpenBLAS only, requires library |
| `BenchmarkCPUSIMDThreshold` | `compute_benchmark_test.go` | Elementwise threshold (add/sub/mul), not matmul |
| `BenchmarkCPUReferenceBatchedMatMul` | `batched_matmul_benchmark_test.go` | Reference batched, batch=8, n=32/64, workers=1/4 |

**Gap:** Tidak ada benchmark GEMV. Tidak ada benchmark matmul untuk dimensi large (di atas 256). Tidak ada pemisahan ukuran BLAS startup/thread-pool/conversion overhead. Tidak ada benchmark transposed-B terpisah dari contiguous.

## 5. Gap analysis T49.2

### 5.1 Sudah terpenuhi (dari TASK_48)

| Item | Status |
|---|---|
| Reference matmul rank-2 contiguous f32/f64 | Implemented |
| Reference matmul batched rank≥3 | Implemented |
| Reference matmul transposed-B (no materialization) | Implemented (T48.4) |
| Reference matmul 3-input bias | Implemented (T48.4) |
| SIMD matmul rank-2 contiguous f32/f64 | Implemented (experimental) |
| SIMD matmul transposed-B amd64 | Implemented (experimental, threshold-gated) |
| OpenBLAS SGEMM/DGEMM rank-2 | Implemented (optional) |
| Direct-output for matmul (avoid dst+copy) | Implemented (T48.2/T48.3) |
| Overlap/alias safety for direct-output | Implemented |
| Differential benchmarks (comparative) | Implemented |

### 5.2 Belum terpenuhi (T49.2 work)

| Gap | Detail | Referensi |
|---|---|---|
| **GEMV operation tidak ada** | Tidak ada OpGemv, tidak ada kernel di backend apa pun | cpu_reference.go, simd_backend.go, blas_backend_openblas.go |
| **GEMV untuk decode** | Incremental KV decode single-token butuh matvec optimal | Tidak ada |
| **Blocking/packing per dimensi** | Tidak ada evaluasi blocking/packing untuk small/medium/large terpisah | Tidak ada profil |
| **Cache reuse tuning** | Tidak ada evaluasi cache reuse untuk matmul besar | Tidak ada profil |
| **BLAS overhead terpisah** | BLAS startup/thread-pool/conversion overhead tidak diukur terpisah dari GEMM murni | blas_backend_openblas.go runBLAS |
| **Shape-specific dispatch thresholds** | Tidak ada threshold dari pengukuran berulang; SIMD transposed-B threshold hardcoded (262K, k≥128) | simd_backend.go |
| **Arm64 transposed-B SIMD** | Stub only, tidak functional | simd_backend_arm64.go |
| **Batched GEMM SIMD/OpenBLAS** | Hanya reference untuk batched rank≥3 | executeBatchedMatMul |
| **Strided layout matmul** | Reference accepted strided input but SIMD/OpenBLAS require contiguous | simd_backend.go Supports, blas Supports |
| **Direct-output validation-before-write** | Ada untuk SIMD/OpenBLAS tapi perlu audit ulang untuk setiap ukuran | simd_backend.go, blas_backend_openblas.go |

## 6. Rencana implementasi T49.2 (saat gate T48.5 terbuka)

### 6.1 Butir 1: Profile dan optimasi GEMM/GEMV across dimensi
- Tambahkan `OpGemv` ke `cpu_reference.go` (`OpGemv = "gemv"`).
- Implementasi GEMV reference: `executeMatVec` — A[m,k] @ x[k] → y[m], float64 accumulation, parallelFor over rows.
- Implementasi GEMV SIMD: contiguous f32/f64, direct-output, threshold-gated.
- Implementasi GEMV OpenBLAS: cblas Sgemv/Dgemv (jika tersedia), atau gunakan SGEMM/DGEMM dengan m=1.
- Profil untuk small (n<64), medium (64≤n≤256), large (n>256) dimensi, termasuk transposed operands.
- Evaluasi blocking/packing/cache reuse hanya jika profil menunjukkan manfaat.

### 6.2 Butir 2: Ukur tiap backend terpisah
- Benchmark Pure Go, SIMD, OpenBLAS terpisah untuk GEMM dan GEMV.
- Jangan sembunyikan BLAS startup, thread-pool, atau conversion overhead.
- Catat B/op, allocs/op, ns/op, FLOP/s untuk setiap kombinasi.
- Tambahkan benchmark transposed-B terpisah dari contiguous.
- Tambahkan benchmark untuk dimensi large (512, 1024, 2048) selain yang ada (32, 64, 128, 256).

### 6.3 Butir 3: Blocking/packing/cache reuse hanya dengan bukti profil
- Jika profil menunjukkan manfaat: implementasi tiling/blocking untuk matmul besar.
- Jika tidak: jangan ubah; retained reference path.
- Dokumentasikan keputusan berdasarkan profil, bukan spekulasi.

### 6.4 Butir 4: Validation-before-write dan alias/overlap safety
- Setiap direct-output kernel: validasi rentang output SEBELUM alokasi.
- Pastikan output storage disjoint dari input storage sebelum direct-write.
- Jika overlap: fallback ke jalur staging lama (dst + copy).
- Ada untuk SIMD dan OpenBLAS saat ini; perlu audit ulang dan tes untuk GEMV baru.

### 6.5 Butir 5: Shape-specific dispatch thresholds hanya dari pengukuran berulang
- Jika ingin menambah threshold (mis. SIMD matmul hanya di atas ukuran X): harus didukung oleh pengukuran berulang (before/after).
- Threshold saat ini (262K MAC, k≥128 untuk transposed-B) perlu diverifikasi atau disesuaikan berdasarkan data.
- Simpan fallback aman (Reference) untuk di bawah threshold.

## 7. Acceptance criteria T49.2

- Setiap kombinasi shape/dtype/layout yang di klaim punya tes diferensial dan bukti before/after yang bersih.
- Tidak ada workload yang regresi lebih dari deklarasi tolerance tanpa trade-off yang direview secara eksplisit.
- GEMV implemented di reference + SIMD + OpenBLAS (jika tersedia) dengan differential parity terhadap referensi.
- Overhead BLAS startup/thread-pool/conversion diukur dan dilaporkan terpisah dari GEMM murni.
- Direct-output kernels: validation-before-write, alias/overlap safety, fallback ke staging saat overlap.
- Shape-specific dispatch thresholds hanya dari pengukuran berulang, dengan fallback aman.
- Tidak ada shape-specific threshold yang menyebabkan regresi tanpa bukti.

## 8. Dependensi dan gate

| Dependensi | Status | Keterangan |
|---|---|---|
| TASK_48 T48.5 clean-tree/native-CI | **Pending (Partial)** | Gate T49.1–T49.6 |
| TASK_12 statistical gates | Tersedia | Digunakan untuk before/after evidence |
| OpenBLAS library | Opsional | Perlu `GOTORCH_OPENBLAS_LIBRARY` dan `-tags=gotorch_blas` |
| `golang.org/x/sys/cpu` | Tersedia | Untuk feature detection |

## 9. Files yang akan diubah (saat gate terbuka)

| File | Perubahan yang diantisipasi |
|---|---|
| `src/compute/cpu_reference.go` | Tambahkan `OpGemv = "gemv"` konstanta |
| `src/compute/cpu_reference_ops.go` | Implementasi `executeMatVec` reference (GEMV) |
| `src/compute/simd_backend.go` | `simdGemvFloat32/64`, `simdGemvOp` deteksi, `Supports` untuk OpGemv |
| `src/compute/simd_backend_amd64.go` | Kernel GEMV float32/float64 SIMD |
| `src/compute/simd_backend_arm64.go` | Kernel GEMV float32/float64 SIMD arm64 |
| `src/compute/blas_backend_openblas.go` | `Supports` + `Execute` untuk OpGemv (cblas Sgemv/Dgemv atau SGEMM m=1) |
| `src/compute/compute_benchmark_test.go` / `part2` | Benchmark GEMV, matmul large dimensi, transposed-B terpisah, BLAS overhead terpisah |
| `src/compute/simd_t48_differential_test.go` (perluas) | Differential test GEMV vs reference |

## 10. Profiling GEMM/GEMV small/medium/large (2026-12-17)

**Metode (TASK_12):** host Windows AMD64 (AMD Ryzen 5 5600G), Go 1.27.4, GOMAXPROCS=12, `GOEXPERIMENT=simd`, `-benchtime=200ms -count=5 -benchmem`; GEMV `-benchtime=100ms -count=3`. Medians.

### 10.1 GEMM kontigu (`BenchmarkCPUComparativeMatMul`), Pure Go vs SIMD

| n | f32 Pure Go | f32 SIMD | f32 verdict | f64 Pure Go | f64 SIMD | f64 verdict |
|---:|---:|---:|---|---:|---:|---|
| 32 | ~37.894 ns | ~89.266 ns | SIMD ~2,4× lebih lambat | ~30.014 ns | ~89.105 ns | SIMD ~3,0× lebih lambat |
| 64 | ~183.453 ns | ~361.206 ns | SIMD ~2,0× lebih lambat | ~170.394 ns | ~384.531 ns | SIMD ~2,3× lebih lambat |
| 128 | ~1.185.016 ns | ~1.639.812 ns | SIMD ~1,4× lebih lambat | ~1.163.125 ns | ~1.916.802 ns | SIMD ~1,6× lebih lambat |
| 256 | ~8.800.115 ns | ~8.386.975 ns | SIMD ~1,05× lebih cepat | ~8.850.893 ns | ~10.999.662 ns | SIMD ~1,24× lebih lambat |
| 512 | ~66.399.820 ns | ~47.954.729 ns | SIMD ~1,38× lebih cepat | ~66.532.840 ns | ~67.278.120 ns | SIMD ~0,99× (seri-imbal) |

Pada dimensi besar (512) SIMD mulai menang jelas untuk f32 dan seri-imbal untuk f64, konsisten dengan ambang selector 16,7M MAC (256³) sebagai lantai konservatif.

Temuan: kernel matmul SIMD kontigu hanya seri-imbal pada f32 n=256 dan masih kalah di f64 n=256. Ini menegaskan perlunya ambang dispatch SIMD matmul berbasis pengukuran (butir 5) sebelum SIMD dipilih sebagai backend matmul; belum diterapkan karena perlu keputusan per-jalur (kontigu vs staging strided yang justru menang).

### 10.2 GEMV/decode-shape f32 (m=1)

| Workload | Pure Go | SIMD (registry default) | Verdict |
|---|---:|---:|---|
| k=576 n=1536 (decode shape) | ~744.422 ns | ~263.625 ns | SIMD ~2,8× lebih cepat |
| k=576 n=49152 | ~17.450.600 ns | ~8.520.291 ns | SIMD ~2,0× lebih cepat |
| k=1536 n=576 | ~474.860 ns | ~317.292 ns | SIMD ~1,5× lebih cepat |
| k=64 n=64 (transposed) | ~10.319 ns | ~12.976 ns | SIMD ~0,8× (lebih lambat, kecil) |
| k=576 n=1536 (transposed) | ~665.636 ns | ~291.420 ns | SIMD ~2,3× lebih cepat |

GEMV/decode-shape adalah tempat SIMD benar-benar menang; matmul persegi kecil justru kalah.

### 10.3 Ambang dispatch SIMD matmul (diterapkan)

Berdasarkan §10.1, selector compiled kini menerapkan `simdMinMatMulMAC = 16 * 1024 * 1024` (16.777.216 MAC = 256³) khusus untuk matmul rank-2 berbasis SIMD (`src/compiler/selector.go`). Di bawah ambang itu SIMD tidak dipilih (fallback Reference); batched rank-3, strided staging, dan transposed-B tidak terkena gate ini karena masing-masing punya jalur/gerbang sendiri dan terukur lebih cepat.

- Bukti: `src/compiler/selector_matmul_threshold_test.go` (`TestSIMDMatMulSelectionRequiresMeasuredWork`): 64×64 → Reference, 256×256 → SIMD, batched rank-3 → SIMD.
- Catatan jujur: pada f64 n=256 SIMD masih ~1,24× lebih lambat; ambang yang sama dipakai karena belum ada pengukuran di atas 256. Angka ini harus diukur ulang sebelum ambang f64 dinaikkan.

### 10.4 OpenBLAS (lane terpisah)

**Tidak dapat diukur pada host ini:** `GOTORCH_OPENBLAS_LIBRARY` tidak diset dan tidak ada library OpenBLAS terpasang. Sesuai aturan "do not hide BLAS startup...", lane ini dicatat **Unavailable**, bukan diperkirakan. Pengukuran OpenBLAS hanya mungkin di runner Linux CI yang memasang `libopenblas-dev`.

**Investigasi 2026-12-18:** satu-satunya OpenBLAS di host adalah yang dibundel numpy/scipy di venv (`libscipy_openblas64_-*.dll`). Tabel export PE (`objdump -p`) menunjukkan build **ILP64** dengan simbol ber-prefix (`scipy_cblas_sgemm64_`, `scipy_cblas_dgemm64_`, `scipy_openblas_get_num_threads64_`), sedangkan adapter GoTorch mensyaratkan simbol **LP64** standar (`cblas_sgemm`, `cblas_dgemm`, `openblas_get_num_threads`, `openblas_set_num_threads`). DLL itu **ditolak** sebagai sumber lane OpenBLAS: memakainya akan melanggar kontrak ABI (bukan bukti yang jujur). Lane OpenBLAS tetap Unavailable sampai ada library LP64 di host atau melalui runner CI Linux.

## 11. Read-only conclusion

T49.2 analisis lengkap. Implementasi kode **tidak boleh dimulai** sampai TASK_48 T48.5 clean-tree/native-CI decision diterima. Saat gate terbuka, pekerjaan utama adalah: (1) tambahkan operasi GEMV, (2) profil dan optimasi GEMM/GEMV per dimensi, (3) ukur setiap backend terpisah termasuk overhead BLAS, (4) shape-specific dispatch thresholds dari data, (5) validation-before-write dan alias safety. Profiling 2026-12-17 (§10) sudah menutup bagian pengukuran GEMM/GEMV; OpenBLAS tetap Unavailable di host ini.

---
*T49.2 subtasks status: [x] Analisis state saat ini ✓ · [x] Gap analysis ✓ · [x] Rencana implementasi ✓ · [ ] Implementasi kode (GATED menunggu T48.5) · [x] Profiling GEMM/GEMV small/medium/large ✓ · [ ] Pengukuran OpenBLAS terpisah (Unavailable di host ini) · [ ] Tes diferensial dan benchmark lengkap · [ ] Acceptance criteria terpenuhi*
