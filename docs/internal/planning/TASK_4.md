# TASK 4 — Advanced Tensor & Numerical Computing

> **Status:** Planned  
> **Repository:** `adhitiad/gotorch`  
> **Execution branch:** `adhitiad_gpt`  
> **Baseline:** Current tensor, dtype, shape, storage, autograd, and CPU compute contracts  
> **Related plans:** `TASK_2.md` (core correctness and CPU backend), `TASK_5.md` (compiler and kernel engineering)  
> **Primary target:** Tensor engine dan numerical computing yang akurat, kaya operasi, hemat memori, aman untuk concurrency, dan konsisten pada seluruh backend yang dinyatakan didukung.

---

## 1. Tujuan

Mengembangkan GoTorch dari tensor engine dasar menjadi **advanced tensor and numerical computing engine** untuk kebutuhan machine learning, deep learning, scientific computing, dan high-performance numerical workloads.

TASK_4 berfokus pada kualitas abstraksi dan semantik komputasi tensor. Optimisasi compiler dan kernel execution yang bersifat graph-level dikerjakan pada TASK_5. Kernel dasar dan backend CPU tetap terhubung melalui kontrak `compute`, tetapi TASK_4 tidak mengambil alih roadmap compiler.

Hasil akhir:

1. Tensor mendukung operasi dense dan advanced layouts dengan semantik yang eksplisit.
2. Numerik dapat diprediksi lintas dtype dan backend dengan toleransi yang terdokumentasi.
3. Linear algebra dan operasi tensor memiliki coverage yang relevan untuk model ML/DL.
4. Autograd konsisten dengan operasi tensor yang dinyatakan differentiable.
5. Storage, view, aliasing, memory lifetime, dan concurrency aman.
6. API cukup konsisten untuk dipakai framework, compiler, training, inference, dan ecosystem packages.

**Peringatan ruang lingkup:** Jangan mengejar banyak operasi sebelum semantik, numerical correctness, dan resource lifecycle stabil. Sparse, low-precision, dan dynamic shape yang hanya memiliki tipe/interface tanpa operasi end-to-end tidak boleh dinyatakan implemented.

## 2. Aturan Implementasi

1. **Semantik lebih dahulu.** Setiap operasi harus mendefinisikan input constraints, output shape/dtype, layout, aliasing, error, determinism, dan gradient behavior.
2. **Reference implementation adalah oracle.** Backend optimized harus dapat dibandingkan terhadap reference path.
3. **Tidak ada silent conversion.** Dtype promotion, rounding, overflow, NaN/Inf, dan accumulation precision harus eksplisit.
4. **Ownership wajib jelas.** View, alias, retained storage, asynchronous operations, dan buffer reuse tidak boleh menyebabkan use-after-release, double release, atau data race.
5. **Backward compatibility.** Perubahan kontrak publik membutuhkan migration notes dan tests.
6. **Platform-aware.** Windows AMD64 merupakan target produksi utama; Linux AMD64 dan Linux ARM64 merupakan compatibility targets sesuai arsitektur repository.
7. **Tidak ada klaim tanpa bukti.** Status implemented membutuhkan unit, numerical, integration, edge-case, dan bila relevan race/fuzz tests.
8. **TASK_4 tidak menggantikan TASK_5.** Fusion, compiler lowering, execution planner, dan autotuning graph-level dikelola dalam TASK_5.

## 3. Baseline dan Audit Wajib

Sebelum menambah operasi, audit status aktual pada branch `adhitiad_gpt` untuk package:

- `src/tensor`
- `src/dtype`
- `src/shape`
- `src/storage`
- `src/memory`
- `src/compute`
- `src/autograd`
- `src/quantization`
- `src/linalg` atau package linear-algebra lain jika sudah ada

- [ ] Inventarisasi semua constructors, tensor accessors, views, operations, dtype, layouts, allocators, dan storage implementations.
- [ ] Buat operation matrix berisi input shape/dtype, output shape/dtype, broadcasting, layout, aliasing, error behavior, determinism, dan gradient support.
- [ ] Tandai fitur: Implemented, Partial, Experimental, Reference-only, atau Missing.
- [ ] Jalankan seluruh tests dan catat baseline coverage serta benchmark.
- [ ] Audit pembatasan rank, element count, allocation size, stride, offset, dan integer overflow.
- [ ] Audit concurrency, storage refcount, view lifetimes, buffer pooling, dan close semantics.
- [ ] Identifikasi overlap atau duplikasi antara tensor ops, compute kernels, autograd ops, dan linalg packages.
- [ ] Pastikan dokumentasi kontrak mencerminkan code pada branch target.

**Acceptance criteria**
- [ ] Audit menyertakan path file/API dan test evidence.
- [ ] Tidak ada operasi existing yang diimplementasikan ulang sebelum gap-nya diketahui.
- [ ] Baseline test dan benchmark dapat dijalankan kembali.
- [ ] Unsupported behavior terdokumentasi dan menghasilkan error eksplisit.

---

## 4. Work Breakdown

## P4.0 — Tensor Semantics, Metadata, dan Ownership

**Tujuan:** Menguatkan fondasi tensor agar seluruh operasi lanjutan memiliki kontrak konsisten.

- [ ] Tetapkan semantik dtype, shape, rank, strides, layout, device, storage, ownership, mutability, dan contiguity.
- [ ] Definisikan scalar, zero-sized tensor, empty batch, singleton dimension, dan zero-dimension behavior.
- [ ] Audit checked arithmetic untuk numel, byte size, stride, offset, index, dan allocation.
- [ ] Definisikan view versus copy untuk reshape, transpose, slice, narrow, select, broadcast, contiguous, dan clone.
- [ ] Definisikan read/write behavior bagi overlapping dan zero-stride views.
- [ ] Tegaskan aturan mutation dan aliasing; operasi yang tidak dapat menjamin unique writable elements harus menolak bulk write.
- [ ] Pastikan Retain/Close/release lifecycle independen untuk setiap handle.
- [ ] Tambahkan safe metadata inspection tanpa membuka mutable backing buffer.
- [ ] Definisikan device placement dan perpindahan device tanpa mengasumsikan hardware tersedia.
- [ ] Tambahkan invariant checker untuk internal tensor state pada test/debug builds.

**Acceptance criteria**
- [ ] Semua constructor dan view memiliki contract tests.
- [ ] View mempertahankan storage lifetime sesuai kontrak.
- [ ] Tidak ada overflow pada shape/stride/offset/allocation calculations.
- [ ] Aliasing dan overlapping write menghasilkan perilaku yang terdefinisi.
- [ ] Zero-value, closed tensor, empty tensor, dan invalid tensor ditangani konsisten.

## P4.1 — Dtype dan Numerical Semantics

**Tujuan:** Memastikan representasi dan operasi numerik tidak ambigu.

- [ ] Audit dtype yang ada dan tetapkan supported status per platform/backend.
- [ ] Definisikan exact storage representation dan byte width setiap dtype.
- [ ] Definisikan conversion, rounding mode, saturation/wrap behavior, NaN, Inf, subnormal, signed zero, dan overflow.
- [ ] Tambahkan dtype validation dan explicit cast operations.
- [ ] Definisikan promotion policy untuk operasi campuran dtype atau secara eksplisit menolak mixed dtype.
- [ ] Definisikan accumulation dtype untuk reduction, matmul, convolution, dan loss operations.
- [ ] Tambahkan FP16 dan BF16 hanya dengan encoding/decoding dan numerical tests lengkap.
- [ ] Evaluasi FP8 format satu per satu; jangan membuat satu label FP8 generik tanpa format, scaling, dan conversion semantics.
- [ ] Definisikan quantized integer types beserta scale, zero point, axis, rounding, dan saturation.
- [ ] Tambahkan conversion parity tests terhadap referensi numerik yang terpercaya.

**Acceptance criteria**
- [ ] Dtype matrix menyatakan storage, compute, accumulation, backend, dan operator support.
- [ ] Conversion dan rounding memiliki golden tests.
- [ ] Mixed precision tidak terjadi secara implisit di luar policy.
- [ ] NaN/Inf/overflow/subnormal behavior diuji.
- [ ] Low-precision types hanya berstatus Implemented setelah operasi dan model workflow yang relevan dapat dijalankan.

## P4.2 — Dense Tensor Operations

**Tujuan:** Memperluas operasi dense tensor yang menjadi building blocks ML/DL.

- [ ] Lengkapi unary operations: exp, log, sqrt, rsqrt, abs, negation, reciprocal, clamp, sign, dan fungsi relevan lainnya.
- [ ] Lengkapi binary operations: add, subtract, multiply, divide, maximum, minimum, power, comparison, dan logical operations sesuai dtype.
- [ ] Lengkapi reductions: sum, mean, product, min, max, argmin, argmax, variance, standard deviation, dan log-sum-exp.
- [ ] Implementasikan reduction berdasarkan axis, keep-dimensions, negative axis normalization, dan empty reduction semantics.
- [ ] Lengkapi shape operations: reshape, flatten, squeeze, unsqueeze, expand, broadcast, permute, transpose, concat, stack, split, chunk, dan gather/scatter.
- [ ] Lengkapi indexing: select, narrow, slice, index-select, masked select, dan scatter dengan bounds/duplicate-index semantics.
- [ ] Definisikan in-place variant hanya jika aliasing dan autograd behavior aman.
- [ ] Optimalkan operasi copy/conversion berdasarkan layout dan storage.
- [ ] Tambahkan operation metadata yang dapat dipakai TASK_5 untuk inference dan lowering.

**Acceptance criteria**
- [ ] Setiap operasi memiliki shape/dtype/layout/error tests.
- [ ] Broadcasting dan axis semantics konsisten.
- [ ] Non-contiguous input ditangani atau ditolak secara eksplisit.
- [ ] Operations yang differentiable memiliki gradient tests.
- [ ] Tidak ada silent data truncation atau invalid indexing behavior.

## P4.3 — Broadcasting, Strides, dan Advanced Layouts

**Tujuan:** Menjadikan layout sebagai bagian first-class dari tensor contract.

- [ ] Audit stride computation untuk permute/transpose/slice/narrow/select/broadcast.
- [ ] Implementasikan operasi pada strided input ketika backend menyatakannya supported.
- [ ] Implementasikan materialization ke contiguous layout secara eksplisit.
- [ ] Definisikan channels-first/channels-last atau layout khusus lain hanya untuk operasi/backend yang memakainya.
- [ ] Implementasikan layout compatibility checks pada operator.
- [ ] Tambahkan safe layout conversion dan copy policy.
- [ ] Definisikan alias analysis contract untuk view chains.
- [ ] Uji broadcasted zero-stride tensor pada read, reduction, dan backward.
- [ ] Hindari materialization tersembunyi tanpa diagnostics pada jalur performa kritis.

**Acceptance criteria**
- [ ] Stride/layout metadata cocok dengan hasil address calculation.
- [ ] Strided operation lulus differential tests.
- [ ] Layout conversion tercatat dan dapat diperiksa.
- [ ] Aliasing tetap benar setelah chained views.
- [ ] Unsupported layout menghasilkan error/fallback yang jelas.

## P4.4 — Linear Algebra dan Numerical Algorithms

**Tujuan:** Menyediakan operasi numerik yang dibutuhkan neural networks dan scientific computing.

### Matrix and tensor products
- [ ] Matmul untuk rank-2 dan batched matmul.
- [ ] Batch dimensions dan broadcasting mengikuti kontrak yang terdokumentasi.
- [ ] Dot, vector-matrix, matrix-vector, outer product, tensordot, dan einsum subset.
- [ ] Transpose/conjugate transpose untuk dtype yang didukung.
- [ ] Triangular dan diagonal operations.

### Decompositions and solvers
- [ ] LU factorization dan linear solve.
- [ ] Cholesky factorization dan solve untuk positive-definite matrices.
- [ ] QR decomposition.
- [ ] SVD.
- [ ] Eigenvalue/eigenvector untuk supported matrix classes.
- [ ] Determinant, inverse, norm, condition estimate, dan least squares.
- [ ] Stable softmax dan log-sum-exp.
- [ ] Convolution primitives untuk use cases neural networks.
- [ ] FFT hanya setelah kebutuhan API, normalization, axis, dan backend ditetapkan.

### Numerical quality
- [ ] Definisikan singularity, non-convergence, ill-conditioned matrix, dan invalid input behavior.
- [ ] Gunakan stable algorithms; hindari inverse sebagai pengganti solve.
- [ ] Definisikan precision, accumulation, tolerance, dan deterministic constraints.
- [ ] Sediakan reference datasets dan comparison dengan numerical library yang telah tervalidasi.

**Acceptance criteria**
- [ ] Setiap algorithm memiliki residual/error tests, bukan hanya hasil contoh.
- [ ] Solver dan decomposition diuji pada well-conditioned, ill-conditioned, singular, dan edge-case inputs.
- [ ] Toleransi dinyatakan per dtype dan algorithm.
- [ ] OpenBLAS dapat menjadi accelerated implementation bila tersedia, dengan Pure Go/reference fallback.
- [ ] Operasi yang tidak didukung menolak input secara eksplisit.

## P4.5 — Sparse, Ragged, dan Nested Tensor

**Tujuan:** Menangani data berdimensi besar atau tidak seragam tanpa memaksa semuanya menjadi dense padded tensors.

### Sparse tensors
- [ ] Tentukan scope format awal: COO dan CSR terlebih dahulu.
- [ ] Definisikan invariants indices, shape, dtype, coalescing, duplicate indices, ordering, dan empty rows.
- [ ] Implementasikan construction, validation, conversion, slicing/subset, clone, dan serialization.
- [ ] Implementasikan sparse-dense matmul dan operasi sparse yang dibutuhkan model.
- [ ] Implementasikan dense-to-sparse dan sparse-to-dense dengan explicit memory/cost semantics.
- [ ] Tambahkan sparse autograd hanya untuk operator yang memiliki gradient rule tervalidasi.
- [ ] Evaluasi CSC/BSR setelah COO/CSR benar-benar stabil.

### Ragged/nested tensors
- [ ] Definisikan offsets/lengths representation dan validation.
- [ ] Implementasikan batch of variable-length sequences.
- [ ] Definisikan padding/unpadding dan mask interoperability.
- [ ] Implementasikan supported reductions/indexing dan attention-ready sequence metadata.
- [ ] Tentukan serialization dan collation rules.

**Acceptance criteria**
- [ ] Sparse indices/offsets divalidasi dan tidak dapat out-of-bounds.
- [ ] Sparse-dense operations sesuai reference implementation.
- [ ] Ragged lengths/offsets menjaga data boundaries.
- [ ] Memory usage dibandingkan dengan dense/padded baseline.
- [ ] Format yang belum memiliki operation coverage tidak dinyatakan supported secara umum.

## P4.6 — Autograd untuk Advanced Tensor Operations

**Tujuan:** Menjaga konsistensi gradient untuk operasi tensor yang ditambahkan.

- [ ] Buat registry mapping operation -> forward contract -> VJP/backward rule -> optional JVP.
- [ ] Lengkapi gradient untuk dense elementwise, reductions, broadcasting, reshape, transpose, gather/scatter, concat/stack, matmul, dan linalg subset yang dipilih.
- [ ] Definisikan gradient behavior pada non-differentiable dtypes.
- [ ] Definisikan duplicate-index gradient accumulation untuk gather/scatter.
- [ ] Implementasikan custom operation/autograd extension dengan safe ownership dan validation.
- [ ] Implementasikan gradient checking menggunakan finite differences dan analytic references.
- [ ] Evaluasi higher-order gradients secara terpisah; jangan mengklaim dukungan higher-order jika backward graph tidak dapat dilacak dengan benar.
- [ ] Pertimbangkan gradient checkpointing/recomputation bersama TASK_7 setelah memory/autograd contract stabil.
- [ ] Definisikan behavior untuk in-place mutation, view mutation, detach, no-grad, dan graph retention.
- [ ] Pastikan cancellation/failure tidak meninggalkan partial committed gradients.

**Acceptance criteria**
- [ ] Semua operation yang dinyatakan differentiable lulus gradient checking.
- [ ] Broadcast gradients di-reduce kembali ke input shape.
- [ ] Gradient accumulation pada duplicate indices benar.
- [ ] Invalid backward state menghasilkan error eksplisit.
- [ ] Higher-order gradients tidak diklaim sebelum end-to-end tests tersedia.

## P4.7 — Random Number Generation dan Reproducibility

**Tujuan:** Menyediakan random operations untuk initialization, dropout, sampling, augmentation, dan eksperimen.

- [ ] Definisikan generator interface dan seed/state lifecycle.
- [ ] Sediakan deterministic seed per run dan isolated generator per component.
- [ ] Implementasikan uniform, normal, Bernoulli, integer sampling, permutation, dan sampling primitives sesuai kebutuhan.
- [ ] Definisikan distributions dan parameter validation.
- [ ] Implementasikan random tensor generation per dtype/device yang didukung.
- [ ] Definisikan reproducibility contract lintas goroutine dan backend.
- [ ] Hindari penggunaan global mutable RNG state yang menimbulkan data race.
- [ ] Simpan/restore RNG state pada checkpoint agar training dapat dilanjutkan secara reproducible.
- [ ] Dokumentasikan bahwa bitwise-identical output lintas backend/platform tidak dijamin kecuali secara eksplisit didukung.

**Acceptance criteria**
- [ ] RNG tests mencakup determinism dengan seed, state restore, distribution sanity, dan concurrency.
- [ ] Generator tidak berbagi mutable state tanpa synchronization.
- [ ] Checkpoint restore mereproduksi urutan RNG sesuai kontraknya.
- [ ] Statistical tests memiliki toleransi yang tidak flaky.

## P4.8 — Memory Efficiency dan Storage Integration

**Tujuan:** Mengurangi alokasi dan overhead tensor tanpa mengorbankan lifetime safety.

- [ ] Audit allocator/storage API dan integrasinya dengan tensor constructors.
- [ ] Tambahkan allocation policy yang dapat dikonfigurasi.
- [ ] Evaluasi arena/pool untuk temporary tensors.
- [ ] Tambahkan buffer reuse hanya setelah lifetime dan alias safety terbukti.
- [ ] Minimalkan temporary allocation pada operation chains.
- [ ] Sediakan explicit in-place operations dengan mutation contract.
- [ ] Definisikan pinned/page-locked host memory sebagai capability backend, bukan asumsi universal.
- [ ] Definisikan asynchronous host/device transfer lifecycle ketika backend nyata tersedia.
- [ ] Tambahkan memory usage metrics: allocated, active, reserved, peak, reused, dan released bytes.
- [ ] Pastikan close/cancel/error paths melepaskan storage dengan benar.
- [ ] Stress-test repeated allocation, view creation, Retain/Close, concurrent reads, dan allowed writes.

**Acceptance criteria**
- [ ] Memory metrics konsisten dengan allocation behavior yang terukur.
- [ ] Tidak ada leak, double release, use-after-release, atau race pada tests.
- [ ] Buffer pooling tidak mengubah hasil numerik.
- [ ] In-place APIs tidak merusak autograd graph secara diam-diam.
- [ ] Memory optimization dibandingkan dengan baseline allocation/peak-memory.

## P4.9 — Quantization dan Low-Precision Tensor Semantics

**Tujuan:** Membuat quantized tensor menjadi kontrak numerik yang benar dan interoperable.

- [ ] Definisikan affine quantization: scale, zero point, axis, granularity, signedness, dan rounding.
- [ ] Definisikan per-tensor dan per-channel quantization.
- [ ] Implementasikan quantize/dequantize dan clamp/saturation behavior.
- [ ] Implementasikan quantized tensor metadata dan serialization.
- [ ] Sediakan integer kernel untuk operator yang dipilih setelah numerical parity tersedia.
- [ ] Validasi calibration statistics dan parameter ranges.
- [ ] Integrasikan quantization-aware operations hanya setelah training support direncanakan pada TASK_7.
- [ ] Tetapkan tolerance/error metrics terhadap floating-point baseline.
- [ ] Jangan menggabungkan format INT8/INT4/FP8 tanpa membedakan semantics dan hardware support.

**Acceptance criteria**
- [ ] Quantization metadata dapat divalidasi dan diserialisasi.
- [ ] Quantize/dequantize lulus golden tests.
- [ ] Error metrics tersedia untuk model/tensor reference.
- [ ] Quantized kernel hanya dinyatakan supported untuk operator/backend yang benar-benar diuji.

## P4.10 — Numerical Correctness, Fuzzing, dan Performance

**Tujuan:** Menjadikan correctness dan performa dapat diukur secara berulang.

- [ ] Buat golden tests untuk seluruh operasi inti.
- [ ] Gunakan reference values dari implementasi numerik independen yang sesuai.
- [ ] Tambahkan property-based tests untuk shape, broadcasting, strides, dtype, dan indexing.
- [ ] Tambahkan fuzz tests untuk constructors, binary serialization, indices, offsets, shape arithmetic, dan views.
- [ ] Tambahkan finite-difference gradient tests.
- [ ] Tambahkan adversarial numeric inputs: zero, tiny/large magnitudes, NaN, Inf, subnormal, cancellation, overflow, singularity.
- [ ] Tambahkan cross-backend differential tests.
- [ ] Benchmark latency, throughput, allocations, bytes/op, peak memory, dan scaling.
- [ ] Ukur dense versus sparse untuk workload yang sebanding.
- [ ] Ukur contiguous versus strided dan copy/materialization cost.
- [ ] Pisahkan correctness CI dari benchmark regression signals.
- [ ] Simpan hardware/software configuration dan benchmark artifacts.

**Acceptance criteria**
- [ ] Numeric tolerance didokumentasikan per dtype/operator.
- [ ] Fuzz/property tests berjalan pada CI dengan seed/reproducer yang dapat disimpan.
- [ ] Differential tests membuktikan reference parity.
- [ ] Benchmark dapat direproduksi dan tidak menutupi allocation/staging costs.
- [ ] Performance claims selalu menyertakan baseline, workload, dan environment.

## P4.11 — API, Interoperability, dan Documentation

**Tujuan:** Menjaga tensor API mudah digunakan oleh framework, compiler, dan ecosystem.

- [ ] Tetapkan naming convention dan error semantics yang konsisten.
- [ ] Definisikan tensor construction, conversion, indexing, operation, and lifecycle APIs.
- [ ] Sediakan examples untuk dense, strided, sparse, low-precision, linalg, dan autograd workflows.
- [ ] Definisikan serialization compatibility untuk dtype dan tensor layout.
- [ ] Integrasikan metadata yang dibutuhkan TASK_5 tanpa membuat tensor package bergantung pada compiler.
- [ ] Integrasikan supported operations ke registry/documentation.
- [ ] Perbarui API docs, numerical semantics, compatibility matrix, dan known limitations.
- [ ] Dokumentasikan backend/platform support.
- [ ] Tambahkan migration notes untuk perubahan API dan semantics.
- [ ] Pastikan contoh dapat dijalankan pada clean environment.

**Acceptance criteria**
- [ ] API dan docs konsisten dengan implementasi.
- [ ] Tidak ada cyclic dependency antara tensor, compute, autograd, dan compiler.
- [ ] Examples yang dinyatakan supported lulus di CI.
- [ ] Compatibility matrix mencantumkan dtype, operation, layout, backend, dan gradient support.

---

## 5. Dependency dengan TASK Berikutnya

| Task | Ketergantungan dari TASK_4 |
|---|---|
| TASK_5 — Advanced Compiler & Kernel Engineering | Memakai operation schema, dtype/shape/layout semantics, alias contract, dan reference operations |
| TASK_6 — Transformer, LLM & Multimodal Engine | Memerlukan batched tensor ops, matmul, reductions, low precision, attention primitives, dan autograd |
| TASK_7 — Advanced Training & Distributed Learning | Memerlukan gradient correctness, RNG/state, checkpoint-compatible tensor, mixed precision, dan distributed-safe ownership |
| TASK_8 — Data Engine & Dataset Infrastructure | Memerlukan tensor constructors, batch/collation, ragged/nested sequence representation, dan serialization |
| TASK_9 — Production Inference & Deployment | Memerlukan stable tensor serialization, quantized tensor contracts, memory lifecycle, dan runtime-safe access |
| TASK_10 — Developer Ecosystem & Model Hub | Memerlukan public API, extension contract, stable tensor metadata, dan model serialization |
| TASK_11 — PyTorch Compatibility & Migration | Memerlukan operation semantics, dtype conversion, broadcasting, layout, autograd, dan compatibility tests |
| TASK_12 — Competitive Benchmark & Performance Validation | Memerlukan reference correctness, representative operators, benchmark harness, dan numerical tolerances |
| TASK_13 — Production Hardening, Governance & Release | Memerlukan stable API, compatibility matrix, error contract, test suites, dan release documentation |

TASK_4 tidak perlu menunggu semua task lain. Selesaikan kontrak tensor dan numerical behavior lebih dahulu, lalu task lanjutan dapat berkembang secara paralel pada boundary yang sudah stabil.

---

## 6. Definition of Done

Sebuah operasi atau subsistem hanya boleh diberi status **Implemented** jika:

- [ ] API dan semantic contract didefinisikan.
- [ ] Kode produksi tersedia dan terintegrasi.
- [ ] Unit, negative, edge-case, dan integration tests lulus.
- [ ] Output numerik dibandingkan dengan reference yang sesuai.
- [ ] Shape, dtype, layout, indexing, overflow, dan error behavior diuji.
- [ ] Gradient rules diuji jika operasi dinyatakan differentiable.
- [ ] Ownership, aliasing, memory lifetime, cancellation, dan concurrency aman sesuai kebutuhan.
- [ ] Fuzz/property/race tests dijalankan untuk jalur yang relevan.
- [ ] Benchmark tersedia untuk klaim performa.
- [ ] Dokumentasi dan compatibility matrix diperbarui.

Status **Verified** hanya diberikan setelah bukti CI, numerical parity, serta benchmark yang relevan direview.

## 7. Target Status Akhir

| Area | Target | Evidence wajib |
|---|---|---|
| Tensor semantics | Stable and explicit | Ownership, aliasing, shape/stride tests |
| Dtype/numerics | Defined precision and conversion | Golden and edge-case tests |
| Dense operations | Broad declared operator coverage | Operation matrix and parity tests |
| Advanced layouts | Safe strided/view behavior | Layout, alias, materialization tests |
| Linear algebra | Validated numerical algorithms | Residual and reference comparisons |
| Sparse tensors | COO/CSR initial production support | Sparse parity and memory benchmarks |
| Ragged/nested | Variable-length sequence support | Offset, masking, collation tests |
| Autograd | Correct gradients for declared ops | Finite-difference and analytic checks |
| RNG | Reproducible generator lifecycle | Seed/state/concurrency tests |
| Memory efficiency | Safe reuse and bounded allocations | Leak/race/peak-memory evidence |
| Quantization | Explicit numerical contracts | Quantization error and parity report |
| API/interoperability | Stable reusable contracts | Compatibility matrix and examples |

## 8. Progress Tracking

Gunakan status berikut:

- **Planned:** belum dikerjakan.
- **In Progress:** sedang dikerjakan; acceptance criteria belum lengkap.
- **Blocked:** menunggu dependency, keputusan desain, atau environment.
- **Implemented:** kode dan seluruh acceptance criteria terkait terpenuhi.
- **Verified:** evidence teknis telah direview.

| Phase | Status | Evidence / PR |
|---|---|---|
| P4.0 — Tensor Semantics & Ownership | Planned | — |
| P4.1 — Dtype & Numerical Semantics | Planned | — |
| P4.2 — Dense Tensor Operations | Planned | — |
| P4.3 — Broadcasting & Layouts | Planned | — |
| P4.4 — Linear Algebra | Planned | — |
| P4.5 — Sparse/Ragged/Nested | Planned | — |
| P4.6 — Advanced Autograd | Planned | — |
| P4.7 — RNG & Reproducibility | Planned | — |
| P4.8 — Memory Efficiency | Planned | — |
| P4.9 — Quantization Semantics | Planned | — |
| P4.10 — Correctness & Performance | Planned | — |
| P4.11 — API & Documentation | Planned | — |

---

## 9. Non-Goals dan Guardrails

- TASK_4 tidak mengambil alih graph optimization, kernel lowering, fusion engine, execution planner, atau autotuning; itu berada di TASK_5.
- TASK_4 tidak mengklaim semua dtype dapat dieksekusi pada setiap backend.
- TASK_4 tidak mengklaim sparse/ragged/dynamic support hanya dari struktur data atau constructor.
- TASK_4 tidak mengklaim higher-order autograd tanpa forward/backward graph tracking yang benar.
- TASK_4 tidak menganggap OpenBLAS atau accelerator tersedia pada setiap installation.
- TASK_4 tidak mengubah `main` secara langsung. Implementasi dilakukan pada `adhitiad_gpt` dan direview sebelum sinkronisasi.

**Catatan akhir:** Keberhasilan TASK_4 diukur dari tensor semantics dan numerical correctness yang dapat diandalkan oleh seluruh subsistem GoTorch. Jumlah operator bukan ukuran utama apabila ketepatan hasil, memory safety, dan interoperability belum terbukti.
