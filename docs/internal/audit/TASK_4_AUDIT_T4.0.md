# TASK 4 — T4.0 Source and API Audit

> **Tanggal audit:** 2026-12-04
> **Branch kerja:** `main` (read-only audit; tidak ada commit/push)
> **Baseline repo:** GoTorch v1.1.3 (`go.mod`: `go 1.27.4`)
> **Cakupan T4.0:** audit source-based untuk paket terkait, matriks operasi, klasifikasi dukungan, baseline test/race/alloc/bench, dan identifikasi overlap API.
> **Batas:** dokumen ini adalah artefak audit internal. Dokumen publik di `docs/public/` tidak diubah karena audit ini tidak mengubah perilaku shipped.

## 1. Sumber yang diaudit

### Dokumen kanonik/publik

| Dokumen | Peran |
| --- | --- |
| `AGENTS.md` | Kontrak repo dan protokol eksekusi task |
| `docs/internal/planning/TASK.md` | Checklist kanonik fase P0–P17 |
| `docs/internal/planning/TASK_4.md` | Workstream TASK_4/T4.0–T4.10 |
| `docs/public/api/TENSOR_API.md` | Kontrak publik Tensor |
| `docs/public/api/AUTOGRAD_API.md` | Kontrak publik autograd |
| `docs/public/api/COMPUTE_OPS.md` | Matriks operasi compute publik |
| `docs/public/guides/CORE_CONTRACTS.md` | Kontrak inti |
| `docs/public/guides/CPU_COMPUTE.md` | Kontrak CPU compute |

### Paket source yang diaudit (T4.0)

| Paket | File source utama | File test/bench utama | Temuan ringkas |
| --- | --- | --- | --- |
| `src/tensor` | `tensor.go`, `metadata.go`, `views.go`, `copy.go`, `data.go`, `logical.go`, `metadata_ops.go`, `serialization.go`, `access.go` | `tensor_test.go`, `views_test.go`, `metadata_ops_test.go`, `serialization_test.go`, `tensor_bench_test.go`, `tensor_property_test.go`, fuzz/lifecycle tests | Tensor owning handle + view/metadata/copy/serialization matang; arithmetic tensor methods tidak diekspos di Tensor API. |
| `src/dtype` | `dtype.go` | `dtype_test.go` | DType identifiers lengkap sampai complex128; dukungan compute/numerik nyata jauh lebih sempit. |
| `src/shape` | `shape.go` | `shape_test.go`, `fuzz_test.go` | Shape immutable, checked Numel/overflow, scalar/rank-0 semantics. |
| `src/storage` | `storage.go`, `heap.go`, `mmap_*.go` | `storage_test.go`, `heap_test.go`, `mmap_test.go` | Kontrak Storage/Allocator/ValidateRange jelas; heap allocator Pure Go tersedia. |
| `src/memory` | `arena.go`, `pool.go`, `workspace.go`, `errors.go` | `arena_test.go`, `pool_test.go`, `workspace_test.go`, `stress_test.go`, `memory_bench_test.go` | Arena/pool/workspace ada; perlu audit lifecycle/alias lebih dalam untuk T4.8. |
| `src/compute` | `backend.go`, `registry.go`, `cpu_reference.go`, `cpu_registry.go`, `coverage.go`, `simd_backend*.go`, `blas_backend*.go`, `tolerance.go` | `backend_test.go`, `cpu_reference_test.go`, `coverage_test.go`, `compute_benchmark_test.go`, dispatch/blas/simd tests | Dispatch kontrak eksplisit; reference CPU float32/float64 contiguous output; SIMD/BLAS opt-in terbatas. |
| `src/autograd` | `tape.go`, `backward.go`, `rules.go`, `ops.go`, `math.go`, `broadcast.go`, `gradcheck.go`, `checkpoint.go`, `forward.go` | `autograd_test.go`, `broadcast_reduction_test.go`, `gradcheck_ops_test.go`, lifecycle/failure injection tests | Reverse-mode tape, custom op, gradcheck, checkpoint/recompute ada; coverage operasi terbatas dan dtype float32/float64. |
| `src/quantization` | `quant.go`, `int8.go`, `int4.go`, `nf4.go`, `fp4.go`, `fp16.go`, `double_quant.go`, `kernels.go`, `mixed_precision.go`, `optim8.go`, `qlora.go`, `calibration.go` | `*_test.go`, `fuzz_test.go`, `stability_test.go`, `benchmark_test.go` | Banyak format/container quantization ada; dukungan kernel/kontrak numerik harus diverifikasi per format/operasi, bukan diasumsikan umum. |
| `src/nn` (relevan numerik) | `ops.go`, `functional*.go`, `*_ops.go`, `module.go`, `layers.go`, `loss.go`, `conv.go`, `norm.go` | `nn_test.go`, `ops_test.go`, `ops_extra_test.go`, `gradcheck_f32_test.go`, race/error-path tests | NN memiliki operasi diferensial sendiri di atas autograd/tensor; ada overlap nama/semantik dengan compute/autograd. |

## 2. Baseline verifikasi (T4.0)

Perintah dijalankan dari root repo `E:\code\gotorch` pada Windows AMD64.

| Perintah | Hasil | Catatan |
| --- | --- | --- |
| `go test ./src/tensor ./src/dtype ./src/shape ./src/storage ./src/memory ./src/compute ./src/autograd ./src/quantization ./src/nn` | **PASS** | Semua paket target lulus (`ok`, ~0.5s–1.2s per paket). |
| `go test -race ./src/tensor ./src/storage ./src/memory ./src/shape ./src/dtype` | **NOT RUN (env limitation)** | Gagal sebelum test: `go: -race requires cgo; enable cgo by setting CGO_ENABLED=1`. CI race tetap menjadi sumber Linux race sesuai AGENTS. |
| `go test "-run=^$" "-bench=." "-benchmem" "-benchtime=100ms" ./src/tensor` | **PASS** | Benchmark tensor allocation/view/indexing/copy tercatat. |
| `go test "-run=^$" "-bench=." "-benchmem" "-benchtime=100ms" ./src/compute` | **PASS** | Benchmark elementwise/matmul/reduction/worker scaling/model-level tercatat; CPU features terlapor `avx2:true`, `asimd:false`, `cgo=0`. |
| `go test "-run=^$" "-bench=." "-benchmem" "-benchtime=100ms" ./src/quantization` | **PASS** | Benchmark quantize/dequantize/matmul quantized tercatat. |

### Ringkasan baseline benchmark

| Paket/benchmark | Hasil kunci (Windows AMD64, go1.27.4, Ryzen 5 5600G, gomaxprocs=12, cgo=0) |
| --- | --- |
| `tensor/BenchmarkTensorAllocation-12` | 20375 ns/op, 65892 B/op, 11 allocs/op |
| `tensor/BenchmarkTensorViewCreation-12` | 13895 ns/op, 352 B/op, 13 allocs/op |
| `tensor/BenchmarkTensorIndexing-12` | 12440 ns/op, 112 B/op, 7 allocs/op |
| `tensor/BenchmarkTensorCopy-12` | 38077 ns/op, 131674 B/op, 24 allocs/op |
| `compute/BenchmarkCPUElementwise/.../add/float32/contiguous/n=65536` | 8756329 ns/op, 89.81 MB/s, 496 B/op, 18 allocs/op |
| `compute/BenchmarkCPUMatMulReference/float32/contiguous/n=64` | 9823283 ns/op, 53.37 MFLOP/s, 164928 B/op, 12310 allocs/op |
| `compute/BenchmarkCPUReduction/sum/float32/n=1048576` | 40358933 ns/op, 103.93 MB/s, 64 B/op, 7 allocs/op |
| `compute/BenchmarkCPUWorkerScaling/elementwise-add/.../workers=1` | 7665153 ns/op, 3219456 peak-heap-bytes |
| `quantization/BenchmarkQuantizeInt8PerTensor-12` | 162302 ns/op, 246.45 MB/s, 164352 B/op, 29 allocs/op |
| `quantization/BenchmarkQuantizedMatMul-12` | 447186 ns/op, 27.48 MB/s, 92969 B/op, 43 allocs/op |

> Catatan: angka benchmark ini adalah baseline lokal Windows AMD64 single-run short (`benchtime=100ms`/`1x` behavior from quoted command) dan bukan klaim performa lintas platform.

## 3. Matriks operasi awal (source-based)

Status di bawah ini menggabungkan deklarasi coverage/kontrak dan bukti kode/test yang diaudit. "Supported" berarti ada implementasi/kontrak yang dapat diverifikasi di source; bukan klaim performa optimal atau dukungan semua dtype/layout/backend.

### 3.1 Compute CPU (`src/compute`)

| Operasi | DType | Layout input | Output | Backend reference | SIMD | OpenBLAS | Autograd langsung | Bukti source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `add` | float32/float64 | strided input didukung reference; output contiguous | contiguous, same shape | Reference | Experimental contiguous add/sub/mul only | Unsupported | `autograd.Tape.Add` (equal-shape, float32/float64) | `cpu_reference.go`, `coverage.go`, `autograd/ops.go` |
| `sub` | float32/float64 | strided input reference | contiguous same shape | Reference | Unsupported by default coverage | Unsupported | `Tape.Sub` | `cpu_reference.go`, `coverage.go`, `autograd/ops.go` |
| `mul` | float32/float64 | strided input reference | contiguous same shape | Reference | Experimental contiguous | Unsupported | `Tape.Mul` | `cpu_reference.go`, `coverage.go`, `autograd/ops.go` |
| `div` | float32/float64 | strided input reference | contiguous same shape | Reference | Unsupported | Unsupported | `Tape.Div` | `cpu_reference.go`, `coverage.go`, `autograd/ops.go` |
| `neg` | float32/float64 | strided input reference | contiguous same shape | Reference | Unsupported | Unsupported | `Tape.Neg` | `cpu_reference.go`, `coverage.go`, `autograd/ops.go` |
| `exp` | float32/float64 | strided input reference | contiguous same shape | Reference | Unsupported | Unsupported | `Tape.Exp` | `cpu_reference.go`, `coverage.go`, `autograd/ops.go` |
| `log` | float32/float64 | strided input reference | contiguous same shape | Reference | Unsupported | Unsupported | `Tape.Log` (>0) | `cpu_reference.go`, `coverage.go`, `autograd/ops.go` |
| `relu` | float32/float64 | strided input reference | contiguous same shape | Reference | Unsupported | Unsupported | Tidak ada op `relu` di `autograd/ops.go`; NN punya `nn.relu` | `cpu_reference.go`, `coverage.go`, `nn/ops.go` |
| `sum` | float32/float64 | strided input reference | rank-0 scalar contiguous | Reference | Unsupported | Unsupported | `Tape.Sum` (all-elements scalar) | `cpu_reference.go`, `coverage.go`, `autograd/ops.go` |
| `mean` | float32/float64 | strided input reference | rank-0 scalar contiguous | Reference | Unsupported | Unsupported | `Tape.Mean` | `cpu_reference.go`, `coverage.go`, `autograd/ops.go` |
| `matmul` | float32/float64 | rank-2; strided input reference | contiguous rank-2 | Reference | Unsupported | Experimental contiguous rank-2 SGEMM/DGEMM (`gotorch_blas`) | `Tape.MatMul` | `cpu_reference.go`, `coverage.go`, `autograd/ops.go`, `blas_backend_*.go` |

**Temuan compute penting:**
- `DefaultCPUCoverage()` mendeklarasikan reference untuk 11 op float32/float64 contiguous; SIMD hanya add/sub/mul contiguous float32/float64 experimental; OpenBLAS hanya matmul contiguous float32/float64 experimental (`src/compute/coverage.go`).
- Reference backend menerima input strided untuk beberapa jalur elementwise/reduction/matmul (membaca via strides), tetapi output harus contiguous dan spec layout contiguous; kontrak ini harus dijelaskan eksplisit di matriks final T4.3/T4.10.
- Tidak ada deklarasi dukungan integer/bool/complex/float16/bfloat16 pada operasi compute reference yang diaudit.

### 3.2 Autograd (`src/autograd`)

| Operasi | Tipe input | Forward | Backward | JVP/Forward mode | Checkpoint/recompute | Catatan |
| --- | --- | --- | --- | --- | --- | --- |
| `add` | 2 tensor, equal shape/dtype, float32/float64 differentiable | Ya | Ya, gradient reduction ke input | Ada (`addForward`) | `addRecompute` | Broadcast belum jadi kontrak umum; komentar menyebut intentional deferral. |
| `sub` | 2 tensor equal shape/dtype | Ya | Ya | Ada | Ada | Sama batasannya dengan add. |
| `mul` | 2 tensor equal shape/dtype | Ya | Ya | Ada | Ada | - |
| `div` | 2 tensor equal shape/dtype, zero denom error | Ya | Ya | Ada | Ada | Perlu audit perilaku NaN/Inf/domain. |
| `neg` | 1 tensor | Ya | Ya | Ada | Ada | - |
| `exp` | 1 tensor | Ya | Ya | Ada | Ada | - |
| `log` | 1 tensor, nilai > 0 | Ya | Ya | Ada | Ada | Domain error eksplisit untuk <=0. |
| `sum` | 1 tensor, all-elements to scalar | Ya | Ya | Ada | Ada | Axis-aware sum belum terlihat di API ini. |
| `mean` | 1 tensor, all-elements to scalar | Ya | Ya | Ada | Ada | - |
| `matmul` | 2 tensor, rank-2 float32/float64 | Ya | Ya | Ada | Ada | Batched/broadcast matmul belum diklaim. |

**Temuan autograd penting:**
- `Tape` menyimpan snapshot deep-copy untuk nilai node/gradien; backward mengunci tape, memakai map gradien sementara, staging, lalu commit (`tape.go`, `backward.go`).
- `requiresGrad` hanya untuk float32/float64; dtype lain ditolak saat leaf/operasi diferensial (`tape.go`).
- Checkpointing/recompute ada di node (`checkpointed`, `recompute`) dan backward dapat memanggil `node.recompute`.
- Gradcheck/finite difference tersedia (`gradcheck.go`, `gradcheck_ops_test.go`), tetapi registry dukungan per operasi/dtype belum dipublikasikan sebagai matriks T4.6.

### 3.3 Tensor/metadata/storage/memory

| Area | Status audit awal | Bukti | Gap awal |
| --- | --- | --- | --- |
| Ownership/lifecycle Tensor | Supported baseline | `tensor/tensor.go`: noCopy, RWMutex, Retain/Close idempotent, Valid, zero value closed semantics | Perlu audit overlapping-write policy lintas handle/view untuk T4.1. |
| Metadata/strides/layout | Supported baseline | `tensor/metadata.go`: contiguous/strided, RequiredBytes checked overflow, layout validation | Perlu matriks alias/mutation eksplisit untuk semua view ops. |
| Views | Supported baseline | `tensor/views.go`: Slice/Narrow/Select/Reshape view path; checks bounds/overflow | Perlu tes chained views, zero-size, overlapping write semantics. |
| Serialization | Ada | `tensor/serialization.go`, tests/fuzz | Perlu audit format/version/limits untuk T4.10/security. |
| Storage contracts | Supported baseline | `storage/storage.go`: Storage/Allocator/ValidateRange | mmap/heap behavior perlu matrix per platform. |
| Memory arena/pool/workspace | Ada | `memory/*.go` | Perlu profiling alokasi/bytes-op dan batas lifetime T4.8. |

### 3.4 Quantization (`src/quantization`)

| Kategori | Status audit awal | Bukti | Catatan |
| --- | --- | --- | --- |
| Format/container | Partial/ada | file `int8.go`, `int4.go`, `nf4.go`, `fp4.go`, `fp16.go`, `double_quant.go`, `mixed_precision.go`, `optim8.go`, `qlora.go` | Keberadaan file bukan bukti coverage kernel/ training end-to-end. |
| Kontrak numerik | Perlu audit mendalam | tests per format, `quant_test.go`, `stability_test.go` | T4.9 harus memisahkan metadata, packing, dequant, quantized matmul, error bounds. |
| Baseline bench | Ada | `benchmark_test.go`; hasil benchmark lokal tercatat | Perlu workload/hardware matrix lebih luas sebelum klaim performa. |

## 4. Klasifikasi dukungan awal

| Status | Arti audit ini | Contoh |
| --- | --- | --- |
| **Supported baseline** | Ada implementasi + tes paket lulus + kontrak cukup jelas untuk area tersebut | Tensor ownership/metadata/views dasar; shape/dtype/storage contracts; compute reference float32/float64 untuk op terdaftar; autograd tape/backward untuk op terdaftar. |
| **Experimental/opt-in** | Ada jalur, tetapi dibatasi build tag/runtime/coverage sempit | SIMD contiguous add/sub/mul float32/float64; OpenBLAS contiguous rank-2 matmul float32/float64. |
| **Partial** | Ada sebagian fitur/format, belum memenuhi matriks semantik TASK_4 | Autograd coverage luas belum ada; dtype compute sempit; quantization formats banyak tapi kontrak numerik/per-op coverage belum lengkap; NN ops overlap dengan compute/autograd. |
| **Reference-only** | Hanya jalur referensi/kontrak, bukan optimasi/akselerasi umum | Pure Go reference kernels sebagai oracle; beberapa jalur numerical mungkin belum punya optimized backend. |
| **Missing/declared gap** | Belum ada atau belum boleh diklaim | Axis-aware reductions umum, broadcast umum, gather/scatter matang, sparse COO/CSR operasi, linalg solve/factorization lengkap, RNG state contract TASK_4.7, FP16/BF16 compute umum. |

## 5. Overlap API dan batas kepemilikan (temuan awal)

| Area | Observasi source-based | Risiko | Arah audit lanjutan |
| --- | --- | --- | --- |
| `tensor` vs `compute` | Tensor tidak mengekspos arithmetic umum; compute memiliki kernel dispatch/op registry. | Duplikasi API masa depan jika Tensor menambah method arithmetic tanpa kontrak dispatch/autograd. | T4.3 harus tetapkan boundary: Tensor value/metadata vs compute ops. |
| `compute` vs `autograd` | Compute punya `OpAdd..OpMatMul`; autograd punya Tape ops dengan nama sama/subset tetapi semantik equal-shape float32/float64. | Drift semantik (broadcast, dtype, layout, error). | Buat registry operasi bersama/traceability matrix T4.3/T4.6. |
| `autograd` vs `nn` | NN mendaftarkan operasi `nn.*` sendiri (`nn.relu`, `nn.matmul`, `nn.linear`, loss, conv, norm, attention) di atas autograd. | Duplikasi backward rules, konversi dtype/data berulang, perilaku numerik tidak konsisten. | Inventaris overlap `nn.relu` vs compute `relu`, `nn.matmul` vs autograd/compute matmul. |
| `dtype` vs compute/autograd/quantization | `dtype.DType` mendefinisikan banyak tipe; compute/autograd efektif float32/float64. | Klaim dukungan dtype terlalu luas. | T4.2 wajib publikasikan matriks dukungan nyata. |
| `memory` vs `tensor/storage` | Tensor memakai `storage.Storage`; memory menyediakan arena/pool/workspace terpisah. | Reuse buffer dapat melanggar ownership jika dipakai tanpa kontrak jelas. | T4.8 audit lifetime/alias/reuse. |
| `quantization` vs `compute/nn/training` | Quantization punya format/kernels/optim8/qlora; TASK_4 hanya owns tensor-level numerical contract. | Scope creep ke training/runtime integration. | Pertahankan batas TASK_4 vs TASK_6/TASK_7. |

## 6. Gap awal terhadap checklist T4.0

| Checklist T4.0 | Status audit | Bukti | Tindakan lanjut |
| --- | --- | --- | --- |
| Audit `src/tensor,dtype,shape,storage,memory,compute,autograd,quantization` dan `nn` relevan | **Done (audit awal source-based)** | Tabel paket, pembacaan file source/test, baseline test | Perdalam nn sub-ops dan file coverage besar saat T4.3/T4.6. |
| Buat operation matrix: inputs, outputs, shapes, dtypes, layout, aliasing, errors, determinism, backend coverage, gradient support | **Done (awal)** | Bagian 3 matriks compute/autograd/tensor/quantization | Perlu versi lengkap per-op di artefak matrix terpisah/lanjutan T4.3. |
| Pisahkan supported/experimental/reference-only/partial/missing | **Done** | Bagian 4 | Revisi saat bukti baru ditemukan. |
| Catat baseline correctness tests, race tests, allocation counts, benchmark outputs | **Done dengan keterbatasan env** | Bagian 2; race Windows CGO limitation dicatat | Jalankan race di Linux CI/native Linux bila diperlukan bukti lokal. |
| Identifikasi overlapping APIs antara tensor, compute, autograd, linalg, nn | **Done (awal)** | Bagian 5 | Tambah inventaris simbol/API konkret saat perubahan T4.1+. |

## 7. Rekomendasi eksekusi berikutnya (di luar T4.0)

1. **T4.1:** buat matriks alias/mutation untuk semua view ops tensor dan uji overlapping-write semantics.
2. **T4.2:** publikasikan dtype support matrix nyata (storage-only vs compute vs autograd vs quantized).
3. **T4.3:** normalisasi registry operasi compute/autograd/nn; definisikan perilaku strided output/materialization.
4. **T4.6:** buat registry VJP/JVP per operasi dan tambah gradient parity checks untuk operasi yang diklaim.
5. **T4.9:** pisahkan kontrak metadata/packing/kernel/error-bound per format quantization.

## 8. Batasan audit

- Audit ini source-based dan tidak menyimpulkan implementasi dari interface saja; namun beberapa area (quantization luas, nn ops banyak, linalg penuh) baru diaudit pada tingkat permukaan/file utama.
- Race test tidak dijalankan lokal karena lingkungan Windows tanpa CGO untuk `-race`; hasil race Linux tetap bergantung pada CI.
- Benchmark adalah baseline lokal short-run; tidak dipakai sebagai klaim performa produksi lintas platform.
- Tidak ada perubahan kode perilaku runtime; tidak ada checkbox TASK_4 yang ditandai selesai sebelum artefak audit ini ditinjau terhadap acceptance criteria T4.0.