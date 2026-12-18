# TASK 4 — Advanced Tensor & Numerical Computing

> **Status:** Planned
> **Target branch:** `main`
> **Stable module baseline:** GoTorch v0.2.7 (latest supported release recorded by TASK_25/TASK_26 as of 2026-12-10).
> **Development marker:** root VERSION is 1.0.1-dev; it is not a published supported release.
> **Proposed release checkpoint:** v1.1.0; see [RELEASE_CHECKPOINTS.md](RELEASE_CHECKPOINTS.md).
> **Related published contracts:** `docs/public/api/TENSOR_API.md`, `AUTOGRAD_API.md`, `COMPUTE_OPS.md`, `docs/public/guides/CORE_CONTRACTS.md`, `CPU_COMPUTE.md`
> **Related phase areas:** Tensor, autograd, CPU compute, scheduler/memory, quantization.

## 1. Objective

Advance the current ownership-aware tensor and numerical foundation into a broader, reliable numerical-computing engine for machine learning, deep learning, and scientific workloads.

TASK_4 owns tensor semantics, numerical behavior, operation coverage, linear algebra, sparse/ragged representations, and operation-level autograd contracts. Compiler graph optimization and kernel lowering belong to TASK_5. Transformer-specific model composition belongs to TASK_6.

The goal is not to add a large API surface without guarantees. Every operation must have an explicit contract, a correctness reference, and a verified implementation on the backends it claims to support.

## 2. Main-branch baseline and boundaries

The current main branch already documents and implements a meaningful foundation:

- Owning tensors with explicit storage handles, checked shape/stride/offset calculations, views, copy/materialization, and versioned binary snapshots.
- Dtype and shape contracts, including scalar and zero-sized tensor semantics.
- Pure Go CPU reference kernels for a bounded operation set; SIMD remains experimental and limited to contiguous float32/float64 add, subtract, and multiply under the Go SIMD experiment.
- OpenBLAS is opt-in through `gotorch_blas` and currently maps contiguous rank-2 float32/float64 matmul to CBLAS SGEMM/DGEMM. It does not imply LAPACK coverage.
- Autograd provides reverse-mode Tape, gradient accumulation, JVP support, custom operation hooks, finite-difference gradient checking, and documented float32/float64 behavior.
- Float16/BFloat16 interchange preserves serialized bits; this does not mean general low-precision compute is implemented.
- Neural-network and compute packages own operations; the Tensor API is not assumed to expose every arithmetic operation as a Tensor method.

The detailed published contracts and compatibility matrices take precedence over a package name or an old planning document. Do not recreate existing constructors, views, samplers, kernels, or gradient primitives unless the audit proves a missing or incorrect behavior.

## 3. Engineering principles

1. **Numerical semantics first:** document precision, accumulation dtype, overflow, rounding, NaN/Inf, subnormal, determinism, and error behavior.
2. **Reference implementation:** Pure Go remains the correctness oracle. Every optimized backend must pass differential tests.
3. **Explicit support:** maintain a matrix by operation, dtype, layout, backend, architecture, and gradient rule.
4. **Ownership:** views, aliases, Retain/Close, temporary buffers, and asynchronous use must have defined lifetimes.
5. **No silent coercion:** mixed dtype, layout conversion, quantization, and lossy casts require explicit policy or explicit APIs.
6. **No premature breadth:** implement an operator only when its forward semantics, backward semantics where relevant, tests, and documentation are complete.
7. **Main-branch authority:** preserve the current Go module, public API stability policy, Pure Go core, and Windows AMD64 + Linux AMD64 primary targets.

## 4. Work breakdown

### T4.0 — Source and API audit

- [x] Audit `src/tensor`, `dtype`, `shape`, `storage`, `memory`, `compute`, `autograd`, `quantization`, and relevant `nn` operations on `main`. Evidence: [`TASK_4_AUDIT_T4.0.md`](TASK_4_AUDIT_T4.0.md).
- [x] Create an operation matrix: inputs, outputs, shapes, dtypes, layout, aliasing, errors, determinism, backend coverage, and gradient support. Evidence: [`TASK_4_AUDIT_T4.0.md`](TASK_4_AUDIT_T4.0.md), sections 3.1–3.4.
- [x] Separate supported, experimental, reference-only, partial, and missing behavior. Evidence: [`TASK_4_AUDIT_T4.0.md`](TASK_4_AUDIT_T4.0.md), section 4.
- [x] Record baseline correctness tests, race tests, allocation counts, and benchmark outputs. Evidence: [`TASK_4_AUDIT_T4.0.md`](TASK_4_AUDIT_T4.0.md), section 2; race lokal Windows diblokir `-race requires cgo`, keterbatasan env dicatat.
- [x] Identify overlapping APIs between tensor, compute, autograd, linalg, and nn before adding new public methods. Evidence: [`TASK_4_AUDIT_T4.0.md`](TASK_4_AUDIT_T4.0.md), section 5.

**Acceptance:** audit is source-based, references exact files/tests, and does not infer implementation from interfaces alone.

### T4.1 — Tensor metadata, view, and ownership completeness

- [x] Verify checked arithmetic for rank, numel, byte size, strides, offsets, and allocation lengths. Evidence: `src/tensor/metadata.go`, `metadata_ops.go`, `views.go`, `logical.go`, `data.go`, `src/shape/shape.go`, `src/storage/storage.go`; tes `src/tensor/t4_1_audit_test.go` (`TestT4_1CheckedArithmeticOverflow`).
- [x] Verify view semantics for Slice, Narrow, Select, Reshape, Transpose, BroadcastTo, Copy, and Contiguous. Evidence: `src/tensor/views.go`, `copy.go`, `metadata_ops.go`; tes `views_test.go`, `layout_edge_test.go`, `p1_audit_test.go`, `t4_1_audit_test.go`.
- [x] Define mutation and alias guarantees for overlapping and zero-stride views. Evidence: `metadata_ops.go` (`hasOverlappingElements`), `logical.go` (`ErrOverlappingWrite` untuk bulk write overlap), `views.go`/`access.go` (Set indeks eksplisit tetap terdefinisi); tes `views_test.go`, `layout_edge_test.go`, `p1_audit_test.go`, `t4_1_audit_test.go`.
- [x] Ensure every view owns an independently releasable storage handle and cannot outlive its backing allocation. Evidence: `views.go` (`viewLocked` retain handle independen), tes `views_test.go`, `tensor_test.go`, `t4_1_audit_test.go`.
- [x] Add tests for chained views, empty dimensions, scalars, zero values, closed tensors, and invalid receivers. Evidence: `src/tensor/t4_1_audit_test.go`, `tensor_test.go`, `p1_audit_test.go`, `layout_edge_test.go`.
- [x] Add safe metadata inspection and deterministic diagnostics without exposing mutable backing storage. Evidence: `src/tensor/tensor.go` (`String()`), tes `TestT4_1StringDeterministic`.

**Acceptance:** no overflow, use-after-release, double release, or ambiguous overlapping-write behavior in supported paths.

### T4.2 — Dtype and numerical policy

- [x] Publish the authoritative dtype matrix: storage representation, compute support, accumulation dtype, conversion support, backend support, and gradient support. Evidence: [`TASK_4_DTYPE_MATRIX.md`](TASK_4_DTYPE_MATRIX.md).
- [x] Define conversion and rounding semantics for every supported dtype pair. Evidence: `TASK_4_DTYPE_MATRIX.md` section 2; `src/tensor/cast.go` GoDoc/implementasi.
- [x] Define handling of NaN, Inf, signed zero, subnormal, underflow, overflow, and division by zero per operation. Evidence: `TASK_4_DTYPE_MATRIX.md` section 3 (compute/autograd behavior, termasuk drift div/log yang tercatat); `src/tensor/cast_test.go` golden edge cases.
- [x] Add explicit cast/conversion operations with documented lossy behavior. Evidence: `src/tensor/cast.go`, `src/tensor/cast_test.go`.
- [x] Add FP16/BF16 compute only after format-specific conversion and operation tests exist. Evidence: konversi round-to-nearest-even diekspor `tensor.Float32ToFloat16Bits`/`Float16BitsToFloat32`/`Float32ToBFloat16Bits`/`BFloat16BitsToFloat32` (`src/tensor/cast.go`, golden test `src/tensor/float16_test.go` termasuk overflow, subnormal, NaN/Inf, tie-to-even); compute reference CPU mendukung Float16/BFloat16 dengan akumulasi float64 dan satu pembulatan RNE per output (`src/compute/cpu_reference_ops.go`, `src/compute/cpu_reference.go`); toleransi format-spesifik `src/compute/tolerance.go`; coverage reference `src/compute/coverage.go`; tes operasi format-spesifik `src/compute/fp16_bf16_test.go` (elementwise, rounding/overflow, NaN/Inf/signed zero, sum, matmul, concat/where, coverage/tolerance). SIMD/BLAS/autograd/NN tetap tidak mendukung Float16/BFloat16.
- [x] Treat FP8 as distinct formats with explicit scaling/metadata; do not add an unqualified generic FP8 promise. Evidence: `TASK_4_DTYPE_MATRIX.md` section 5; tidak ada dtype FP8 generik ditambahkan.
- [x] Keep complex/string dtypes unsupported until a complete operation and serialization contract is approved. Evidence: `TASK_4_DTYPE_MATRIX.md` section 6; `tensor.Cast` menolak complex secara eksplisit.

**Acceptance:** golden tests cover conversion and edge cases; no float16/bfloat16 compute support is claimed from bit-preserving interchange alone.

### T4.3 — Dense tensor operation coverage

- [x] Audit current `src/compute` operation coverage and complete the operation registry for declared support. Evidence: `src/compute/coverage.go` (DefaultCPUCoverage mencakup 11 op reference float32/float64; SIMD add/sub/mul contiguous experimental; OpenBLAS matmul contiguous experimental), `src/compute/coverage_test.go`, `TASK_4_AUDIT_T4.0.md`.
- [x] Prioritize unary, binary, comparison, activation, reduction, and indexing/shape operations needed by ML/DL. Evidence: katalog prioritas [`docs/internal/planning/TASK_4_OP_CATALOG.md`](TASK_4_OP_CATALOG.md); compute reference declared ops `abs,sqrt,sigmoid,tanh,gt,lt,eq,max,min,sum_axes,mean_axes` ditambah; comparison `gt/lt/eq` mengembalikan mask float 0/1 (keputusan bool-mask didokumentasikan, belum ada output bool end-to-end); tes acceptance per op declared compute [`src/compute/t4_3_acceptance_test.go`](../../../src/compute/t4_3_acceptance_test.go). Gap tersisa: op indexing/shape/concat/gather/mask (T4.3.5), bool-mask comparison, dan paritas autograd/registry lebih luas.
- [x] Add axis-aware reductions with keep-dimensions, negative-axis normalization, and empty-input semantics. Evidence: autograd `SumAxis/SumAxes/MeanAxis/MeanAxes` (`src/autograd/ops.go`, `src/autograd/math.go`, tes broadcast/reduction/gradcheck); compute reference `sum_axes/mean_axes` dengan `Axes/KeepDims` di `KernelSpec`, normalisasi axis negatif, keep-dims, dan mean-over-empty error (`src/compute/backend.go`, `src/compute/cpu_reference.go`, `src/compute/cpu_reference_test.go::TestReferenceReduceAxes`).
- [x] Define broadcasting semantics consistently across compute and autograd. Evidence: compute reference binary broadcast-aware; autograd `broadcastBinary/reduceGradientTo`; drift div/log diselaraskan ke IEEE-754 (`src/autograd/math.go`, tes autograd/compute); kontrak publik diperbarui di [`docs/public/api/AUTOGRAD_API.md`](../../public/api/AUTOGRAD_API.md), [`docs/public/api/COMPUTE_OPS.md`](../../public/api/COMPUTE_OPS.md), [`docs/internal/planning/TASK_4_DTYPE_MATRIX.md`](TASK_4_DTYPE_MATRIX.md). Audit penuh compute-vs-autograd: [`docs/internal/audit/TASK_4_AUTOGRAD_COMPUTE_AUDIT.md`](TASK_4_AUTOGRAD_COMPUTE_AUDIT.md); autograd ditambah `relu,abs,sqrt,sigmoid,tanh,max,min,gt,lt,eq` (smoke: `src/autograd/t4_3_smoke_test.go`) dan rule `concat,stack,split,where,gather,scatter` (gradcheck: `src/autograd/t4_6_gradcheck_shape_test.go`, `t4_6_gradcheck_dup_test.go`). Registry/closure JVP diverifikasi `src/autograd/registry_test.go`. Differential compute-vs-autograd untuk seluruh op reference yang dideklarasikan ditutup oleh [`tests/integration/compute_autograd_differential_test.go`](../../../tests/integration/compute_autograd_differential_test.go) (29 kasus: binary + broadcast, unary/activation, comparison, max/min, reduksi sum/mean/sum_axes/mean_axes, matmul, concat/stack/split/where/gather/scatter). Gap tersisa: varian mask lanjutan (bool mask end-to-end).
- [x] Add concat, stack, split, gather, scatter, and mask operations where required by model workflows. Evidence: compute reference `concat/stack/split/where/gather/scatter` float32/float64 contiguous (`src/compute/cpu_reference_ops.go`, `src/compute/cpu_reference_shape.go`, `src/compute/cpu_reference.go`), coverage/tolerance diperbarui, tes `TestT43ShapeIndexMaskOps`, `TestT43GatherScatter` (`src/compute/t4_3_acceptance_test.go`). `where` memakai mask float 0/1; `gather/scatter` menerima index int32/int64, axis via `Axes[0]`. Integrasi autograd lewat wrapper `nn.Concat/Stack/Split/Where/Gather/Scatter` (`src/nn/functional_shape.go`, tes `src/nn/t4_6_generic_ops_test.go`) dan workflow optimizer (`src/optim/t4_6_workflow_test.go`). Varian mask lanjutan tetap gap terpisah.
- [x] Provide explicit strided-input behavior: execute, materialize, or reject; do not silently assume contiguous. Evidence: `cpu_reference.go` menerima input strided dan menolak output non-contiguous; `coverage.go` reason diperjelas; tes `TestReferenceNonContiguousInput`, `TestReferenceViewOutputRejected`.
- [x] Ensure operation errors preserve `errors.Is`/ `errors.As` identity. Evidence: audit `src/compute` memakai `%w`/sentinel; tes `TestReferenceErrorIdentity`.

**Acceptance:** each declared operation has positive, negative, empty, overflow, layout, and dtype tests plus an operation support entry.

### T4.4 — Linear algebra and numerical algorithms

- [x] Establish a dedicated linear-algebra contract boundary without making Pure Go core depend on CGo. Evidence: [`src/linalg/doc.go`](../../../src/linalg/doc.go), [`src/linalg/linalg.go`](../../../src/linalg/linalg.go) (Pure Go, tanpa CGo).
- [x] Complete rank-2 and batched matmul shape semantics, including batch broadcasting where supported. Evidence: `MatMul` di [`src/linalg/linalg.go`](../../../src/linalg/linalg.go) menerima rank >= 2 dengan dua dimensi terakhir `[m,k] x [k,n]` dan batch broadcast NumPy right-aligned; tes rank-2, broadcast `[2,1,2,3] x [1,3,3,2] -> [2,3,2,2]`, batch tanpa broadcast, dan batch tidak kompatibel di [`src/linalg/matmul_batch_test.go`](../../../src/linalg/matmul_batch_test.go).
- [x] Add dot, vector/matrix products, outer product, transpose, diagonal, and norm operations as prioritized primitives. Evidence: `Dot`, `Norm` L1/L2/Inf, `Outer`, `MatMul` (rank-2 + batch), `MatVec`, `Transpose` (permutasi sumbu rank-N), dan `Diag` di [`src/linalg/linalg.go`](../../../src/linalg/linalg.go); tes [`src/linalg/linalg_test.go`](../../../src/linalg/linalg_test.go) dan [`src/linalg/transpose_test.go`](../../../src/linalg/transpose_test.go).
- [x] Evaluate and implement stable solve/factorization routines: LU, Cholesky, QR, SVD, eigen decomposition, and least squares. Evidence: `Solve` eliminasi Gaussian partial pivoting; `LU` partial pivoting `P*A=L*U` termasuk rectangular; `Cholesky` simetris positif definit; `QR` Householder tereduksi; `SVD` one-sided Jacobi; `Eigen` Jacobi untuk matriks simetris; `Schur` kompleks (Hessenberg Householder + QR bergeser dengan deflasi); `EigenGeneral` untuk matriks real non-simetris dengan nilai/vektor eigen kompleks (output Complex64/Complex128) dan `EigenvaluesRealImag`; `LeastSquares` minimum-norm via SVD. Semua di `src/linalg` dengan tes per faktorisasi (`schur_test.go` memverifikasi `A = Z*T*Z^H`, `Z*Z^H = I`, T triangular; `eigen_general_test.go` memverifikasi spektrum companion yang diketahui, residual `A*v = lambda*v`, dan paritas dengan `Eigen` simetris). Faktorisasi terdiferensiasi di `src/autograd` dengan batas yang didokumentasikan; general eigen tidak terdiferensiasi (output kompleks). Kontrak publik: [`docs/public/api/LINALG_API.md`](../../public/api/LINALG_API.md).
- [x] Prefer stable solve algorithms over using explicit matrix inverse as a shortcut. Evidence: src/linalg/solve.go (Solve eliminasi Gaussian partial pivoting, bukan inverse) dan src/autograd/solve.go (VJP/JVP memakai solve).
- [x] Define singular, ill-conditioned, non-convergent, and invalid-input behavior. Evidence: kontrak error di [`docs/public/api/LINALG_API.md`](../../public/api/LINALG_API.md) dan implementasi `src/linalg`; input NaN/Inf ditolak `errs.ErrInvalidArgument` sebelum aritmetika, pivot tepat nol / non-PD / non-konvergen `errs.ErrInvalidState`, dimensi salah `errs.ErrInvalidShape`, eigen non-simetris `errs.ErrUnsupportedOperation`. Tes: `lu_test.go`, `cholesky_test.go`, `qr_test.go`, `svd_test.go`, `eigen_test.go`, `least_squares_test.go`, `matmul_batch_test.go`, `transpose_test.go`.
- [x] Use OpenBLAS only for operations covered by its explicit adapter; add LAPACK only with a separately tested contract and documented ABI/platform support. Evidence: adapter BLAS hanya memanggil `cblas_sgemm`/`cblas_dgemm` untuk `OpMatMul` rank-2 float32/float64 contiguous (coverage experimental). Adapter LAPACK terpisah `LAPACKDense` (`src/compute/blas_lapack_openblas.go`, `blas_lapack_ops.go`) memuat `sgesv_/dgesv_`, `spotrf_/dpotrf_`, `sgels_/dgels_` dari library eksplisit yang sama; ABI LP64 gfortran (int32 + trailing underscore), platform Linux/Windows via purego tanpa CGo, dan error mapping `info<0` -> `ErrInvalidArgument`, `info>0` -> `ErrInvalidState`. Kontrak di [`docs/public/guides/CPU_COMPUTE.md`](../../public/guides/CPU_COMPUTE.md#lapack-adapter). Uji diferensial terhadap OpenBLAS **nyata** (bukan mock) dijalankan lokal di Windows AMD64: `GOTORCH_OPENBLAS_LIBRARY=<dll> go test -tags=gotorch_blas ./src/compute -run 'TestOpenBLASRealLibraryDifferential|TestOpenBLASLAPACK'` PASS untuk matmul, solve (vector + matrix RHS), Cholesky, least squares over/underdetermined, serta kasus error singular/non-PD/asimetris/rank-deficient. SVD/eigen/QR tetap Pure Go.
- [x] Add residual, backward-error, and conditioning tests against an independent reference. Evidence: reconstruction/orthogonality residual untuk LU/Cholesky/QR/SVD/eigen, condition estimate diagonal `cond=1e6` dan Hilbert, serta pemisahan backward vs forward error pada Solve Hilbert 6x6 di [`src/linalg/numerical_quality_test.go`](../../../src/linalg/numerical_quality_test.go) dan helper `factorization_helpers_test.go`.

**Acceptance:** numerical algorithms report residual/tolerance results across representative well-conditioned and ill-conditioned fixtures.

### T4.5 — Sparse, ragged, and nested tensor representations

- [x] Define the initial sparse formats and invariants; prioritize COO and CSR. Evidence: [`src/sparse/sparse.go`](../../../src/sparse/sparse.go), [`src/sparse/doc.go`](../../../src/sparse/doc.go), tes [`src/sparse/sparse_test.go`](../../../src/sparse/sparse_test.go).
- [x] Validate index bounds, ordering, duplicate entries, coalescing, empty rows, shape, dtype, and overflow. Evidence: `COO.Validate/IsSorted/HasDuplicates/ValidateCanonical/Coalesce`, `CSR.Validate/ValidateCanonical`, empty-row CSR diterima, overflow guard `nnz*rank`, tes `TestCOOCanonicalAndCoalesce`, `TestCSREmptyRowsAndCanonical`, `TestCOOOverflow`.
- [x] Implement construction, conversion, serialization, and a small operation subset before expanding the format matrix. Evidence: `NewCOO/NewCSR`, `COO.ToCSR/CSR.ToCOO/ToDense`, `MarshalBinary/UnmarshalBinary` COO/CSR, `Scale` subset (`src/sparse/sparse.go`); tes `TestCOOCSRConversionAndDense`, `TestSparseSerialization`, `TestSparseScale`.
- [x] Add sparse-dense matmul and only the sparse gradients with validated mathematical rules. Evidence: `CSR.MatMulDense`, `CSR.MatMulDenseBackward` (gradDense, gradValues) di [`src/sparse/sparse.go`](../../../src/sparse/sparse.go); tes analitik + finite-difference [`src/sparse/sparse_test.go`](../../../src/sparse/sparse_test.go) `TestCSRMatMulDenseAndGradients`.
- [x] Define ragged/nested sequence offsets, lengths, masks, batch collation, and serialization. Evidence: paket [`src/ragged`](../../../src/ragged/ragged.go) (`Ragged` offsets/inner dims, `Validate`, `Lengths`, `Mask`, `Padded`, `FromSlices`, `MarshalBinary/UnmarshalBinary`), tes [`src/ragged/ragged_test.go`](../../../src/ragged/ragged_test.go).
- [x] Compare sparse/ragged storage and compute cost to dense/padded baselines. Evidence: `go test -run '^$' -bench . -benchmem ./src/sparse ./src/ragged` (windows/amd64, Ryzen 5 5600G); `BenchmarkCSRMatMulDenseVsDense` 64x64 ~10% nnz: sparse_csr ~20.5us/op 32KB 1alloc, dense ~216.8us/op 32KB 1alloc; `BenchmarkRaggedPaddedVsDense`: ragged_padded ~5.9us/op 16.6KB 4alloc, lengths_mask ~2.2us/op 8.4KB 2alloc.
- [ ] Add CSC/BSR only when concrete workloads and benchmarks justify their additional maintenance. (Dievaluasi ulang 2026-12-05: tidak ada pemakai `src/sparse` di luar paketnya sendiri; satu-satunya benchmark sparse adalah `BenchmarkCSRMatMulDenseVsDense` (`src/sparse/sparse_bench_test.go`); tidak ada pola akses kolom atau block-sparse di nn/autograd/training/transformer. COO/CSR tetap baseline. CSC/BSR akan dipertimbangkan bila ada workload terukur yang membutuhkannya; item sengaja tetap `[ ]` karena belum ada yang ditambahkan. Verifikasi ulang 2026-12-05: grep repo-wide atas `gotorch/src/sparse` di luar `src/sparse/` menghasilkan nol pemakai, dan tidak ada simbol CSC/BSR selain item ini; benchmark segar (Windows AMD64, Ryzen 5 5600G, `-benchtime=200ms`, median 5 sampel, 64x64 ~10% nnz float64) sparse_csr ~21.9µs/op vs dense ~220.8µs/op — CSR row-oriented sudah terjustifikasi terhadap dense, tetapi tidak ada workload akses-kolom (mis. A^T x) atau block-sparse terukur yang membenarkan CSC/BSR.)

**Acceptance:** no sparse/ragged format is advertised as generally supported when only its container type exists.

### T4.6 — Autograd coverage and numerical validation

- [x] Maintain an operation-to-VJP/JVP support registry. Evidence: [`src/autograd/registry.go`](../../../src/autograd/registry.go) (`SupportRegistry`).
- [x] Add gradient rules for the dense, reduction, layout, indexing, and linear algebra operations selected for support. (Progres: rules ditambah untuk `relu,abs,sqrt,sigmoid,tanh,max,min,gt,lt,eq,concat,stack,split,where,gather,scatter,solve`; shape/layout `reshape/view/transpose` sudah ada. `solve` punya VJP/JVP + gradcheck (`src/autograd/solve_grad_test.go`, `solve_rank2_test.go`). Registry diverifikasi terhadap built-in dan closure JVP (`src/autograd/registry_test.go`); integrasi NN/workflow lewat `nn.Concat/Stack/Split/Where/Gather/Scatter/Solve` + tes optimizer (`src/nn/t4_6_generic_ops_test.go`, `src/optim/t4_6_workflow_test.go`), serta wrapper faktorisasi `nn.Cholesky/LU/QR/SVD/Eigen/LeastSquares` (`src/nn/functional_linalg.go`, tes `src/nn/factorization_wrappers_test.go`) dan workflow optimizer untuk Cholesky/LeastSquares/QR (`src/optim/t4_6_factorization_workflow_test.go`). Faktorisasi linalg juga terdiferensiasi: `cholesky`, `eigen_values/eigen_vectors`, `least_squares`, `lu_l/lu_u`, `qr_q/qr_r`, `svd_u/svd_s/svd_vt` (`src/autograd/cholesky_autograd.go`, `eigen_autograd.go`, `least_squares_autograd.go`, `lu_autograd.go`, `qr_autograd.go`, `svd_autograd.go`), dengan gradcheck float32/float64 (`factorization_grad_test.go`), perbandingan JVP terhadap turunan arah (`factorization_jvp_test.go`), dan penolakan eksplisit untuk kasus non-diferensiabel. Batas tersisa: LU rectangular, QR `m<n`/R singular, SVD `m<n`/singular value berulang atau nol, nilai eigen berulang, least squares rank-deficient, serta general non-symmetric eigen decomposition.)
- [x] Define duplicate-index accumulation for gather/scatter gradients. Evidence: `scatter` backward last-write-wins/fix duplicate index (`src/autograd/ops.go`), `gather` backward accumulates; tes [`src/autograd/t4_6_duplicate_test.go`](../../../src/autograd/t4_6_duplicate_test.go); kontrak didokumentasikan di [`docs/public/api/AUTOGRAD_API.md`](../../public/api/AUTOGRAD_API.md).
- [x] Define behavior for view mutation, in-place operations, detach, no-grad, graph retention, and checkpoint recomputation. Evidence: kontrak eksplisit di [`docs/public/api/AUTOGRAD_API.md`](../../public/api/AUTOGRAD_API.md); perilaku existing didukung oleh `src/autograd/*` (detach/no-grad/zero-grad/checkpoint/recompute/close).
- [x] Run finite-difference gradient checks and analytic gradient tests for every differentiable operation. Evidence: existing `src/autograd/gradcheck_ops_test.go` + tambahan `src/autograd/t4_6_gradcheck_new_test.go` (relu/abs/sqrt/sigmoid/tanh/max/min/gt/lt/eq), `src/autograd/t4_6_gradcheck_shape_test.go` (concat/stack/split/where/gather/scatter wrt data), dan `src/autograd/t4_6_gradcheck_mixed_test.go` (broadcast+reduction+shape/indexing: add→gather, mul→concat→split, mean_axis→broadcast→where, add→scatter, sub→stack→transpose, div→reshape→gather; float32/float64). Titik non-finite didefinisikan terpisah: `CheckGradient` menolak primal NaN/Inf pada base maupun stencil dengan `errs.ErrInvalidArgument` (`src/autograd/gradcheck.go`), sedangkan semantik gradien IEEE-754 di titik singular diuji analitik tanpa finite difference (`src/autograd/t4_6_gradcheck_nonfinite_test.go`: div VJP/JVP, log VJP/JVP, sqrt VJP; kontrak di [`docs/public/api/AUTOGRAD_API.md`](../../public/api/AUTOGRAD_API.md)). (Catatan: comparison grad nol by design; varian mask lanjutan tetap gap terpisah.)
- [x] Add higher-order gradients only as a separately scoped feature with graph-of-backward validation. Evidence: `Tape.Hessian` dan `Tape.HessianVectorProduct` (`src/autograd/graph_backward.go`) membangun graf gradien dengan replay forward (`GraphForward`) dan backward sebagai operasi tape (`GraphBackward`), scope eksplisit untuk add/sub/mul/div/neg/exp/log/sum/mean/matmul/relu/abs/sqrt/sigmoid/tanh/sum_axis/sum_axes/mean_axis/mean_axes/reshape/view/transpose; op lain ditolak `errs.ErrUnsupportedOperation`. Validasi: Hessian analitik (kuadrat, kubik, exp, tanh), perbandingan dengan beda hingga gradien orde satu untuk rantai dense/matmul/reduksi broadcast, HVP vs H\*v, paritas orde satu graph vs `Backward`, dan penolakan target non-skalar/op tak didukung (`src/autograd/higher_order_test.go`). Registry menandai `HigherOrder` per op. Kontrak: [`docs/public/api/AUTOGRAD_API.md`](../../public/api/AUTOGRAD_API.md).
- [x] Ensure cancellation/failure cannot expose partially committed gradient state. Evidence: tes existing `src/autograd/autograd_test.go` (`TestBackwardFailureDoesNotCommitPartialGradients`, cancellation), `src/autograd/autograd_failure_injection_test.go`, `src/autograd/gradcheck_lifecycle_test.go`.

**Acceptance:** differentiability is claimed per operator and dtype only after gradient parity tests pass.

### T4.7 — Random number generation and reproducibility

- [x] Define per-run and per-component RNG ownership; avoid hidden global mutable RNG state. Evidence: src/rng/rng.go (Generator per instance, tanpa state global mutable; akses konkuren harus instance terpisah/sinkronisasi eksternal) + kontrak docs/internal/planning/TASK_4_RNG_CONTRACT.md.
- [x] Implement deterministic uniform/normal/Bernoulli and sampling primitives required by initialization, dropout, and training. Evidence: src/rng/rng.go (Uniform/Normal/Bernoulli/IntN/Perm/Shuffle); integrasi pemakaian ke dropout/training/init existing masih dapat dilanjutkan sebagai adopsi bertahap.
- [x] Define seed/state serialization and checkpoint restore semantics. Evidence: ng.State marshal/unmarshal + FromState fast-forward; selaras dengan pola checkpoint RNGSeed/RNGDrawCount.
- [x] Test independent generators, concurrent access, deterministic seeded output, and distribution sanity. Evidence: src/rng/rng_test.go; go test ./src/rng PASS.
- [x] Document whether reproducibility is bitwise, statistically bounded, or backend-specific. Evidence: docs/internal/planning/TASK_4_RNG_CONTRACT.md.

**Acceptance:** RNG state can be saved/restored and concurrent execution does not introduce races or hidden global coupling.

### T4.8 — Memory efficiency and storage integration

- [x] Profile allocations and bytes/op for core tensor and compute operations. Evidence: benchmark baseline docs/internal/planning/TASK_4_MEMORY_BASELINE.md (go test -run '^$' -bench ... -benchmem ./src/tensor ./src/compute, Windows AMD64).
- [x] Reduce unnecessary copies and temporary allocations while retaining explicit ownership semantics. Evidence: metadata `Shape().Dims()`/`Strides()` di-hoist keluar loop per-elemen `executeMatMul` dan `executeReduceAxes` (`src/compute/cpu_reference_ops.go`); benchmark `BenchmarkCPUMatMulReference` n=32 turun 3094 -> 24 allocs/op (41.824 -> 928 B/op) dan n=64 turun 12.310 -> 24 allocs/op (164.961 -> 1.184 B/op), tercatat di [`TASK_4_MEMORY_BASELINE.md`](TASK_4_MEMORY_BASELINE.md). Semantik ownership/alias tidak berubah; `go test ./...` PASS. Profil autograd broadcast tidak menemukan alokasi heap per-elemen (escape analysis), jadi tidak ada klaim perbaikan di sana.
- [x] Add reusable buffers/arena paths only with safe lifetime and alias analysis. Evidence: src/memory/{pool,arena,workspace}.go + tests; go test ./src/memory PASS. (Integrasi ke hot path compute/tensor belum diklaim.)
- [x] Define memory accounting for allocated, active, reserved, peak, reused, and released bytes. Evidence: PoolStats/ArenaStats/WorkspaceStats di src/memory/\* dan pemetaan kontrak di docs/internal/planning/TASK_4_MEMORY_BASELINE.md.
- [x] Add allocation budgets and predictable errors for oversized workspaces. Evidence: src/memory/pool.go (MaxCachedBytes/MaxTotalBytes -> ErrMemoryLimit), src/memory/arena.go (fixed capacity -> ErrArenaFull), src/memory/workspace.go (WorkspaceConfig budget MaxArenas/MaxTotalCapacity -> ErrMemoryLimit); tes src/memory/pool_test.go, src/memory/workspace_test.go.
- [x] Test repeated construction/view/Retain/Close cycles, cancellation, and concurrent workloads. Evidence: src/tensor/t4_8_lifecycle_test.go (repeated construction/Reshape/Retain/Close), existing src/tensor/tensor_test.go + src/tensor/views_test.go + concurrent tensor tests; src/memory/stress_test.go (build tag stress churn), src/memory/pool_test.go (canceled context + concurrent stress), go test ./src/memory ./src/tensor PASS.

**Acceptance:** memory improvements are measured against the current baseline; no pooling change weakens lifetime safety.

### T4.9 — Quantization and reduced-precision numerics

- [x] Specify affine quantization metadata: scale, zero point, axis, granularity, signedness, and rounding. Evidence: src/quantization/quant.go (QuantParams + Granularity alias + Signedness + Rounding + ScaleZeroPoint affine mapping), kontrak docs/internal/planning/TASK_4_QUANT_CONTRACT.md; go test ./src/quantization -run "TestQuantParams|TestScaleZeroPoint|TestScheme|TestRounding" -count=1 PASS.
- [x] Verify INT8 and current INT4/NF4/FP4 behavior against the published quantization contract. Evidence: existing tests INT8/INT4/NF4/FP4 lulus (go test ./src/quantization -run "TestInt8|TestInt4|TestNF4|TestFP4|TestQuant" -count=1 PASS). Catatan: kontrak dipetakan di TASK_4_QUANT_CONTRACT.md; dokumen publik khusus belum dipublikasikan.
- [x] Separate per-tensor, per-channel, and blockwise formats. Evidence: QuantParams scheme/granularity mendukung per_tensor/per_channel/per_block; golden/behavior tests INT8 per-tensor/per-channel/blockwise di src/quantization/t4_9_golden_test.go dan tests existing INT4/INT8 (int8_test.go,int4_test.go,int8_blockwise_test.go).
- [x] Add golden tests for packing, unpacking, saturation, scale metadata, and serialization. Evidence: src/quantization/t4_9_golden_test.go (INT8 golden per-tensor/per-channel/blockwise, saturation clamp, INT4 pack/unpack golden bytes, QuantParams Marshal/Unmarshal roundtrip+invalid version). go test ./src/quantization -run TestT49 -count=1 PASS.
- [x] Add numerical error metrics and model-level accuracy tests for declared quantized operations. Evidence: src/quantization/t4_9_error_metrics_test.go (MAE/MSE/max-abs untuk INT8/INT4/NF4/FP4 quant-dequant; proxy model-level akurasi output linear y=W\*x pada bobot terkuantisasi INT8). go test ./src/quantization -run "TestT49_NumericalErrorMetricsDeclaredQuantFormats|TestT49_ModelLevelAccuracyProxyLinearOutput" -count=1 PASS.
- [x] Keep QLoRA/training integration in TASK_6/TASK_7 while owning the tensor-level numerical contract here. Evidence: tidak ada integrasi QLoRA/training baru di TASK_4; kontrak numerik tensor-level didokumentasikan di docs/internal/planning/TASK_4_QUANT_CONTRACT.md + metadata/tes quantization.

**Acceptance:** every quantized format has explicit metadata/versioning and measured error bounds; format presence does not imply kernel coverage.

### T4.10 — Verification and published contract alignment

- [x] Add property-based/fuzz tests for shapes, strides, indices, views, conversions, and serialization. Evidence: existing `src/tensor/p1_fuzz_test.go` (views/index/strided), `src/tensor/serialization_fuzz_test.go`; tambahan `src/tensor/t4_10_fuzz_test.go` (Cast roundtrip conversion, shape/stride invariants). Build/compile check: `go test ./src/tensor -run TestNone -count=1` PASS.
- [x] Add cross-backend differential tests against Pure Go reference. Evidence: `src/compute/simd_backend_test.go` (`TestSIMDBackendDifferentialAgainstReference*`, `TestSIMDBackendDifferentialBoundaries`, `TestSIMDMatMulDifferentialAgainstReference`, fuzz differential) dan `src/compute/blas_backend_test.go` (`TestOpenBLASMatMulDifferentialAgainstReference`) dibandingkan dengan Pure Go/reference. Dijalankan lokal (Windows AMD64, Ryzen 5 5600G, go1.27.4): `GOEXPERIMENT=simd go test ./src/compute -run TestSIMD` PASS; `go test -tags=gotorch_blas ./src/compute -run "OpenBLAS|BLAS"` PASS (adapter diuji dengan mock GEMM), dan `CGO_ENABLED=0 go test -tags=gotorch_blas ./src/compute` PASS. OpenBLAS asli tidak tersedia di mesin lokal sehingga diferensial terhadap library nyata tetap dijalankan CI Linux (`openblas-bench` menginstal `libopenblas-dev`).
- [x] Add race/stress tests for ownership and buffer reuse. Evidence: src/memory/stress*test.go (TestStressPoolChurn,TestStressArenaResetChurn, build tag stress) lulus (GOTORCH_STRESS_ITERATIONS=200); coverage ownership/lifecycle existing di src/tensor/* dan src/memory/\_\_test.go. Race lokal Windows belum dijalankan (-race butuh cgo).
- [x] Benchmark latency, throughput, allocations, bytes/op, memory peak, and scaling. Evidence: docs/internal/planning/TASK_4_MEMORY_BASELINE.md (baseline + scaling sample worker 1/2/4, throughput, peak-heap-bytes, B/op, allocs/op).
- [x] Update `TENSOR_API.md`, `AUTOGRAD_API.md`, `COMPUTE_OPS.md`, `CORE_CONTRACTS.md`, and numerical compatibility tables only when implementation changes. Evidence: `docs/public/api/AUTOGRAD_API.md` dan `docs/public/api/COMPUTE_OPS.md` diperbarui saat perubahan implementasi TASK_4; `TENSOR_API.md`/`CORE_CONTRACTS.md`/tabel kompatibilitas numerik tidak diubah karena tidak ada perubahan perilaku terpublikasi tambahan yang perlu diklaim.
- [x] Keep internal workstream status separate from public documentation; public docs describe shipped behavior only. Evidence: status/checklist di docs/internal/planning/\*; dokumen publik hanya kontrak API yang didukung.

**Acceptance:** main CI and relevant platform checks pass, numerical tolerance tables are published, and no unverified API is described as supported.

### T4.11 — TF32 rounding semantics (planned; no TF32 support claimed)

- [ ] Decide TF32 representation before implementing anything: TF32 is a compute rounding mode (round inputs to 1/8/10, accumulate in FP32), not a storage dtype in any current file format. Record whether GoTorch models it as a matmul/compute option only, with no new `dtype.DType` and no serialization token, unless a published format specification requires otherwise (ADR required for a new dtype).
- [ ] If adopted, implement Pure Go reference semantics first: round-to-nearest-even mantissa truncation to 10 bits (with NaN/Inf/signed-zero handling matching FP32 rules), FP32 accumulation, and differential tests against an independent oracle computation.
- [ ] Publish format-specific tolerances and coverage declarations for TF32-mode operations separately from FP32; do not infer TF32 support from FP32 storage or from BF16/FP16 reference kernels.
- [ ] Keep SIMD/BLAS/GPU tensor-core claims out of scope until separately measured on real targets; CPU reference semantics must not be marketed as tensor-core acceleration.

**Acceptance:** a recorded representation decision, differential golden tests for rounding/overflow/NaN/Inf, and published tolerance/coverage entries exist before any TF32 support is claimed. Until then TF32 remains unsupported and undeclared, consistent with the FP8 policy in `TASK_4_DTYPE_MATRIX.md` section 5.

## 5. Dependencies and mapping

| Downstream workstream                  | Required TASK_4 output                                                                |
| -------------------------------------- | ------------------------------------------------------------------------------------- |
| TASK_5 — Compiler & Kernel Engineering | Stable operation schemas, dtype/shape/layout inference, alias and reference semantics |
| TASK_6 — Transformer/LLM/Multimodal    | Batched ops, attention-friendly tensor shapes, low-precision contracts, linalg        |
| TASK_7 — Training/Distributed Learning | Correct gradients, RNG/state, optimizer-safe tensor lifecycle                         |
| TASK_8 — Data Engine                   | Batch tensor construction, ragged sequences, serialization and ownership              |
| TASK_9 — Inference/Deployment          | Stable tensor snapshots, quantized tensors, bounded memory                            |
| TASK_11 — PyTorch Migration            | Explicit dtype, broadcasting, layout and operator semantics                           |
| TASK_12 — Benchmarks                   | Correctness fixtures and stable reference kernels                                     |
| TASK_13 — Production Hardening         | API contracts, fuzz/race coverage and support matrix                                  |

## 6. Definition of Done

- [x] Public or internal API has an explicit semantic contract. Evidence: GoDoc paket + [`TENSOR_API.md`](../../public/api/TENSOR_API.md), [`AUTOGRAD_API.md`](../../public/api/AUTOGRAD_API.md), [`COMPUTE_OPS.md`](../../public/api/COMPUTE_OPS.md), [`NEURAL_NETWORKS.md`](../../public/api/NEURAL_NETWORKS.md), [`LINALG_API.md`](../../public/api/LINALG_API.md); kontrak internal [`TASK_4_DTYPE_MATRIX.md`](TASK_4_DTYPE_MATRIX.md), [`TASK_4_RNG_CONTRACT.md`](TASK_4_RNG_CONTRACT.md), [`TASK_4_QUANT_CONTRACT.md`](TASK_4_QUANT_CONTRACT.md), dan kontrak memory di [`TASK_4_MEMORY_BASELINE.md`](TASK_4_MEMORY_BASELINE.md).
- [x] Production implementation exists for every item marked implemented. Evidence: setiap item `[x]` di TASK_4 ini mencantumkan source dan tesnya; `go test ./... -count=1` PASS tanpa package gagal.
- [x] Unit, negative, edge-case, integration, numerical, and relevant gradient tests pass. Evidence: `go test ./... -count=1` PASS; gradcheck autograd termasuk faktorisasi (`src/autograd/factorization_grad_test.go`, `factorization_jvp_test.go`), FP16/BF16 (`src/compute/fp16_bf16_test.go`), dan linalg (`src/linalg/*_test.go`); uji error/edge ada di setiap paket yang diubah.
- [x] Optimized paths pass differential tests against Pure Go reference. Evidence: SIMD PASS lokal (`GOEXPERIMENT=simd go test ./src/compute`, Windows AMD64 AVX2); OpenBLAS dan LAPACK **nyata** PASS lokal terhadap DLL OpenBLAS yang tersedia (`GOTORCH_OPENBLAS_LIBRARY=<dll> go test -tags=gotorch_blas ./src/compute`), mencakup `TestOpenBLASRealLibraryDifferential` (SGEMM/DGEMM) dan `TestOpenBLASLAPACK*` (xGESV/xPOTRF/xGELS). Tes env-gated akan skip bila library tidak dikonfigurasi.
- [x] Ownership, aliasing, cancellation, and concurrency are covered where relevant. Evidence: `src/tensor/views_test.go` (alias/Retain), `src/tensor/tensor_resource_lifecycle_test.go` (concurrent close/access, cancellation), `src/tensor/tensor_test.go` (concurrent writes), `src/memory/pool_test.go`/`arena_test.go` (concurrent stress + cancellation), `src/autograd/gradcheck_lifecycle_test.go` dan `autograd_test.go` (cancellation/error cleanup), `src/compute/blas_backend_test.go` (cancellation). Race detector dijalankan CI Linux; lokal Windows tidak tersedia tanpa cgo.
- [x] Benchmarks record workload, hardware, Go version, backend, build tags, precision, and thread policy. Evidence: metadata lengkap di bagian atas [`TASK_4_MEMORY_BASELINE.md`](TASK_4_MEMORY_BASELINE.md).
- [x] Published API/support matrices match actual behavior. Evidence: matriks publik diperbarui dalam perubahan yang sama dengan implementasi: `COMPUTE_OPS.md` (FP16/BF16 reference; SIMD/BLAS tetap float32/float64), `TENSOR_API.md` (helper konversi RNE), `AUTOGRAD_API.md` (op differentiable + faktorisasi + guard non-finite), `NEURAL_NETWORKS.md` (wrapper fungsional), `LINALG_API.md` (baru), `KNOWN_LIMITATIONS.md` dan `MODEL_INTEROP.md` (klaim compute float16/bfloat16 yang sudah usang dikoreksi). `TASK_4_DTYPE_MATRIX.md` disinkronkan.
- [x] The corresponding implementation mapping in the master task index is updated only after verification. Evidence: `docs/internal/planning/TASK.md` tetap menyatakan TASK_4 "Planning complete; implementation gaps remain" karena general non-symmetric eigen, higher-order gradient, T4.8.2, dan verifikasi OpenBLAS asli belum selesai; tidak ada promosi status sebelum verifikasi.

## 7. Progress

| Area                          | Status                            | Evidence                                        |
| ----------------------------- | --------------------------------- | ----------------------------------------------- |
| Tensor metadata and ownership | Existing baseline; audit required | Tensor API/Core Contracts                       |
| Dtype/numerical policy        | Partial; expand                   | `TASK_4_DTYPE_MATRIX.md`, Cast/compute matrices |
| Dense operations              | Partial; expand                   | Compute operations matrix                       |
| Linear algebra                | Partial; expand                   | CPU Compute / benchmark artifacts               |
| Sparse/ragged/nested          | Planned                           | Tests and operation matrix                      |
| Advanced autograd             | Partial; expand                   | Autograd API and gradient checks                |
| RNG/reproducibility           | Partial; expand                   | Seed/state tests                                |
| Memory efficiency             | Existing baseline; optimize       | CPU/memory benchmarks                           |
| Quantization semantics        | Partial; expand                   | Quantization compatibility                      |
| Verification/docs             | Ongoing                           | Main CI and published docs                      |

**Guardrail:** TASK_4 is complete only when numerical behavior is dependable for the declared support matrix. A large count of tensor operators is not a substitute for correctness.
