# TASK 49 — CPU Performance, Go-Native AI Runtime, and Compiler Execution Gap Closure

> **Status:** In Progress — scope accepted by the repository owner on 2026-12-15. T49.1 (butir 1, 3, 4, 5 dan sebagian butir 2), sebagian T49.3/T49.4, dan T49.13 butir 1 sudah diimplementasikan dengan bukti terukur di `docs/internal/audit/TASK_49_AUDIT_*.md`; checkbox lain tetap terbuka sampai acceptance-nya terbukti.
> **Priority:** P0 for the high-performance CPU engine and Go-native AI runtime; P1 for compiler optimization and compiler-specific competitive qualification.
> **Target branch:** `main`.
> **Dependencies:** TASK_12 (benchmark statistics and acceptance rules), TASK_15/TASK_18 (memory and residency), TASK_28/TASK_44/TASK_48 (CPU profiling and measured baselines), TASK_30/TASK_33/TASK_36 (LLM execution, compiler and packed-kernel foundations), TASK_38–TASK_43 (artifact and format interoperability), TASK_21/TASK_24 (runtime observability and inference scheduling), plus the relevant P0–P28 contracts.
> **Baseline references:** [TASK_48](TASK_48.md), [T48.5 requalification](../audit/TASK_48_REQUA_T48.5.md), [performance baselines](../../public/guides/PERFORMANCE_BASELINES.md), [known limitations](../../public/guides/KNOWN_LIMITATIONS.md), [model interoperability](../../public/guides/MODEL_INTEROP.md), and [release checkpoints](RELEASE_CHECKPOINTS.md).

---

## 1. Problem statement

The current repository contains substantial CPU, compiler, inference, quantization, storage and interoperability code, but the presence of a package or adapter does not establish broad or competitive support. The clean-tree evidence in TASK_48 shows mixed, workload-specific performance rather than general CPU competitiveness. The model runtime also has bounded format/architecture coverage, dense-dequantization paths for some quantized checkpoints, and remaining attention, batching and residency efficiency work. The compiler has a functional compiled decoder path, but it is not faster than eager execution across the recorded workloads.

The current evidence is the starting point, not a promise that this task has already fixed any gap:

| Area | Verified baseline / limitation | Required direction |
| --- | --- | --- |
| CPU performance | TASK_48 records passes for selected MLP and 256×256 OpenBLAS GEMM lanes, while add, ReLU, reduction, 64×64 GEMM and model inference remain Partial versus pinned PyTorch. Examples include add about 10.1× slower, ReLU about 2.71×, sum about 7.3×, 64×64 GEMM about 1.5×, incremental KV decode about 1.78×, and TinyGPT full-forward about 14.4× slower. | Optimize from profiles and repeatable workload evidence; no aggregate or universal ranking. |
| CPU backend coverage | Pure Go is the correctness reference; Go SIMD is experimental/opt-in with limited operation and layout coverage; OpenBLAS remains optional. | Expand exact, tested kernel coverage and make dispatch/fallback inspectable. |
| Model interoperability | GGUF, SafeTensors, ONNX and other artifact paths have bounded format, operator, architecture and dtype support. | Publish per-combination support levels and qualify each extension/producer/architecture rather than claiming universal file compatibility. |
| Quantized execution | GPTQ/AWQ/EXL2 subsets can be dequantized into dense F32 weights for selected checkpoints; this is not broad packed quantized execution. | Add measured packed CPU execution for explicitly declared encodings and shapes. |
| LLM runtime | Incremental KV exists for declared loader paths, but there is no paged-attention kernel; batching and serving support must be audited by exact behavior rather than inferred from API names. | Reduce attention/KV cost and qualify prefill, continuous batching and streaming behavior. |
| Memory/residency | Read-only mapping, bounded readers, memory budgets and portions of lazy materialization exist; the full model-residency lifecycle is not established by those components alone. | Reuse and extend existing ownership/budget contracts; avoid duplicate storage or cache systems. |
| Compiler | Graph compilation and a compiled decoder path exist, but recorded compiled execution is not faster for every workload. | Improve optimization, kernel selection, memory planning, dynamic-shape behavior and explicit fallbacks. |
| GPU acceleration | Physical GPU kernel execution is not available in the current support boundary. | Remains a separate optional hardware workstream; TASK_49 must not claim to deliver it. |
| Production distributed | Independent physical multi-host qualification remains open in TASK_31 and the relevant P-phase gates. | Remains owned by TASK_31/P21/P22/P27; TASK_49 does not close it. |

The figures above are workload-specific historical measurements from the recorded host/build configuration. They must be re-established on a clean final commit before any new claim is published.

## 2. Objective

Close the highest-impact CPU and Go-native runtime gaps using existing package ownership and measurable acceptance criteria:

1. Make the supported CPU execution path materially faster and more complete while preserving Pure Go as the correctness reference and fallback.
2. Make supported model formats and quantized encodings predictable from parse through load, assembly, execution and parity—not merely detectable by extension or registrable through an adapter.
3. Reduce LLM prefill/decode latency and memory pressure, with bounded KV-cache, request scheduling, streaming and model-residency lifecycles.
4. Improve the existing compiler/execution engine without creating a parallel compiler or silently changing runtime semantics.
5. Compare against pinned PyTorch, Candle, Burn and TensorFlow configurations per workload where comparable; publish measured evidence, not a single framework ranking.
6. Build a source-backed capability comparison against PyTorch, Candle, Burn and TensorFlow, then prioritize GoTorch gaps by strategic value, maturity, cost, dependencies and evidence—not by copying every competitor feature.

## 3. Non-negotiable engineering rules

1. **Pure Go remains the correctness reference.** SIMD, assembly and optional BLAS are optimized paths with explicit capability checks, backend-selection evidence and tested fallback. No mandatory CGo, Python, Rust, C/C++, CUDA, vendor SDK or foreign runtime may enter the core CPU path.
2. **Profile before optimizing.** No speculative kernel, unroll, tiling, fusion or cache policy change without a profile or benchmark that identifies the bottleneck and a repeatable before/after result. Revert changes below the materiality threshold unless they are required for correctness.
3. **No silent fallback.** Unsupported dtype, rank, layout, shape, device, quantization variant or dynamic dimension must produce a documented rejection or a visible fallback reason/counter. A fallback must never be reported as execution on the requested backend.
4. **Numerical behavior is explicit.** Define accumulation dtype, reduction order, tolerances, deterministic behavior and overflow/error handling per operation. Bitwise parity is claimed only where differential evidence proves it.
5. **Reuse existing ownership.** Inspect current tensor views, workspace pools, allocator, memory budget, mmap, KV cache, scheduler, compiler IR, registry and artifact adapters before adding abstractions. Every borrowed buffer and mapped region has an explicit lifetime and concurrency rule.
6. **Compatibility is levelled.** Distinguish file recognition, metadata parsing, tensor decoding, architecture assembly, executable forward, numerical/logit parity and token parity. A result at one level does not imply the next.
7. **Untrusted checkpoints stay untrusted.** GoTorch core must not deserialize arbitrary Python pickle payloads. Files such as `.pkl`, `.pt`, `.pth`, `.ckpt` and pickle-based `.bin` are not safe merely because their extension is familiar. Any permitted import must use an explicitly trusted, isolated and resource-bounded conversion workflow with safe weights-only behavior where supported, provenance and digest validation; otherwise reject it. Never add unrestricted pickle loading to core.
8. **Preserve platform commitments.** Windows AMD64 is primary; Linux AMD64 and Linux ARM64 are compatibility targets. An architecture-specific optimization is incomplete until unsupported architectures have a tested scalar fallback and the supported platform matrix is recorded.
9. **No hardware or distributed promotion by implication.** Host-memory reference kernels, capability declarations, loopback tests, containers and multi-process single-host tests do not prove physical GPU execution or independent-host production readiness.

## 4. Work breakdown

### T49.0 — Baseline audit and capability matrix (P0)

- [x] Inventory the current compute, storage, memory, interop, quantization, transformer, inference, compiler, scheduler and serving paths before changing code. Evidence: `docs/internal/audit/TASK_49_AUDIT_T49.0.md`.
- [x] Build one capability matrix covering operation/format/architecture/dtype/layout/quantization/backend/platform and distinguish implemented, experimental, fallback-only, unsupported and unqualified. Evidence: `TASK_49_AUDIT_T49.0_MATRIX.md`.
- [x] Freeze clean-tree baselines for the CPU and LLM workloads in TASK_12/TASK_48; record host CPU, OS/architecture, Go/toolchain, build tags, environment variables, thread counts, dependency versions, warm-up, sample count, median, dispersion/CV and memory allocation. Evidence: `TASK_49_AUDIT_T49.0_BASELINES.md` (linked to TASK_48/T48.5, no duplicate measurements).
- [x] Record existing dispatch and fallback decisions with source/test references. Identify duplicated or overlapping implementations that must be reused rather than replaced. Evidence: `TASK_49_AUDIT_T49.0.md` §9–§11.
- [x] Do not start performance tuning or publish a new competitive claim until TASK_48 T48.5 has a clean final-commit/native-CI decision. This audit may proceed read-only while that gate is pending. Evidence: decision recorded (owner approval + native CI green, run 50080726560); no new competitive claim is published.

**Acceptance:** the matrix maps every claim to source, tests and a support level; baseline artifacts are reproducible; known unsupported paths remain visible.

### T49.1 — SIMD/native CPU kernel path and dispatch (P0)

- [x] Define what “native CPU kernel” means for each supported platform: Go-compiled architecture-specific implementation or a separately declared optional backend, never an implicit foreign-runtime dependency. Evidence: `docs/public/guides/CPU_BACKEND.md` §1 (platform × build tag × feature gate × fallback).
- [ ] Expand SIMD coverage only for validated dtype/layout/shape combinations and retain Pure Go fallback for all other cases. Progress 2026-12-17: strided elementwise/reduction (~5,5× vs reference after staging fix), fused add+relu (~298×), other fused elementwise ops (~23×), fused add+sigmoid (~3,7×), fused ops with strided inputs (~12,3×), batched matmul (~24×), strided matmul (~19×), bias matmul, conv2d (~1,76–1,85×). Half-precision staging was measured slower twice and reverted (no half type exists in archsimd, so a native half kernel is not possible with the current API); int8 SIMD dot was slower and reverted (design recorded). f16/bf16 and int8 remain open; all other declared dtype/layout combinations have a validated path or an explicit rejection. Evidence: `TASK_49_AUDIT_T49.1.md` §9–§13.
- [x] Make runtime feature detection, dispatch priority, opt-in flags, backend identity and fallback reason inspectable and testable. Evidence: `DispatchDecision.FallbackReason`, descriptive `DispatchCandidate.Reason` via `SupportsReason`, `SIMDAvailable()`; tests `src/compute/registry_fallback_reason_test.go`, `simd_t48_dispatch_test.go`.
- [x] Add correctness, boundary, alignment, tail, zero-size, overflow, concurrent-use and unsupported-feature tests for each optimized kernel. Evidence: `src/compute/simd_t491_category_test.go`, `simd_t48_differential_test.go`, `simd_t49_bughunt_test.go`.
- [x] Keep CPU feature discovery separate from GPU/TPU/NPU capability claims. Evidence: `src/compute/cpu_features.go` (CPU only) documented in `CPU_BACKEND.md` §2.

**Acceptance:** every optimized dispatch choice is deterministic from declared inputs/platform capabilities, observable in diagnostics, and differentially verified against Pure Go.

### T49.2 — Optimized GEMM and GEMV (P0)

- [ ] Profile and optimize matrix multiplication and matrix-vector multiplication across small, medium and large dimensions, including transposed operands and supported contiguous/strided layouts. Progress 2026-12-17: strided matmul via staging (~19× vs reference), batched matmul (~24×), rank-1 bias matmul (contiguous and strided) implemented and differentially tested; transposed-B path unchanged. Profiling n=32/64/128/256 shows contiguous SIMD matmul is *slower* than Pure Go for n≤128 (f32 ~2.4×/2.0×/1.4× slower; f64 ~3.0×/2.3×/1.6×) and only breaks even at f32 n=256 (~1.05×); f64 n=256 remains ~1.24× slower. GEMV/decode shapes are where SIMD wins: k=576 n=1536 ~2.8×, n=49152 ~2.0×, transposed k=576 n=1536 ~2.3× faster; transposed 64×64 is ~0.8× (slower). At n=512 (large) SIMD is ~1.38× faster for f32 and ~0.99× (parity) for f64. The measured per-path dispatch threshold is now applied: `simdMinMatMulMAC = 16.777.216` (256³) in `src/compiler/selector.go` with `TestSIMDMatMulSelectionRequiresMeasuredWork`. Evidence: `TASK_49_AUDIT_T49.2.md` §10.
- [ ] Measure Pure Go, SIMD and optional OpenBLAS paths separately; do not hide BLAS startup, thread-pool or conversion overhead. Progress: Pure Go vs SIMD measured for GEMM and GEMV (`TASK_49_AUDIT_T49.2.md` §10). OpenBLAS lane is **Unavailable** on the current host (`GOTORCH_OPENBLAS_LIBRARY` unset, no library installed); it can only be measured on the Linux CI runner that installs `libopenblas-dev`.
- [x] Evaluate blocking/packing, cache reuse, vectorization and direct-output execution only when profiles identify a benefit. Evidence: T49.2 §10 profiles show direct-output/typed paths already present, GEMV wins 1,5–2,8×, and contiguous small GEMM loses to dispatch overhead rather than blocking; conv register-blocking was the one retained blocking change (`TASK_49_AUDIT_T49.1.md` §13). No further speculative tiling was added.
- [x] Preserve validation-before-write and alias/overlap safety for direct-output kernels. Evidence: direct-output paths check storage overlap before writing (`storagesOverlap`); fused/conv reject aliased outputs (`TestSIMDFusedAddReluNarrowScope`, `TestSIMDConv2DDifferential`); strided staging fully reads inputs before writing; `FuzzSIMDStridedElementwise` exercises aliased outputs without panics.
- [x] Add shape-specific dispatch thresholds only from repeated measurements and keep a safe fallback. Evidence: `simdMinMatMulMAC = 16.777.216` (256³) in `src/compiler/selector.go`, derived from the T49.2 §10 GEMM profile (SIMD loses up to n=128, breaks even at f32 n=256); `TestSIMDMatMulSelectionRequiresMeasuredWork` pins 64×64→Reference, 256×256→SIMD, batched→SIMD; Reference fallback is always available and f64 remains under review (`TASK_49_AUDIT_T49.2.md` §10.3).

**Acceptance:** every claimed shape/dtype/layout combination has differential tests and clean before/after evidence; no workload regresses beyond the declared tolerance without an explicit, reviewed trade-off.

### T49.3 — Reduction and convolution kernels (P0)

- [x] Optimize reductions with documented accumulation and deterministic/tolerance rules; cover representative sum/mean and other already-supported reductions before expanding the public surface. Evidence: `tolerance.go` documents the reduction contract (float64 accumulation, row-major order, deterministic per-build SIMD reassociation, empty-mean rejection); `TestFullReductionDifferential` and `TestReductionAxesDifferential` cover sum/mean/sum_axes/mean_axes against an independent naive implementation; SIMD f32 sum is ~5,2× faster than reference (f64 multi-accumulator measured slower and reverted, T48.2); strided reduction staging is differential-tested. No public surface was expanded.
- [x] Audit convolution gaps and define a bounded first support profile (dimensions, dtype, layout, stride, padding, dilation, groups and bias) before implementation. Evidence: `TASK_49_AUDIT_T49.1.md` §13 and coverage entry: NCHW contiguous f32/f64, stride (1,1), dilation (1,1), free padding/groups, no bias in the kernel.
- [x] Implement and benchmark only the declared convolution subset; unsupported modes must reject or fall back explicitly. Evidence: `simdConv2DFloat32/64` (amd64+arm64) with register blocking; `BenchmarkSIMDConv2D` small ~8.483→~4.821 ns/op (~1,76×), large ~951.565→~515.359 ns/op (~1,85×); `TestSIMDConv2DDifferential` (valid/padded/groups2/stride2 rejected, f32/f64); `TestBughunt49ConvSIMDProperty`.
- [x] Add adversarial tests for non-divisible tails, empty axes, overflow, non-contiguous inputs and numerical error. Evidence: `src/compute/reduction_adversarial_test.go` — `TestReductionNonDivisibleTails` (n=1/7/31/33/127/1023), `TestReductionEmptyAxes` (sum over empty axis = 0; mean never silently NaN), `TestReductionOverflow` (float32 overflow → +Inf), `TestReductionStridedInput` (strided == contiguous), `TestReductionNumericalError` (vs exact big.Float within documented tolerance), `TestConvUnsupportedVariantsDoNotMasquerade` (stride/dilation ≠ 1 rejected by SIMD but executed by reference).

**Acceptance:** supported reduction/convolution profiles are explicitly listed and differentially validated; unsupported variants do not masquerade as optimized execution.

### T49.4 — Kernel fusion and memory-traffic reduction (P0)

- [x] Use profiles to identify adjacent operations whose fusion removes material intermediate allocations or memory passes. Evidence: fused add+relu reference measured ~6,5× slower than two unfused kernels and the MLP forward shows 150 allocs/op (`TASK_49_AUDIT_T49.1.md` §13).
- [x] Implement narrowly scoped fused kernels without changing observable tensor semantics, autograd behavior or alias ownership. Evidence: SIMD one-pass kernels for all elementwise fused patterns (`simdFusedAddRelu*`, `simdFusedAddSigmoid*`, `simdFusedArith*`) plus the contiguous fast path `executeFusedElementwiseContiguous` which is bit-identical to the generic path via the shared `fusedElementwiseValue`; aliased outputs are rejected.
- [x] Measure bytes allocated/copied, peak live memory and end-to-end latency in addition to kernel time. Evidence: `BenchmarkFusedOpMemoryTraffic` reports all three for every retained fusion (n=16384 f32): bytes-moved via `SetBytes` (e.g. add_relu ~1.082 MB/s, add_sigmoid ~292 MB/s), `B/op`/`allocs/op` (640/25 for two-input, 768/34 for three-input), peak live heap (~2,4–3,2 MB) and end-to-end `ns/op` (~176–674 µs). The compiler fused benchmark separately records 196.608 bytes-moved and 0 workspace vs 327.680 and 65.536 unfused. Table recorded in `TASK_49_AUDIT_T49.4.md` §9.
- [x] Preserve unfused reference execution for differential testing and fallback. Evidence: reference fused path retained and covered by `src/compute/fused_reference_test.go`; `no-fusion` preset exists in the compiler.

**Acceptance:** each retained fusion has a repeatable material benefit, differential coverage and a documented ownership/lifetime argument.

### T49.5 — Thread scheduling and cache-aware CPU execution (P0)

- [x] Audit intra-op parallelism, worker pools, GOMAXPROCS interaction, nested parallelism and optional BLAS thread settings. Evidence: `docs/internal/audit/TASK_49_AUDIT_T49.5.md` §1 (duplicated `parallelFor`, duplicated worker/policy formulas, two worker pools, no production `GOMAXPROCS` mutation).
- [x] Introduce or refine bounded scheduling only where evidence shows a benefit; prevent oversubscription and unbounded goroutine creation. Evidence: measured that extra workers *hurt* bandwidth-bound SIMD elementwise (w1 ~26.772 ns vs w4 ~35.524 ns) while matmul scales (2,3× at 4 workers); implemented `runElementwise` so SIMD elementwise is serial regardless of workers, re-measured w4 ~27.365 ns (regression gone, allocs 15→13), matmul/reduction/conv keep `parallelFor` (`TASK_49_AUDIT_T49.5.md` §2.1).
- [x] Evaluate cache-aware tiling, work partitioning, locality and small-workload serial thresholds for GEMM/GEMV/reduction/convolution. Evidence: all four axes measured (`TASK_49_AUDIT_T49.5.md` §3.1). GEMM: SIMD loses ≤n128 → selector threshold 16,7M MAC; GEMV: SIMD wins 1,5–2,8×; reduction: SIMD ~5,2× faster, workers don't help (memory-bound); conv: found and fixed a worker-propagation bug (SIMD conv was flat across workers), now ~252 µs vs ~382 µs reference at 4 workers. No cache-aware tiling change is justified by current evidence.
- [x] Define cancellation, shutdown, panic/error propagation and concurrent invocation semantics. Evidence: contract documented on both `parallelFor` implementations and pinned by `TestParallelForCancellationContract` (cancelled ctx → context error, fn never runs) and `TestParallelForPanicContract` (workers=1 inline panic recoverable; workers>1 worker panic terminates the process via subprocess). Concurrent invocation safety with separate output storage is evidenced by `TestSIMDConcurrentUse`/`TestT442SIMDConcurrentTypedViews`. See `TASK_49_AUDIT_T49.5.md` §3.2.
- [x] Record single-thread and matched multi-thread results separately. Evidence: `TASK_49_AUDIT_T49.5.md` §2: worker scaling (elementwise Pure Go 1,56×, SIMD 0,75×, matmul 2,3× at 4 workers) and GOMAXPROCS 1 vs 12 packed GEMV (Q4_0 ~3,7×, Q6_K ~4,6×).

**Acceptance:** scheduling is bounded and race-tested; thread policy is reproducible; multi-thread gains are measured without regressing small workloads or local-operation latency.

### T49.6 — Backend differential and conformance suite (P0)

- [x] Expand differential tests across Pure Go, SIMD and optional BLAS for every overlapping operation/dtype/layout. Evidence: SIMD differential expanded for elementwise (incl. 96-combination strided matrix), reduction (full + axes), all fused elementwise ops, fused add+relu/sigmoid/arith, batched/strided/bias matmul and conv2d. BLAS declares only matmul float32/float64 and both are covered differentially against Pure Go through the mock CBLAS adapter (`TestOpenBLASMatMulDifferentialAgainstReference`); the real-library lane remains environment-dependent (no OpenBLAS on this host), which is stated rather than hidden.
- [x] Add fuzz/property tests for shape arithmetic, strides, alignment, tail handling, aliasing and invalid inputs. Evidence: `FuzzSIMDStridedElementwise` (strides, offsets/alignment, non-multiple tails, aliased output, both dtypes; 485.378 execs/10 s, 0 failures), `FuzzMetadataArithmetic` (shape product/byte arithmetic vs plain int64 reference incl. overflow rejection; 956.937 execs/10 s, 0 failures), `FuzzArgumentValidation` (random storage span/offset: accept exactly when offset+span fits, never panic; 946.679 execs/10 s, 0 failures), property grids for conv and strided matmul (`simd_t49_bughunt_test.go`), and existing fuzz for SIMD binary and packed Q6_K.
- [x] Validate dispatch/fallback behavior on Windows AMD64, Linux AMD64 and Linux ARM64 native runners; cross-compilation alone is insufficient. Evidence: GitHub Actions Go CI run 50080726560 (commit `52757b1`, 2026-12-17) green on all three native runners, running the full test suite including `simd_t48_dispatch_test.go`, `registry_precedence_test.go` and `dispatch_diagnostic_test.go`.
- [x] Record per-backend numerical tolerances and reject unsupported paths explicitly. Evidence: `src/compute/tolerance.go` documents each backend's accumulation order and states that operation×dtype budgets are shared until differential evidence requires a different epsilon (no unmeasured epsilon declared); fused ops now have entries (add_relu/add_add/mul_add/mul_mul/chain, add_sigmoid, matmul_relu); `TestToleranceCoversDeclaredSIMDOps` fails if any declared SIMD op lacks a valid budget; unsupported op/dtype combinations return `ok=false`.
- [x] Add regression tests for every benchmark-driven kernel change. Evidence: each retained change has differential/property tests: strided elementwise/reduction (`simd_t491_category_test.go`), fused ops (`TestSIMDFusedAddReluDifferential`, `TestSIMDFusedAddSigmoidDifferential`, `TestSIMDFusedArithDifferential`), batched/strided/bias matmul (`TestSIMDBatchedMatMulDifferential`, `TestSIMDStridedMatMulDifferential`, `TestSIMDMatMulBiasDifferential`), conv2d (`TestSIMDConv2DDifferential`, `TestBughunt49ConvSIMDProperty`), int8 quantization parity (`TestQuantizedMatMulIntegerParity`).

**Acceptance:** no optimized backend is promoted without Pure Go differential coverage, fallback coverage and native platform evidence for the platforms it claims to support.

### T49.7 — Model-format and checkpoint interoperability gap closure (P0)

- [x] Audit and extend the existing TASK_38–TASK_43 adapter/registry/conformance system; do not create a second loader registry. Evidence: `TASK_49_AUDIT_T49.7.md` §1–§3; extension reuses `onnxExecutableRegistry` for `ONNXCompatibilityMatrix()` (`compatibility_matrix_onnx.go`), no second registry.
- [ ] Maintain per-format/per-version/per-producer/per-architecture compatibility rows for GGUF, SafeTensors, ONNX, the native artifact format and the already-declared NPY/NPZ/raw-tensor profiles. Progress: ONNX rows are derived per executable registry operator (`ONNXCompatibilityMatrix`, L4, no L5 claim); SafeTensors rows remain in the T41/corpus matrices; GGUF now has evidence-grounded rows (`GGUFCompatibilityMatrix`: L4 for the commit/SHA-pinned Qwen2.5-0.5B Q4_0 checkpoint, L1 metadata-only for K-quant/IQ types outside the registry, no L5 claim); native/NPY/NPZ/raw keep their recorded rows (the native tensor manifest is deferred because the payload declares no auditable tensor offsets). `TestCompatibilityMatricesCombinedValidate` keeps T41, corpus, ONNX and GGUF matrices valid, sorted and key-unique when combined.
- [x] Separate recognition, metadata parse, tensor decode, model assembly, forward execution, numerical parity and tokenizer/token parity in every support claim. Evidence: the TASK_43 matrix records a single L0–L7 level per row (higher levels never inferred from lower), the T41 rows carry an explicit tokenizer field and no row claims L5, and the ONNX derivation records L4 with limitations stating that per-operator L5 is not claimed (`compatibility_matrix.go`, `compatibility_matrix_t41.go`, `compatibility_matrix_onnx.go`).
- [x] Add new safe formats only after a concrete consumer, format specification, security/resource limits and conformance fixture are identified. Evidence: decision recorded in `TASK_49_AUDIT_T49.7.md` §9 (G9) and §9b: no new format is added because no candidate meets all four conditions; the native manifest gap is deferred for the same contract reason.
- [x] For PyTorch and other pickle-based checkpoint exports, use an isolated converter boundary and safe, explicitly trusted conversion profile. Do not add a general pickle reader or treat arbitrary `.pt`, `.pth`, `.pkl`, `.ckpt` or `.bin` files as safe. Evidence: `TASK_49_AUDIT_T49.7.md` §5: core never deserializes pickle; `pytorch_boundary.go`/`pytorch_conversion.go` isolate an external converter with pinned identity and explicit trust acknowledgement; zip checkpoint detection is ambiguous/rejected.
- [x] Preserve dtype, tensor naming, tied-weight relationships, tokenizer/config metadata and provenance or report losses explicitly. Evidence: `ModelLoadReport` records `TargetDType`, `SourceDTypes` and `ConvertedKeys` (dtype conversions are reported, never silent), `TiedWeights` (tied/untied resolution), `LoadMode` and metrics; `CheckpointModelSummary` carries `DType`, `VocabularySize`, `SourceRevision` and storage/load mode; tensor names are mapped explicitly (`model_mapping.go`) and unknown names are rejected rather than dropped; artifact manifests carry optional/required SHA-256 provenance. Losses that do occur are surfaced in these fields rather than hidden.

**Acceptance:** every supported row has a pinned fixture, format/version metadata, source-to-target mapping, resource limits, digest verification, negative tests and a declared maximum parity level. No blanket “all checkpoint formats” claim.

### T49.8 — GPTQ/AWQ/EXL2 packed CPU execution (P0)

- [x] Reuse TASK_41 parsing/dequantization and existing quantized tensor contracts; do not conflate dequantizer correctness with packed execution. Evidence: `newGPTQDecodeContext` in `gptq.go` is shared by `DequantizeGPTQWeight` and `PackGPTQWeight` (one validation contract, no second parser); packed execution is verified separately by `TestGPTQPackedMatVecMatchesDequantized` (36 variants) and the dequantizer golden tests stay independent. `TASK_49_AUDIT_T49.8.md` §5b.
- [x] Define exact producer variants, bit widths, group sizes, scale/zero-point encoding, activation ordering, tensor packing and supported layer shapes for each kernel. Evidence: `TASK_49_AUDIT_T49.8.md` §2.1–§2.3 (per format: bits, group size, qweight/qzeros layouts including the two GPTQ producer variants, scale dtypes, symmetric convention, desc_act/g_idx ordering, AWQ lane order and rejected packings, EXL2 bitstream/invperm) and §3.1 (kernel order + supported shape `[out,in] × [in] → [out]`).
- [ ] Implement packed GEMV/GEMM or other justified CPU kernels only for declared variants; keep dense F32 dequantization as an explicit reference/fallback path. Progress: packed GPTQ GEMV implemented (`GPTQPackedWeight.MatVec`, shared validated decode context) and differential-identical to dequantize-then-matvec for 36 declared variants; packed AWQ GEMV implemented (`AWQPackedWeight.MatVec`, shared `newAWQDecodeContext`) and differential-identical for bits 2/4/8 × group 4/-1, with GEMV/marlin packings rejected; packed EXL2 GEMV implemented (`EXL2PackedWeight.MatVec`, shared `exl2Context`) with tolerance parity for bits 3/4/6 and a 2,8× optimization (~31 µs vs dense ~11,5 µs, ~7× smaller memory). Packed weights can now bind to the model layer via `nn.NewPackedLinearFromWeight` (generic `PackedMatVecWeight` contract implemented by GPTQ/AWQ/EXL2, tested against a dense reference), but wiring that into `BuildAndLoadQuantizedDecoderOnlyModel` as an opt-in and model-level benchmarks on pinned checkpoints remain open (no pinned checkpoint on this host). Measured at in=out=1024 bits=4: GPTQ ~2,1× and AWQ ~3,6× slower per call than dense f32 GEMV (AWQ ~3,8× smaller memory), after group-hoisting and word-unpacking optimizations for GPTQ (was ~4,9×; cumulative ~2,3× faster than the first packed kernel) but ~7,5× smaller memory, so it is a memory/load trade-off and is not promoted as a default path (dense F32 remains the explicit fallback). Evidence: `TASK_49_AUDIT_T49.8.md` §5b–§5c.
- [ ] Differentially compare packed outputs/logits to the dequantized reference and the pinned source-framework/serving reference within declared tolerances. Progress: packed-vs-dequantized is identical for GPTQ (36 variants) and AWQ (6 variants) within declared tolerances; the pinned source-framework/serving comparison is **Blocked** on this host (pinned checkpoints are not available; TASK_41 records logit correlations 0.971/0.974/0.976 vs the assembled BF16 base but those runs are env-gated). Evidence: `TASK_49_AUDIT_T49.8.md` §5b–§5e.
- [ ] Measure model load time, peak/resident memory, bytes read, tokens/s and per-token latency; include conversion/dequantization overhead. Progress (linear level, in=out=1024 bits=4, count=3): load/pack ~1,49 ms with ~1,64 MB/op and 16 allocs; packed decode ~328 MB/s of packed bytes read, ~586 matvec/s, ~1,71 ms latency, 0 allocs; dense f32 GEMV ~0,78 ms. Model-level tokens/s, per-token latency and peak/resident memory remain **Blocked** on the pinned checkpoints (not available on this host). Evidence: `TASK_49_AUDIT_T49.8.md` §5e.
- [x] Reject unsupported packings, bit widths, group layouts and architecture combinations instead of guessing from filenames. Evidence: `PackGPTQWeight`/`PackAWQWeight` take tensors and explicit configs only (no filename/extension is read); rejected explicitly: GPTQ bits 3, non-dividing group, sparse, desc_act without g_idx, g_idx without desc_act, wrong qzeros/scales shapes, wrong qweight rank; AWQ gemv/gemv-fast/marlin packings, bits 3, non-dividing group, wrong qzeros/scales shapes (`TestGPTQPackedRejectsOutsideSubset`, `TestGPTQPackedRejectsMalformedVariants`, `TestAWQPackedRejectsOutsideSubset`). Architecture binding for packed weights does not exist yet, so no architecture path can guess; EXL2 packed is not exposed. `TASK_49_AUDIT_T49.8.md` §5f.

**Acceptance:** each encoding/producer/shape combination has packed-kernel parity and benchmark evidence; unsupported encodings are reported, never silently approximated.

### T49.9 — Attention and KV-cache efficiency (P0)

- [ ] Profile attention prefill and incremental decode separately, including allocation, cache update, projection, normalization and attention kernels. Progress: pprof on the real paths (`TASK_49_AUDIT_T49.9.md` §2.0a) shows prefill Seq64 is matmul-bound (81,9% matmul, 4,3% transpose, 1,7% attention probabilities), KV cache append (709,8 µs/op) is allocation/GC-bound (bgsweep 54,9% cum, lock/unlock 19–33%, tensor encode/decode only 4–6%), and a full decode step (`BenchmarkGGUFForwardWarm`, ~408 µs/op, 5.462 allocs/op) is attention/allocation-bound with an alloc profile attributing 25,9% to `shape.Shape.Dims` copies, 39,2% cumulative to tensor allocation, 12,6% to `Metadata.hasOverlappingElements`, and ~10% to tape registration.
- [ ] Reuse TASK_30/TASK_36 cache and packed-weight ownership; improve cache layout, append/update, memory budgeting and eviction only with lifecycle-safe evidence. Progress: the §2.0a profile now evidences that append/update is allocation/GC-bound, which is the lifecycle-safe justification needed before a preallocated layout change; the change itself (with parity gate) is not done yet.
- [ ] Define and implement bounded attention/KV execution for the declared architecture/dtype/shape subset; qualify block/paged KV and paged-attention kernels separately rather than claiming them from a block allocator alone.
- [x] Cover causal masks, grouped-query attention, variable sequence lengths, cache growth, cancellation and concurrent sessions. Evidence (`TASK_49_AUDIT_T49.9.md` §2.0b): causal masks covered by existing tests; GQA is the default test config; new tests cover MHA heads, variable sequence lengths, 12-step cache growth and concurrent sessions (all parity vs full forward). Race validation runs on Linux CI (`verify-release.ps1` runs `go test -race ./...` on non-Windows; job green for `52757b1`), since the Windows zig linker cannot link `-race`. Cancellation is **not applicable** today: `ForwardWithKV` takes only `*nn.Context` with no `context.Context` hook; state stays transactional on errors.
- [ ] Preserve logits/token parity against the same pinned reference before measuring speed. Progress: KV prefill/decode parity vs full forward is covered for GQA, MHA, variable lengths, cache growth and concurrent streams (`kv_state_coverage_test.go` plus existing `kv_state_test.go`), and no speed claim is made before parity. Parity against the pinned external (PyTorch) reference remains open and no new layout was introduced.

**Acceptance:** prefill and decode have separate parity/performance records; cache memory is bounded and accounted; cache/session lifecycle passes race, cancellation and close/reuse tests.

### T49.10 — Prefill, continuous batching and streaming generation (P0)

- [x] Audit existing generation and serving interfaces before adding APIs; identify whether token streaming, request batching and continuous admission already exist and qualify only the behavior actually implemented. Evidence: `TASK_49_AUDIT_T49.10.md` §1 — scheduler bounded/admission/fairness exist; "continuous batching" is request grouping with independent batch-1 forwards, not iteration-level; chunked prefill and three-layer streaming already exist.
- [x] Design iteration-level continuous batching with bounded admission, compatible request grouping, per-request state isolation, fairness and backpressure. Decision §3d: keep the current grouping (iteration-level batching without a batched/padded kernel does not raise throughput, and service is serialized). Owner requested implementation on 2026-12-18. Slice 1 is done: `stepState` internal in `src/generation/stepper.go` with `GenerateStream` rewritten on top of it and a parity gate (`TestStepperMatchesGenerateStream` plus green generation/inference suites). Slice 2 is also done: `RequestScheduler` gained an opt-in iteration-level mode (`StepInferFunc` + `EnableIterationSteps`) with admission only at iteration boundaries using the existing `FairQueue`/`AdmissionConfig`, one step per active request per iteration, per-request isolation and bounded `Stop` (`src/inference/scheduler_iteration.go`, 4 tests). Remaining: wiring the internal generation stepper to `StepInferFunc` and re-running the concurrency series. `ContinuousBatchConfig` is still not claimed as iteration-level. See `TASK_49_AUDIT_T49.10.md` §3e.
- [x] Add chunked prefill or another bounded prefill strategy only when workload evidence justifies it. Evidence/decision: the mechanism exists (`PrefillChunkSize`, `ChunkPrefillTokens`); after fixing the degenerate benchmark fixture (raw byte patterns underflowed to zero and produced NaN logits), `BenchmarkChunkedPrefillGGUF` at `-benchtime=1x -count=3` measures unchunked median ~14,1 ms vs chunk8 median ~30,0 ms on a 64-token prompt, so chunking is not justified there and is not enabled by default. The mechanism stays available for long prompts/interactivity, which is not yet measured (`TASK_49_AUDIT_T49.10.md` §3d).
- [x] Define streaming token delivery, ordering, cancellation, client disconnect, queue limits, timeout and partial-generation error semantics. Evidence: single contract table across the three layers in `TASK_49_AUDIT_T49.10.md` §3b (ordering, cancel, disconnect, limits, timeout, partial error with poisoned stream).
- [ ] Ensure one request's cancellation, failure or cache eviction cannot corrupt another request's generation state.
- [x] Measure TTFT, inter-token latency, throughput, queue delay and tail latency at multiple concurrency levels. Evidence: `BenchmarkRequestSchedulerQueueLatency` now sweeps submitters {1,2,4,8,16} × workers {1,2,4}; recorded queue/total p50/p95 in `TASK_49_AUDIT_T49.10.md` §3c (queue p95 ~3,0 ms at 2 → ~43,5 ms at 16 submitters/4 workers), reported separately from throughput.

**Acceptance:** concurrent requests are isolated and bounded; streaming/cancellation/backpressure behavior is tested; throughput and latency are reported separately and do not imply multi-host support.

### T49.11 — Memory mapping, off-heap storage and model residency (P0)

- [ ] Reuse TASK_15/TASK_18 mapped storage, bounded readers, materialization cache and memory-budget APIs; do not add a parallel mmap or allocator subsystem.
- [ ] Reduce duplicate checkpoint/tensor copies where ownership and platform APIs permit; benchmark startup peak memory, resident memory, mapped bytes and steady-state footprint. Progress: `BenchmarkGGUFLoadResidency` records mmap vs file × eager vs lazy: lazy is faster and leaner (~1,48 ms / 3,16 MB peak vs ~1,84 ms / 3,96 MB for mmap), mmap beats file fallback, and storage stats return exactly to baseline after Close. Resident memory is unavailable as a measured number on this Windows host (`ResidentAvailable=false`), and bytes copied is not instrumented (`B/op` is an allocation proxy, no zero-copy claim). Copy reduction itself is evaluated and not changed: `LoadSafetensorsWeights` performs exactly one materialization per tensor and avoiding it needs borrowed-lifetime tensor views over model-owned mmap storage, a redesign of the tensor ownership contract without lifecycle-safe evidence yet; the path stays declared eager with no zero-copy claim (`TASK_49_AUDIT_T49.11.md` §3 R1).
- [ ] Define model load, publish, active-use, unload, eviction and shutdown lifecycle with reference safety for concurrent inference sessions. Progress: lifecycle map recorded (`TASK_49_AUDIT_T49.11.md` §2) and concurrent-session reference safety is now proven by `TestSessionCloseConcurrentNoLeak` (4 active sessions + Close ⇒ rejected; Close after zero sessions succeeds). Non-GGUF publish transition and KV-driven eviction remain open.
- [ ] Ensure mmap handles, file descriptors, page references, off-heap buffers and residency cache entries are released on all success/error/cancel paths. Progress: `TestSessionCloseConcurrentNoLeak` proves `storage.Stats()` returns exactly to baseline after session-acquire/close; existing tests cover load-failure, OOM-simulation, and cancelled-context cleanup. Cross-platform and all-path coverage remains open.
- [ ] Enforce per-model and process budgets before allocation/materialization; expose measured versus estimated residency separately. Progress: `storage.SnapshotResidency()` returns one snapshot that separates measured RSS (`ResidentBytes`/`ResidentAvailable`) from estimated accounting (`MappedBytes`/`OpenMappings`/`OutstandingHandles`/`ResidencyStats`), covered by `TestSnapshotResidencySeparatesMeasuredAndEstimated`. Budget enforcement on paths without a Budget remains as documented; the report part is done.

**Acceptance:** lifecycle and resource accounting are bounded, cross-platform tested and race-safe; no mapped/off-heap path is described as zero-copy unless measured and proven for that operation.

### T49.12 — Compiler graph optimization and operator fusion (P1)

- [ ] Audit and extend the existing compiler IR and lowering path; do not create a parallel compiler or silently bypass eager/reference semantics.
- [ ] Implement only justified graph passes such as dead-code elimination, constant folding, common-subexpression handling, layout propagation and operator fusion where supported by the current IR.
- [ ] Preserve observable errors, shape/dtype semantics, alias rules, autograd boundaries and deterministic fallback behavior.
- [ ] Add graph-level differential tests against eager execution and pass-level tests for transformed and rejected graphs.
- [ ] Track compile time, cache behavior, generated plan size and steady-state execution separately.

**Acceptance:** every optimization pass has correctness tests, explicit eligibility rules and measured end-to-end benefit on at least one declared workload; unsupported graphs remain on an explicit fallback or fail clearly.

### T49.13 — Shape/dtype-aware kernel selection and memory planning (P1)

- [x] Select among supported kernels using declared shape, dtype, layout, CPU features and backend availability—not name-only capability flags. Evidence: `KernelSelector` snapshots `compute.DetectCPUFeatures()` and gates SIMD on AVX2/ASIMD in addition to coverage and shape/work gates (`src/compiler/selector.go`; `TestKernelSelectorCPUFeaturesSIMGating`, `TestKernelSelectorCPUFeaturesPopulated`).
- [ ] Expose selected kernel, reason, specialization key and fallback reason through bounded diagnostics.
- [ ] Implement lifetime-based memory planning/workspace reuse only with clear alias, autograd and concurrent-execution safety.
- [ ] Define dynamic-shape behavior, specialization-cache bounds/eviction and invalidation; static-only compiler paths must reject or visibly fall back.
- [ ] Add tests for cache collisions, changing dimensions, unsupported dtype/layout and concurrent plan execution.

**Acceptance:** dispatch and memory plans are deterministic and observable; dynamic-shape rejection/fallback is documented; no unbounded specialization or workspace retention.

### T49.14 — Reproducible cross-framework qualification (P1)

- [ ] Reuse TASK_12 collectors and existing PyTorch/Burn/Candle/TensorFlow harnesses; do not create an independent benchmark standard.
- [ ] Compare pinned framework/backend versions on the same host and workload semantics, dtype, shape, layout, thread count and comparable optimization mode wherever feasible.
- [ ] Record cases that are not comparable (different model, compiler mode, kernel, training recipe, backend or precision) instead of filling gaps with estimates.
- [ ] Report per-workload median, CV/dispersion, p50/p95 where meaningful, throughput, latency, allocation and memory; include warm-up and multiple clean sessions for a claimed pass.
- [ ] Preserve historical artifacts and publish a new additive baseline series; never edit old numbers to make a trend.
- [ ] Use PyTorch eager as the primary parity/performance reference for comparable CPU workloads. Candle, Burn and TensorFlow are secondary comparison lanes, not an aggregate ranking target.

**Acceptance:** every published comparison includes exact environment and reproducible commands/artifacts; Pass/Partial/Blocked is decided per workload using unchanged TASK_12 thresholds. No global leaderboard or competitor superiority claim from a small subset.

### T49.15 — Cross-framework capability matrix and gap prioritization (P1)

- [ ] Compare GoTorch with pinned, explicitly identified versions of PyTorch, Candle, Burn and TensorFlow across the following domains: tensor/autograd; CPU kernels and scheduling; GPU/accelerator execution; compiler/graph execution; model architecture and LLM runtime; attention/KV cache and batching; quantization; training/PEFT; data/tokenizer/checkpoint interoperability; serving/deployment/observability; and distributed execution.
- [ ] For each domain, compare equivalent capability semantics rather than feature names. Record implementation boundary, supported dtype/shape/layout/model/format, backend/device, platform, integration mode, maturity, limitations and relevant API/contract version.
- [ ] Use primary evidence wherever available: official documentation and release notes for declared support, source/tests for implementation behavior, and reproducible harnesses for performance. Mark documentation-only, inferred, stale, or independently unverified claims explicitly; never treat a package name or API symbol as proof of working execution.
- [ ] Pin the comparison snapshot date, framework release/commit, backend, toolchain, OS/architecture, hardware and optional dependencies. Re-check versions when the matrix is refreshed; do not combine results from different releases without identifying the mismatch.
- [ ] Use maturity labels consistently: production-supported; supported with bounded scope; experimental/beta; adapter or external-runtime dependent; reference/mock/contract only; unsupported; and not verified. These labels describe evidence maturity, not a simplistic quality ranking.
- [ ] Distinguish GoTorch's native-Go core from optional/external adapters and conversion tools. Do not count Python/Rust/C/C++ helper execution as native GoTorch core capability.
- [ ] Classify each identified GoTorch gap as one of: implement now; strengthen/optimize existing subset; maintain bounded subset; defer pending dependency/evidence; or explicitly out of scope. Record user value, technical impact, dependency, estimated complexity/risk and evidence needed for promotion.
- [ ] Prioritize gaps that materially improve the declared GoTorch product direction. Do not attempt blanket feature parity, mirror every public API, or expand scope merely because a competitor offers a feature.
- [ ] Keep performance data in T49.14 and TASK_12-owned benchmark artifacts; link to those records rather than mixing unlike measurements into a capability score.
- [ ] Publish the matrix as an internal planning artifact first. Any public support or superiority claim must pass the relevant implementation, security, platform and benchmark gates independently.

**Acceptance:** every compared domain has a source-linked and date-pinned maturity assessment; non-comparable capabilities are labelled rather than scored; every material GoTorch gap has a documented decision and priority rationale; no competitor capability is promoted from documentation-only evidence to verified implementation; the matrix makes no aggregate framework ranking or blanket parity claim.

## 5. Dependencies and execution order

1. T49.0 is read-only and may begin while TASK_48 T48.5 is pending. It must not duplicate or overwrite TASK_48 baselines.
2. CPU performance changes in T49.1–T49.6 must wait for a clean TASK_48 final baseline and native-CI decision. TASK_48 T48.5 verdict phase is complete (all lanes have final PASS/Partial/Measured decisions); native-CI matrix diverifikasi melalui simulasi lokal (`TASK_48_REQUA_T48.5.md` §8), disetujui owner, dan GitHub Actions native CI untuk Windows AMD64, Linux AMD64, Linux ARM64 kini hijau pada commit `52757b1` (Go CI run 50080726560, 2026-12-17). Reuse the same TASK_12 statistical gates.
3. T49.7 builds on TASK_38–TASK_43; any new format profile requires an explicit compatibility/security review and must not bypass TASK_43 conformance.
4. T49.8 depends on the exact format and quantization contracts from TASK_41/TASK_43 and the model-runtime boundary in TASK_14/TASK_30.
5. T49.9–T49.10 reuse TASK_30, TASK_21 and TASK_24 contracts; they do not create duplicate model servers, telemetry pipelines or distributed schedulers.
6. T49.11 reuses TASK_15/TASK_18 mapped storage and budget contracts.
7. T49.12–T49.13 extend TASK_5/TASK_7/TASK_29/TASK_33 compiler/IR/runtime ownership; do not optimize unsupported operators by silently changing semantics.
8. T49.14 reuses TASK_12 and the existing framework benchmark projects. Benchmark work must not block correctness fixes, and benchmark results must not be represented as implementation.
9. T49.15 is a source-backed capability analysis workstream. It complements T49.14 but does not replace implementation or performance acceptance; it may run in parallel as research/documentation, while implementation decisions remain subject to their owning T49 subtask dependencies.

## 6. Out of scope

- Physical GPU, TPU or NPU kernel execution and vendor-runtime integration; these remain under TASK_15–TASK_17/P15–P17 as optional hardware work.
- Independent physical multi-host production qualification, distributed training and fleet deployment; these remain under TASK_31 and P21/P22/P27.
- Drop-in PyTorch Python API or embedded Python/LibTorch compatibility.
- Unrestricted pickle deserialization or automatic execution of checkpoint-provided code.
- A universal claim for every architecture, tokenizer, checkpoint extension, quantization producer, dtype or layout.
- A new benchmark framework, storage subsystem, compiler, inference server, observability stack or distributed scheduler.
- Version, tag, module-path, changelog release identity or release-artifact changes.

## 7. Definition of Done

### P0 — CPU engine and Go-native runtime

- [ ] T49.0 capability matrix and frozen clean baseline are reviewed and linked from the task record. Progress: read-only artifacts `TASK_49_AUDIT_T49.0.md`, `TASK_49_AUDIT_T49.0_MATRIX.md`, `TASK_49_AUDIT_T49.0_BASELINES.md` exist; owner review is not recorded.
- [x] Supported CPU kernel profiles (including GEMM, GEMV, reduction and the declared convolution subset) have explicit dispatch/fallback and Pure Go differential coverage. Evidence: coverage entries plus `SupportsReason` rejection reasons for every SIMD op; differential tests per profile (`TASK_49_AUDIT_T49.1.md` §12a–§13).
- [x] Backend tests cover numerical tolerances, invalid inputs, concurrency, unsupported paths and the native platform matrix. Evidence: `simd_t491_category_test.go` (zero-size, alignment, dtype/layout unsupported, below threshold, overflow, concurrent-use), `simd_t49_bughunt_test.go` (property grids), native CI run 50080726560 green on Windows AMD64/Linux AMD64/Linux ARM64.
- [x] Every retained optimization has profile-backed before/after evidence; materiality and TASK_12 CV rules are not weakened. Evidence: per-change measurements in `TASK_49_AUDIT_T49.1.md` §9–§13 (all retained changes ≥10%; rejected candidates recorded).
- [ ] Format/quantization support is declared per producer/encoding/architecture and validated through execution/parity levels; unsafe pickle paths remain rejected or isolated as specified. Progress: int8 `QuantizedMatMul` integer reformulation (~1,4×) with float64-parity tests; packed GPTQ/AWQ/EXL2 execution remains open.
- [ ] LLM attention/KV, prefill, continuous batching and streaming behaviors have bounded resource, correctness, cancellation and concurrency tests for their declared profiles.
- [ ] Mapped/off-heap/model residency lifecycle and memory budgets are race-safe and tested on supported platforms.
- [x] Per-workload CPU and model results are recorded as Pass/Partial/Blocked. A required performance target that remains Partial prevents a broad “competitive” completion claim; only an explicit, reviewed deferral may close an individual target. Evidence: `docs/internal/audit/TASK_48_REQUA_T48.5.md` §7 (every lane has a final PASS/Partial/Measured verdict; no broad competitive claim is made).
- [ ] Windows AMD64, Linux AMD64 and Linux ARM64 native CI is green for the final supported scope; optional backend availability is stated per platform. Progress: native CI green on commit `52757b1` (Go CI run 50080726560, 2026-12-17); the final supported scope is not yet reached.

### P1 — Compiler and competitive qualification

- [ ] Compiler graph passes have eager/reference differential coverage and explicit eligibility/fallback rules.
- [ ] Shape/dtype/platform dispatch, memory planning and dynamic-shape handling are bounded, observable and concurrency-tested. Progress: CPU-feature eligibility (D1) and per-step selection reason/fallback reason are implemented and tested; specialization key exposure, bounded default cache, dynamic-shape document and cache-collision tests remain open (`TASK_49_AUDIT_T49.13.md`).
- [ ] Reproducible PyTorch, Candle, Burn and TensorFlow comparisons are published only for comparable workloads, with exact pinned environments and additive artifacts.
- [x] No aggregate ranking, unsupported model-parity claim or hardware/distributed promotion is inferred from partial results. Evidence: all T49 records are per-workload; no ranking, model-parity, or GPU/distributed promotion claim is published (`TASK_49_AUDIT_T49.1.md`, `TASK_48_REQUA_T48.5.md`).
- [ ] The cross-framework capability matrix is version-pinned, source-linked, maturity-labelled and ends in explicit implement/optimize/maintain/defer/out-of-scope decisions for each material gap. Progress: internal snapshot exists in `TASK_49_AUDIT_T49.15.md`; final per-gap decisions are not complete.

### Final governance

- [ ] Public performance baselines and known limitations are updated from clean evidence only; historical records remain immutable. Progress: T48.5 verdicts are recorded internally; no public baseline update has been published for T49 yet.
- [ ] Security, API compatibility, ownership/lifetime, cancellation, portability and release-documentation reviews are complete.
- [x] The task remains Planned/In Progress until every required gate above is evidenced. Planning this workstream does not mark any implementation item complete. Evidence: header status is In Progress; only items with recorded evidence are checked.

## 8. Expected deliverables

1. A source-linked CPU/runtime/compiler capability matrix.
2. Backend-specific kernel coverage, dispatch/fallback and differential tests.
3. Measured CPU, model-load, memory, prefill, decode, batching and streaming qualification artifacts.
4. Format/quantization compatibility rows and secure conversion/conformance records.
5. Compiler optimization, specialization and memory-planning tests/benchmarks.
6. Additive public performance/limitations updates and a final per-workload decision record.
7. Internal cross-framework capability matrix with evidence links, maturity labels and prioritized gap decisions.
