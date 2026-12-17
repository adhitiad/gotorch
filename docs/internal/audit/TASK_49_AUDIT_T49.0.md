# TASK_49 T49.0 — Baseline Audit and Capability Matrix (Read-Only)

> **Status:** In Progress — T49.0 is read-only and may proceed while TASK_48 T48.5 is pending. No implementation changes are made by this audit.
> **Date:** 2026-12-16
> **Dependency gate:** CPU performance changes (T49.1–T49.6) must wait for clean TASK_48 T48.5 decision. T49.0 audit itself is unblocked.

## 1. Audit scope

T49.0 requires inventorying compute, storage, memory, interop, quantization, transformer, inference, compiler, scheduler, and serving paths, then building a capability matrix distinguishing implemented / experimental / fallback-only / unsupported / unqualified per operation × format × architecture × dtype × layout × quantization × backend × platform.

This document records the current inventory and dispatch/fallback decisions with source/test references, without modifying code.

## 2. Compute engine inventory (src/compute)

### 2.1 Backend contracts

| File | Role | Status |
|---|---|---|
| `src/compute/backend.go` | `Backend` interface, `KernelSpec`, `Argument`, `Invocation`, `Run`, `BackendKind` (Reference/SIMD/BLAS) | Implemented |
| `src/compute/registry.go` | `Registry`: deterministic precedence dispatch, `Select`, `Explain`, `Execute`, `ExecuteWithBackendPreference`, inflight/close discipline | Implemented |
| `src/compute/cpu_reference.go` | `ReferenceCPUBackend` (Pure Go scalar reference, workers param, ops add/sub/mul/div/neg/exp/log/relu/abs/sqrt/sigmoid/tanh/gt/lt/eq/max/min/sum/mean/sum_axes/mean_axes/matmul/concat/stack/split/where/gather/scatter/fused_*/transpose/reshape/conv2d/softmax) | Implemented, correctness reference |
| `src/compute/simd_backend.go` | `simdCPUBackend` (build tag `goexperiment.simd`, amd64+AVX2 or arm64+ASIMD, binary/unary/reduction/matmul contiguous f32/f64, direct-output views, transposed matmul pattern) | Experimental, opt-in |
| `src/compute/simd_backend_amd64*.go` | AMD64 SIMD kernel implementations | Experimental |
| `src/compute/simd_backend_arm64.go` | ARM64 SIMD kernel implementations | Experimental |
| `src/compute/blas_backend_openblas.go` | OpenBLAS CBLAS/LAPACK adapter (`-tags=gotorch_blas`) | Optional |
| `src/compute/blas_backend_disabled.go` | BLAS disabled stub | Fallback when OpenBLAS unavailable |
| `src/compute/cpu_features.go` | `DetectCPUFeatures` (AVX2/ASIMD/AES, OS-supported state) | Implemented |
| `src/compute/cpu_reference_ops*.go` | Pure Go op implementations (elementwise, reduction, shape, matmul, conv, softmax, fused) | Reference |
| `src/compute/fused_reference.go` | Fused op reference implementations | Reference |
| `src/compute/staged_elementwise_typed.go` | Typed staged elementwise (T48.1: float32 native add/sub/mul, float64 fallback) | Optimized reference |
| `src/compute/packed.go` / `packed_q6k.go` | Packed quantized kernels (Q6_K) | Bounded subset |

### 2.2 Dispatch precedence (from registry.go)

| Precedence | Backend | Kind |
|---|---|---|
| 10 | OpenBLAS | `BackendBLAS` |
| 20 | SIMD | `BackendSIMD` |
| 30 | Reference | `BackendReference` |

Lower number = selected first. `Registry.Explain` exposes candidate list with support/reason; fallback is only marked when Reference is selected after other candidates fail.

### 2.3 Known gaps (compute)

- SIMD covers only contiguous `float32`/`float64`, binary add/sub/mul/div, unary neg/relu/exp/log, sum/mean, rank-2 matmul. No int8/bf16/f16 SIMD.
- SIMD matmul has threshold (MAC ≥262K and k ≥128 for transposed-B); below threshold falls back to reference.
- OpenBLAS rank-2 matmul only; no batched/strided GEMV via BLAS in core.
- Conv2D reference exists but no SIMD/OpenBLAS conv path.
- Reduction sum f64 multi-accumulator measured slower and reverted (T48.2).
- No paged-attention kernel in compute.

## 3. Storage and memory inventory

### 3.1 Storage (src/storage)

| File | Role | Status |
|---|---|---|
| `storage.go` / `file_storage.go` | `Storage` interface, heap/file storage, `DirectAccess`, `Retain`/`Release` | Implemented |
| `mmap_linux.go` / `mmap_windows.go` / `mmap_other.go` | Read-only mmap with fallback to `OpenFileReadOnly`/`BoundedReaderAt` | Implemented (Windows/Linux native; ARM64 via CI) |
| `bounded_reader.go` | `BoundedReaderAt` with size cap | Implemented |
| `lazy.go` | Lazy materialization per-parameter | Implemented (GGUF loader) |
| `residency.go` | `Residency`: immutable storage owner, `Acquire`/`Close`, reference-safe | Implemented |
| `heap.go` | Heap storage/allocator | Implemented |
| `shard_manifest.go` | Shard manifest for multi-file artifacts | Implemented |
| `stats.go` | Storage stats (mapped virtual bytes, open mappings, handles) | Implemented |

### 3.2 Memory (src/memory)

| File | Role | Status |
|---|---|---|
| `budget.go` / `budget_part2.go` | `Budget` per category (heap/mapped_virtual/cache/workspace/kv_cache/request_staging/activations), `PressurePolicy` (reject/queue/evict/bounded_materialization) | Implemented |
| `allocator.go` | `BudgetAllocator`: reserves from Budget before fallback allocator | Implemented |
| `pool.go` / `pool_part2.go` | Storage pool (arena-like reuse) | Implemented |
| `arena.go` | Arena allocator | Implemented |
| `workspace.go` | Workspace management | Implemented |

### 3.3 Known gaps (storage/memory)

- Mmap read-only only; no production writer for mmap-backed tensors.
- ResidentBytes best-effort (Linux `/proc/self/statm`; Windows/other may return `ErrUnsupportedBackend`).
- Activation budget is opt-in; internal autograd tensor copies and gradient accumulation copies remain unbudgeted heap.
- Eviction trigger directly from KV-cache generation lifecycle not yet wired (KNOWN_LIMITATIONS §59).

## 4. Interop / artifact inventory (src/interop)

### 4.1 Adapter registry (built-in)

| Format | Kind | Versions | Adapter | Status |
|---|---|---|---|---|
| safetensors | storage | 1 | `NewDefaultSafetensorsArtifactAdapter` | Experimental |
| gguf | storage | 2..3 | `NewDefaultGGUFArtifactAdapter` | Experimental |
| native | storage | 1 | `NewDefaultNativeArtifactAdapter` | Experimental |
| onnx | graph | IR 7..10 | `NewDefaultONNXArtifactAdapter` | Experimental |
| npy | storage | 1..3 | `NewDefaultNPYArtifactAdapter` | Experimental |
| npz | storage | 1 | `NewDefaultNPZArtifactAdapter` | Experimental |
| raw-manifest | storage | 1 | `NewDefaultRawTensorArtifactAdapter` | Experimental |

All registered via `src/interop/artifact_default_registry.go`. `ArtifactAdapterRegistry.Statuses()` normalizes adapter status to `StatusExperimental` or `StatusSupported` with evidence.

### 4.2 Compatibility matrix (TASK_43)

`src/interop/compatibility_matrix.go`: `CompatibilityMatrix` with `CompatibilityRecord` per format × producer × architecture × dtype × quantization × backend × platform, support levels L0–L7, evidence kind measured/reference-parity/projection/untested.

### 4.3 Known gaps (interop)

- No L5 reference-parity claim for any row (KNOWN_LIMITATIONS §35).
- No L6/L7 claims.
- NPY/NPZ/GGUF read-only; no production writer for GGUF/NPY/NPZ.
- Native adapter publishes no canonical tensor manifest.
- No pickle reader (`.pt/.pth/.pkl/.ckpt`); isolated converter boundary only.
- Quantized formats GPTQ/AWQ/EXL2 have dequantizer subset only; no packed kernels for these (packed path only for GGUF Q6_K).

## 5. Quantization inventory (src/quantization)

| File | Role | Status |
|---|---|---|
| `gptq.go` / `awq.go` / `exl2.go` | GPTQ/AWQ/EXL2 metadata + dequantizer subset | Dequantize to dense F32 only |
| `int4.go` / `int8.go` / `fp4.go` / `fp8.go` / `nf4.go` / `mxfp4.go` / `nvfp4.go` | Various quant schemes | Bounded subsets |
| `fp16.go` / `fp16_part2.go` | float16/bf16 | Storage preserve bits; compute via float64 accumulation |
| `quant.go` / `quantized_benchmark_test.go` | Quantization benchmarks | Implemented |
| `kernels.go` / `kernels_test.go` | Quantized kernels | Bounded |

### 5.3 Known gaps (quantization)

- GPTQ/AWQ/EXL2: dense F32 dequantization reference/fallback; **no packed CPU execution** for these formats (T49.8 will add).
- AWQ GEMV/GEMV-fast packings and unsupported widths/shapes rejected explicitly.
- No sharded quantized assembly.

## 6. Transformer / model inventory (src/transformer)

| File | Role | Status |
|---|---|---|
| `model.go` | `DecoderOnlyModel` (embedding, position, blocks, final norm, LM head, packed embedding) | Implemented |
| `block.go` / `attention.go` / `feedforward.go` | Causal decoder block, attention, FFN | Implemented |
| `kv_state.go` / `attention_kv.go` | KV state, incremental KV | Implemented |
| `quantized.go` / `quantized_fused.go` | Quantized model assembly | Bounded |
| `lm_head.go` / `lm_head_fastpath.go` | LM head fast path | Implemented |
| `architecture.go` | Architecture descriptor (`llama`/`mistral`/`qwen2` decoder-only subset) | Bounded |

### 6.3 Known gaps (transformer)

- No paged-attention kernel.
- Attention materializes contiguous K/V.
- GGUF block mode stores mirrored KV in lease-backed tensor blocks (`KVBlockAllocator`), bounded `MaxBlocks`; no paged-attention.
- Architectures declaring attention/MLP bias or interleaved/scaled RoPE variants rejected.

## 7. Inference / scheduler / serving inventory (src/inference)

| File | Role | Status |
|---|---|---|
| `scheduler.go` / `scheduler_admission.go` / `scheduler_batch.go` / `scheduler_fair.go` / `scheduler_adaptive.go` | Bounded request scheduler, admission control, continuous batching, fair queue | Implemented |
| `session.go` | `ModelSession` | Implemented |
| `model_artifact.go` / `model_runtime.go` | Model artifact + runtime boundary | Implemented |
| `text_generate.go` | `TextGenerator` (tokenizer + forward + sampling) | Implemented (serialized generation) |
| `batch.go` / `gguf_batch.go` | Batching | Sequential default, opt-in concurrent |
| `gguf_kv.go` / `gguf_incremental_test.go` | Incremental KV for GGUF loader | Implemented |
| `gguf_packed.go` | Packed GGUF weights | Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q8_1/Q6_K |
| `compiled_cache.go` | Compiled graph cache (in-memory, bounded, metadata only) | Implemented |
| `backend_policy.go` | `BackendPolicy`/`ResolveBackend` with explicit fallback diagnostics | Implemented |
| `observability.go` | Observability hooks | Implemented |
| `lazy_weight.go` | Lazy weight loading | Implemented |
| `artifact_cache.go` | Artifact cache | Implemented |

### 7.3 Known gaps (inference)

- `TextGenerator` serializes internally (RNG + ForwardFn state per request).
- No iteration-level continuous batching with bounded admission (T49.10 will design).
- No chunked prefill (T49.10 conditional on workload evidence).
- No paged-attention.
- KV decode ~1.78× behind PyTorch (T48.5).
- Full-forward TinyGPT ~14.4× behind PyTorch (T48.5).

## 8. Compiler inventory (src/compiler)

| File | Role | Status |
|---|---|---|
| `graph.go` | Typed graph IR (DAG, NodeID/ValueID/GraphID, OpType) | Implemented |
| `passes.go` / `passes_part2.go` / `pass_defaults.go` | Pass pipeline: shape_propagation, constant_fold, CSE, DCE, layout_propagation, fusion | Implemented |
| `opt.go` / `opt_part2.go` | Optimizations | Implemented |
| `fusion.go` / `fusion_patterns.go` / `fusion_legality.go` | Operator fusion patterns and legality | Implemented |
| `cpu_executor.go` / `cpu_executor_slots.go` | CPUExecutor: dispatch via compute registry, memory plan/slots | Implemented |
| `execution.go` | Execution engine | Implemented |
| `memory.go` / `memory_part2.go` / `memory_slots.go` | Memory planning | Implemented |
| `session.go` / `session_profile.go` | Session metrics and profiling | Implemented |
| `kernel_contract.go` | Kernel contract | Implemented |
| `eager.go` | Eager reference execution | Implemented |

### 8.3 Known gaps (compiler)

- Compiled decoder path not faster than eager for every workload (TASK_48): ~2x slower steady-state prefill on tiny fixture, ~4.5x on larger, ~2.5x per bucketed decode step.
- Static shapes required by compiler lowering; dynamic shapes reject/fall back.
- No parallel compiler; no silent semantics bypass.

## 9. Dispatch / fallback decisions recorded

From `src/compute/registry.go` `selectOrdered`:
1. Snapshot entries under RLock, release lock before calling `Supports`/`Name`/`Kind` (avoids deadlock).
2. Iterate in precedence order (ascending, registration seq tiebreak).
3. First backend with `Supports == true` is selected; `DispatchDecision` records selected, kind, fallback flag (Reference selected after others fail), and all candidates with reasons.
4. If none support: `ErrUnsupportedBackend`.

From `src/inference/backend_policy.go` `ResolveBackend`:
1. Try preferred kind match among candidates.
2. If `AllowFallback` and preferred unavailable: fall back to Reference with `Fallback=true`, `FallbackCause="preferred unavailable; using reference"`.
3. If Reference also unavailable: first candidate with `Fallback=true`.
4. `CheckOperation` rejects operations in `UnsupportedOps` before backend selection.

From `src/compute/simd_backend.go` `Supports`:
- SIMD matmul transposed-B: threshold MAC ≥262K and k ≥128; below threshold returns false (reference handles).
- SIMD reduction: count < `simdMinElements` (32) returns false (reference handles).
- SIMD unary/binary: count < `simdMinElements` returns false (reference handles).

## 10. Duplicated / overlapping implementations to reuse (not replace)

| Area | Existing | Reuse target |
|---|---|---|
| Compute dispatch | `compute.Registry` + `Explain` | T49.1 dispatch diagnostics |
| Backend fallback | `inference.ResolveBackend` + `BackendDecision` | T49.3/T49.4 explicit fallback |
| Memory budget | `memory.Budget` + `BudgetAllocator` | T49.11 residency budgets |
| Mmap storage | `storage.mmap_*` + `storage.Residency` | T49.11 mapped storage |
| KV cache | `transformer.KVState`, `generation.KVCache`, `gguf.KVBlockAllocator` | T49.9 bounded KV |
| Scheduler | `inference.RequestScheduler` + admission/fair | T49.10 continuous batching |
| Compiler passes | `compiler.passes` (DCE, fold, CSE, layout, fusion) | T49.12 graph passes |
| Artifact adapters | `interop.ArtifactAdapterRegistry` (7 formats) | T49.7 format rows |
| Compatibility matrix | `interop.CompatibilityMatrix` + L0–L7 | T49.0 matrix, T49.7 per-combination |

## 11. Evidence and test locations for dispatch/fallback

| Test file | Covers |
|---|---|
| `src/compute/simd_t48_dispatch_test.go` | Every declared SIMD op accepted by `Supports`, selected via `Explain` without fallback; undeclared ops rejected; below-threshold relu/sum/mean fall back with `Fallback=true` |
| `src/compute/simd_t48_differential_test.go` | Differential parity vs Pure Go (sizes, tails, offsets, concurrent) |
| `src/inspect/dispatch_simd_test.go` | Dispatch snapshot selects SIMD for relu/sum/mean on SIMD builds |
| `src/compute/t48_reference_native_test.go` | Bit-identity float32/float64 add/sub/mul vs Pure Go scalar |
| `src/compute/tolerance_test.go` / `tolerance.go` | Per-op numerical tolerances |
| `src/interop/compatibility_matrix_test.go` | Matrix validation, sort, duplicate keys |

## 12. Read-only baseline status

TASK_48 T48.5 (clean-tree vs PyTorch) status as of 2026-12-15:

| Workload | Go median | PyTorch median | Factor | Verdict |
|---|---|---|---|---|
| add f32 n=65536 | 119.946 µs (purego) | 11.892 µs | ~10.1× behind | Partial |
| relu f32 n=65536 | 22.383 µs (simd) | 8.254 µs | ~2.71× behind | Partial |
| sum f32 n=1048576 | 776.932 µs (purego) | 106.131 µs | ~7.3× behind | Partial |
| mlp-forward batch=1 | 16.892 µs (purego) | 25.872 µs | 0.65× (Go faster) | Pass candidate (needs 2nd session) |
| matmul-256 f32 1T | 337.262 µs (openblas) | 343.401 µs | ~0.98× | Pass (2 sessions) |
| matmul-64 f32 1T | 13.482 µs (openblas) | 8.479 µs | ~1.59× behind | Partial |
| KV decode SmolLM2 | 66.2 ms (simd) | 37.16 ms | ~1.78× behind | Partial |
| full-forward TinyGPT | 103.6 ms | 7.2 ms | ~14.4× behind | Partial |

T48.5 gate: **not fully closed** — elementwise-add, relu, reduction-sum, matmul-64, KV decode, full-forward all Partial. T49.1–T49.6 performance tuning remains gated on T48.5 clean-tree/native-CI decision.

## 13. Audit conclusion (T49.0 read-only)

The repository contains substantial CPU, compiler, inference, quantization, storage, and interop code, but:
- SIMD coverage is bounded (contiguous f32/f64 only, specific ops, threshold-gated).
- No packed GPTQ/AWQ/EXL2 CPU execution (dense F32 dequantization only).
- No paged-attention kernel.
- No iteration-level continuous batching.
- Compiler compiled path not faster than eager across workloads.
- Compatibility matrix claims at most L4 for pinned Qwen2 quantized checkpoints; no L5+.
- T48.5 baselines are Partial on key CPU workloads; T49.1–T49.6 gated pending T48.5 closure.

No code changes made in this audit. The capability matrix and dispatch/fallback records above are the T49.0 baseline for subsequent subtasks.

---
*T49.0 subtasks status: [ ] Inventory complete · [ ] Capability matrix drafted · [ ] Baselines frozen (linked to TASK_48) · [ ] Dispatch/fallback decisions recorded · [ ] Duplicated implementations identified*
