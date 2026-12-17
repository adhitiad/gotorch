# TASK_49 T49.0 — Capability Matrix (Read-Only)

> **Status:** Draft — read-only audit artifact. No implementation changes.
> **Source:** src/compute, src/storage, src/memory, src/interop, src/quantization, src/transformer, src/inference, src/compiler, src/inspect
> **Platform matrix:** Windows AMD64 (primary), Linux AMD64 (compatibility), Linux ARM64 (compatibility)

## 1. Support level definitions

| Level | Meaning |
|---|---|
| implemented | Code exists, tests pass, behavior verified on supported platforms |
| experimental | Code exists but opt-in, bounded scope, or not yet CI-qualified on all platforms |
| fallback-only | Available only as reference/fallback; not preferred for production |
| unsupported | Explicitly rejected; no execution path |
| unqualified | No evidence (no test, no baseline, no native platform run) |

## 2. CPU kernels by operation

| Operation | DType | Layout | Backend | Level | Evidence | Fallback |
|---|---|---|---|---|---|---|
| add | f32/f64 | contiguous | Reference | implemented | simd_t48_differential_test | SIMD (when eligible) |
| add | f32/f64 | contiguous | SIMD | experimental | simd_t48_dispatch_test, GOEXPERIMENT=simd | Reference |
| add | f32/f64 | contiguous | OpenBLAS | unsupported | — | Reference |
| sub | f32/f64 | contiguous | Reference | implemented | simd_t48_differential_test | SIMD |
| sub | f32/f64 | contiguous | SIMD | experimental | simd_t48_dispatch_test | Reference |
| mul | f32/f64 | contiguous | Reference | implemented | simd_t48_differential_test | SIMD |
| mul | f32/f64 | contiguous | SIMD | experimental | simd_t48_dispatch_test | Reference |
| div | f32/f64 | contiguous | Reference | implemented | simd_t48_differential_test (tolerance only) | Reference |
| relu | f32/f64 | contiguous | Reference | implemented | simd_t48_differential_test | SIMD |
| relu | f32/f64 | contiguous | SIMD | experimental | simd_t48_dispatch_test | Reference |
| exp/log | f32/f64 | contiguous | Reference | implemented | simd_t48_differential_test | Reference |
| exp/log | f32/f64 | contiguous | SIMD | unsupported | not profiled/changed | Reference |
| abs/sqrt/sigmoid/tanh | f32/f64 | contiguous | Reference | implemented | cpu_reference_test | Reference |
| gt/lt/eq/max/min | f32/f64 | contiguous | Reference | implemented | cpu_reference_test | Reference |
| sum/mean | f32/f64 | contiguous | Reference | implemented | simd_t48_differential_test | SIMD |
| sum/mean | f32/f64 | contiguous | SIMD | experimental | simd_t48_dispatch_test (threshold-gated) | Reference |
| sum f64 multi-acc | f64 | contiguous | SIMD | reverted | T48.2: measured slower | Reference |
| sum_axes/mean_axes | f32/f64 | contiguous | Reference | implemented | cpu_reference_test | Reference |
| matmul rank-2 | f32/f64 | contiguous | Reference | implemented | compute_benchmark_test | SIMD/OpenBLAS |
| matmul rank-2 | f32 | contiguous | SIMD | experimental | simd_t48_dispatch_test (MAC≥262K, k≥128) | Reference |
| matmul rank-2 | f32/f64 | contiguous | OpenBLAS | optional | -tags=gotorch_blas | Reference |
| matmul rank-2 | f32/f64 | strided | Reference | unsupported | strided views read correctly, output contiguous | — |
| matmul 3-input (bias) | f32/f64 | contiguous | Reference | implemented | T48.4 three-input path | SIMD transposed-B |
| matmul transposed-B | f32/f64 | contiguous | SIMD | experimental | simd_transposed_matMul_available | Reference |
| conv2d | f32/f64 | contiguous | Reference | implemented | compute_benchmark_test (CPUConv2DReference) | Reference |
| conv2d | f32/f64 | contiguous | SIMD/OpenBLAS | unsupported | — | Reference |
| softmax | f32/f64 | contiguous | Reference | implemented | softmax_reference | Reference |
| transpose/reshape | f32/f64 | contiguous | Reference | implemented | cpu_reference_shape | Reference |
| concat/stack/split | f32/f64 | contiguous | Reference | implemented | cpu_reference_shape | Reference |
| where/gather/scatter | f32/f64 | contiguous | Reference | implemented | cpu_reference_test | Reference |
| fused_add_relu / fused_add_sigmoid | f32/f64 | contiguous | Reference | implemented | fused_reference_test | Reference |
| fused_matmul_relu | f32/f64 | contiguous | Reference | implemented | fused_reference_test | Reference |
| packed Q6_K | q6k | packed | Reference | implemented | packed_q6k_test | dense F32 dequant |
| packed GPTQ/AWQ/EXL2 | int4/int8 | packed | — | unsupported | dense F32 dequant only | dense F32 |

## 3. Memory and storage

| Component | Capability | Level | Platform | Evidence |
|---|---|---|---|---|
| Heap storage | Allocate/ReadAt/WriteAt/Retain/Release | implemented | Windows/Linux ARM64 | storage_test |
| Mmap read-only | MmapReadOnly/MmapReadOnlyRegion | implemented | Windows/Linux native; ARM64 via CI | mmap_test, mmap_stress_test |
| BoundedReaderAt | Size-capped read | implemented | All | bounded_reader_test |
| Lazy materialization | Per-parameter lazy bind | implemented | All | lazy_test, gguf_lazy_load_test |
| Residency | Acquire/Close, reference-safe | implemented | All | residency_test |
| Budget | Per-category limits, PressurePolicy | implemented | All | budget_test |
| BudgetAllocator | Reserve-then-allocate | implemented | All | allocator_test |
| Pool/Arena/Workspace | Reuse pools | implemented | All | pool_test, arena_test, workspace_test |
| ResidentBytes | Best-effort RSS | partial | Linux /proc; Windows may ErrUnsupported | residency_test |

## 4. Model formats and interop (L0–L7 levels)

| Format | Kind | Versions | Parse | Tensor decode | Model assemble | Forward | Parity | Token parity | Level max | Evidence |
|---|---|---|---|---|---|---|---|---|---|---|
| safetensors | storage | 1 | L1 | L2 | L3 | L4 | not claimed | not claimed | L4 | compatibility_matrix_test, artifact_safetensors_* |
| gguf | storage | 2..3 | L1 | L2 | L3 | L4 | not claimed | Qwen2.5-0.5B Q4_0 vs Ollama/llama.cpp | L4 | gguf_*_test, MODEL_INTEROP |
| native | storage | 1 | L1 | L2 | L3 | L4 | not claimed | not claimed | L4 | artifact_native_* |
| onnx | graph | IR 7..10 | L1 | L2 | L3 | L4 (subset) | not claimed | not claimed | L4 | onnx_*_test, GRAPH_COMPATIBILITY |
| npy | storage | 1..3 | L1 | L2 | not claimed | not claimed | not claimed | not claimed | L2 | artifact_npy_* |
| npz | storage | 1 | L1 | L2 | not claimed | not claimed | not claimed | not claimed | L2 | artifact_npz_* |
| raw-manifest | storage | 1 | L1 | L2 | not claimed | not claimed | not claimed | not claimed | L2 | artifact_raw_* |
| .pt/.pth/.pkl/.ckpt | checkpoint | — | unsupported | unsupported | unsupported | unsupported | — | — | unsupported | pytorch_boundary (rejected, isolated converter only) |

Format/quantization rows in compatibility matrix claim at most L4 for three pinned Qwen2 quantized checkpoints (GPTQ-Int4, AWQ GEMM, EXL2). No L5/L6/L7 claims.

## 5. Quantized execution

| Format | Bit width | Group size | Kernel | Level | Evidence | Fallback |
|---|---|---|---|---|---|---|
| GGUF Q4_0 | 4 | 32 | packed | implemented | gguf_packed_test | dense F32 |
| GGUF Q4_1 | 4 | 32 | packed | implemented | gguf_packed_test | dense F32 |
| GGUF Q5_0 | 5 | 32 | packed | implemented | gguf_packed_test | dense F32 |
| GGUF Q5_1 | 5 | 32 | packed | implemented | gguf_packed_test | dense F32 |
| GGUF Q8_0 | 8 | 32 | packed | implemented | gguf_packed_test | dense F32 |
| GGUF Q8_1 | 8 | 32 | packed | implemented | gguf_packed_test | dense F32 |
| GGUF Q6_K | 6.5 | quantized blocks | packed | implemented | packed_q6k_test | dense F32 |
| GPTQ | 2/4/8 | per-group | dequant->F32 | fallback-only | gptq_test | dense F32 |
| AWQ | 2/4/8 | per-group | dequant->F32 | fallback-only | awq_test | dense F32 |
| EXL2 | 2/3/4/5/6/8 | per-group | dequant->F32 | fallback-only | exl2_test | dense F32 |

No packed GPTQ/AWQ/EXL2 CPU kernels exist (T49.8 scope).

## 6. LLM runtime

| Capability | Status | Level | Evidence | Gap |
|---|---|---|---|---|
| Incremental KV (loader paths) | implemented | experimental | gguf_incremental_test | no paged-attention |
| KV block allocator (bounded MaxBlocks) | implemented | experimental | gguf_block_test | mirrored KV only, no paged-attention |
| Causal mask | implemented | experimental | attention_test | — |
| Grouped-query attention | implemented | experimental | architecture (llama/mistral/qwen2) | — |
| Variable sequence lengths | implemented | experimental | model_test | — |
| Cache growth / eviction | partial | experimental | residency + budget | eviction trigger from KV lifecycle not wired |
| Cancellation / concurrent sessions | implemented | experimental | session_concurrent_test, scheduler tests | — |
| Prefill / decode separate profiling | unqualified | — | T48.5 KV decode measured | T49.9 scope |
| Continuous batching | unqualified | — | scheduler_batch (sequential default) | T49.10 scope |
| Streaming token delivery | unqualified | — | text_generate (serialized) | T49.10 scope |
| Chunked prefill | unqualified | — | — | T49.10 conditional |

## 7. Compiler

| Capability | Status | Level | Evidence | Gap |
|---|---|---|---|---|
| Graph IR (DAG, NodeID/ValueID) | implemented | experimental | graph_test | — |
| Passes: shape_propagation, constant_fold, CSE, DCE, layout_propagation, fusion | implemented | experimental | passes_test, fusion_test | — |
| CPUExecutor via compute registry | implemented | experimental | cpu_executor_test | — |
| Memory plan / slot reuse | implemented | experimental | memory_test | — |
| Compiled decoder faster than eager | not achieved | Partial | TASK_48 / KNOWN_LIMITATIONS §29 | T49.12 scope |
| Dynamic shapes | unsupported | unsupported | compiler lowering requires static shapes | T49.13 scope |
| Compile time / cache tracking | implemented | experimental | session_profile | — |

## 8. Scheduler / serving

| Capability | Status | Level | Evidence | Gap |
|---|---|---|---|---|
| Bounded request scheduler | implemented | experimental | scheduler_test | — |
| Admission control | implemented | experimental | scheduler_admission_test | — |
| Fair queue | implemented | experimental | scheduler_fair_test | — |
| Continuous batching (iteration-level) | unqualified | — | batch.go (sequential default) | T49.10 scope |
| Per-request state isolation | implemented | experimental | session_concurrent_test | — |
| Cancellation / backpressure | implemented | experimental | scheduler tests | T49.10 semantics to define |
| Streaming token delivery | unqualified | — | text_generate serialized | T49.10 scope |
| TTFT / inter-token latency / throughput | unmeasured | — | — | T49.10 scope |

## 9. Dispatch / fallback decisions (recorded)

| Decision point | Source | Behavior |
|---|---|---|
| Compute backend selection | `compute.Registry.selectOrdered` | Precedence ascending; first `Supports==true` wins; Reference fallback flagged |
| SIMD threshold | `simd_backend.go` | Matmul transposed-B: MAC≥262K && k≥128; reduction/unary/binary: count≥32; else Reference |
| OpenBLAS availability | `blas_backend_disabled.go` / openblas | Only with `-tags=gotorch_blas` + `GOTORCH_OPENBLAS_LIBRARY`; else disabled stub |
| Inference backend | `inference.ResolveBackend` | Preferred kind → fallback to Reference (AllowFallback) → first candidate → error |
| Unsupported op | `inference.BackendPolicy.CheckOperation` | Rejected before backend selection |
| Format detection | `interop.DetectArtifactFile` | Content-based, never filename/extension |
| Adapter lookup | `interop.ArtifactAdapterRegistry.LookupForDetection` | Version-range match; ambiguous if version 0 and multiple adapters |

## 10. Duplicated/overlapping implementations to reuse

| Area | Existing implementation | Reuse for T49 |
|---|---|---|
| Dispatch + fallback diagnostics | `compute.Registry` + `Explain` + `DispatchDecision` | T49.1–T49.6 dispatch observability |
| Backend fallback policy | `inference.ResolveBackend` + `BackendDecision` | T49.3 explicit fallback |
| Memory budget | `memory.Budget` + `BudgetAllocator` | T49.11 residency budgets |
| Mapped storage | `storage.mmap_*` + `storage.Residency` | T49.11 mapped storage (no new mmap subsystem) |
| KV cache | `transformer.KVState`, `generation.KVCache`, `KVBlockAllocator` | T49.9 bounded KV |
| Scheduler | `inference.RequestScheduler` + admission/fair/batch | T49.10 continuous batching |
| Compiler passes | `compiler.passes` (DCE, fold, CSE, layout, fusion) | T49.12 graph passes |
| Artifact adapters | `interop.ArtifactAdapterRegistry` (7 formats) | T49.7 format rows |
| Compatibility matrix | `interop.CompatibilityMatrix` L0–L7 | T49.0 matrix, T49.7 per-combination |

## 11. Test coverage summary

| Package | Key test files | Coverage |
|---|---|---|
| compute | simd_t48_dispatch_test.go, simd_t48_differential_test.go, t48_reference_native_test.go, tolerance_test.go | Dispatch, differential parity, bit-identity |
| storage | mmap_test.go, residency_test.go, lazy_test.go | Mmap, residency, lazy |
| memory | budget_test.go, allocator_test.go, pool_test.go | Budget, allocator, pool |
| interop | compatibility_matrix_test.go, artifact_*_test.go | Adapter status, compatibility records |
| quantization | gptq_test.go, awq_test.go, exl2_test.go, packed_q6k_test.go | Dequantizer subset, Q6_K packed |
| transformer | model_test.go, attention_test.go, kv_state_test.go | Model, attention, KV |
| inference | session_concurrent_test.go, gguf_batch_test.go, gguf_incremental_test.go | Concurrency, batching, KV |
| compiler | passes_test.go, fusion_test.go, cpu_executor_test.go | Passes, fusion, executor |

## 12. Read-only conclusion

No code changes were made. The inventory and capability matrix above are the T49.0 baseline. CPU performance tuning (T49.1–T49.6) remains gated on clean TASK_48 T48.5 decision. No competitive claims are published from this audit.

---
*T49.0 subtasks status: [x] Inventory complete · [x] Capability matrix drafted · [ ] Baselines frozen (linked to TASK_48, read-only while T48.5 pending) · [x] Dispatch/fallback decisions recorded · [x] Duplicated implementations identified*
