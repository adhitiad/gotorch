# TASK 4 — Advanced Tensor & Numerical Computing

> **Status:** Planned  
> **Target branch:** `main`  
> **Baseline:** GoTorch v1.1.3  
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
7. **Main-branch authority:** preserve the current Go module, public API stability policy, Pure Go core, and Windows AMD64 primary target.

## 4. Work breakdown

### T4.0 — Source and API audit

- [ ] Audit `src/tensor`, `dtype`, `shape`, `storage`, `memory`, `compute`, `autograd`, `quantization`, and relevant `nn` operations on `main`.
- [ ] Create an operation matrix: inputs, outputs, shapes, dtypes, layout, aliasing, errors, determinism, backend coverage, and gradient support.
- [ ] Separate supported, experimental, reference-only, partial, and missing behavior.
- [ ] Record baseline correctness tests, race tests, allocation counts, and benchmark outputs.
- [ ] Identify overlapping APIs between tensor, compute, autograd, linalg, and nn before adding new public methods.

**Acceptance:** audit is source-based, references exact files/tests, and does not infer implementation from interfaces alone.

### T4.1 — Tensor metadata, view, and ownership completeness

- [ ] Verify checked arithmetic for rank, numel, byte size, strides, offsets, and allocation lengths.
- [ ] Verify view semantics for Slice, Narrow, Select, Reshape, Transpose, BroadcastTo, Copy, and Contiguous.
- [ ] Define mutation and alias guarantees for overlapping and zero-stride views.
- [ ] Ensure every view owns an independently releasable storage handle and cannot outlive its backing allocation.
- [ ] Add tests for chained views, empty dimensions, scalars, zero values, closed tensors, and invalid receivers.
- [ ] Add safe metadata inspection and deterministic diagnostics without exposing mutable backing storage.

**Acceptance:** no overflow, use-after-release, double release, or ambiguous overlapping-write behavior in supported paths.

### T4.2 — Dtype and numerical policy

- [ ] Publish the authoritative dtype matrix: storage representation, compute support, accumulation dtype, conversion support, backend support, and gradient support.
- [ ] Define conversion and rounding semantics for every supported dtype pair.
- [ ] Define handling of NaN, Inf, signed zero, subnormal, underflow, overflow, and division by zero per operation.
- [ ] Add explicit cast/conversion operations with documented lossy behavior.
- [ ] Add FP16/BF16 compute only after format-specific conversion and operation tests exist.
- [ ] Treat FP8 as distinct formats with explicit scaling/metadata; do not add an unqualified generic FP8 promise.
- [ ] Keep complex/string dtypes unsupported until a complete operation and serialization contract is approved.

**Acceptance:** golden tests cover conversion and edge cases; no float16/bfloat16 compute support is claimed from bit-preserving interchange alone.

### T4.3 — Dense tensor operation coverage

- [ ] Audit current `src/compute` operation coverage and complete the operation registry for declared support.
- [ ] Prioritize unary, binary, comparison, activation, reduction, and indexing/shape operations needed by ML/DL.
- [ ] Add axis-aware reductions with keep-dimensions, negative-axis normalization, and empty-input semantics.
- [ ] Define broadcasting semantics consistently across compute and autograd.
- [ ] Add concat, stack, split, gather, scatter, and mask operations where required by model workflows.
- [ ] Provide explicit strided-input behavior: execute, materialize, or reject; do not silently assume contiguous.
- [ ] Ensure operation errors preserve `errors.Is`/ `errors.As` identity.

**Acceptance:** each declared operation has positive, negative, empty, overflow, layout, and dtype tests plus an operation support entry.

### T4.4 — Linear algebra and numerical algorithms

- [ ] Establish a dedicated linear-algebra contract boundary without making Pure Go core depend on CGo.
- [ ] Complete rank-2 and batched matmul shape semantics, including batch broadcasting where supported.
- [ ] Add dot, vector/matrix products, outer product, transpose, diagonal, and norm operations as prioritized primitives.
- [ ] Evaluate and implement stable solve/factorization routines: LU, Cholesky, QR, SVD, eigen decomposition, and least squares.
- [ ] Prefer stable solve algorithms over using explicit matrix inverse as a shortcut.
- [ ] Define singular, ill-conditioned, non-convergent, and invalid-input behavior.
- [ ] Use OpenBLAS only for operations covered by its explicit adapter; add LAPACK only with a separately tested contract and documented ABI/platform support.
- [ ] Add residual, backward-error, and conditioning tests against an independent reference.

**Acceptance:** numerical algorithms report residual/tolerance results across representative well-conditioned and ill-conditioned fixtures.

### T4.5 — Sparse, ragged, and nested tensor representations

- [ ] Define the initial sparse formats and invariants; prioritize COO and CSR.
- [ ] Validate index bounds, ordering, duplicate entries, coalescing, empty rows, shape, dtype, and overflow.
- [ ] Implement construction, conversion, serialization, and a small operation subset before expanding the format matrix.
- [ ] Add sparse-dense matmul and only the sparse gradients with validated mathematical rules.
- [ ] Define ragged/nested sequence offsets, lengths, masks, batch collation, and serialization.
- [ ] Compare sparse/ragged storage and compute cost to dense/padded baselines.
- [ ] Add CSC/BSR only when concrete workloads and benchmarks justify their additional maintenance.

**Acceptance:** no sparse/ragged format is advertised as generally supported when only its container type exists.

### T4.6 — Autograd coverage and numerical validation

- [ ] Maintain an operation-to-VJP/JVP support registry.
- [ ] Add gradient rules for the dense, reduction, layout, indexing, and linear algebra operations selected for support.
- [ ] Define duplicate-index accumulation for gather/scatter gradients.
- [ ] Define behavior for view mutation, in-place operations, detach, no-grad, graph retention, and checkpoint recomputation.
- [ ] Run finite-difference gradient checks and analytic gradient tests for every differentiable operation.
- [ ] Add higher-order gradients only as a separately scoped feature with graph-of-backward validation.
- [ ] Ensure cancellation/failure cannot expose partially committed gradient state.

**Acceptance:** differentiability is claimed per operator and dtype only after gradient parity tests pass.

### T4.7 — Random number generation and reproducibility

- [ ] Define per-run and per-component RNG ownership; avoid hidden global mutable RNG state.
- [ ] Implement deterministic uniform/normal/Bernoulli and sampling primitives required by initialization, dropout, and training.
- [ ] Define seed/state serialization and checkpoint restore semantics.
- [ ] Test independent generators, concurrent access, deterministic seeded output, and distribution sanity.
- [ ] Document whether reproducibility is bitwise, statistically bounded, or backend-specific.

**Acceptance:** RNG state can be saved/restored and concurrent execution does not introduce races or hidden global coupling.

### T4.8 — Memory efficiency and storage integration

- [ ] Profile allocations and bytes/op for core tensor and compute operations.
- [ ] Reduce unnecessary copies and temporary allocations while retaining explicit ownership semantics.
- [ ] Add reusable buffers/arena paths only with safe lifetime and alias analysis.
- [ ] Define memory accounting for allocated, active, reserved, peak, reused, and released bytes.
- [ ] Add allocation budgets and predictable errors for oversized workspaces.
- [ ] Test repeated construction/view/Retain/Close cycles, cancellation, and concurrent workloads.

**Acceptance:** memory improvements are measured against the current baseline; no pooling change weakens lifetime safety.

### T4.9 — Quantization and reduced-precision numerics

- [ ] Specify affine quantization metadata: scale, zero point, axis, granularity, signedness, and rounding.
- [ ] Verify INT8 and current INT4/NF4/FP4 behavior against the published quantization contract.
- [ ] Separate per-tensor, per-channel, and blockwise formats.
- [ ] Add golden tests for packing, unpacking, saturation, scale metadata, and serialization.
- [ ] Add numerical error metrics and model-level accuracy tests for declared quantized operations.
- [ ] Keep QLoRA/training integration in TASK_6/TASK_7 while owning the tensor-level numerical contract here.

**Acceptance:** every quantized format has explicit metadata/versioning and measured error bounds; format presence does not imply kernel coverage.

### T4.10 — Verification and published contract alignment

- [ ] Add property-based/fuzz tests for shapes, strides, indices, views, conversions, and serialization.
- [ ] Add cross-backend differential tests against Pure Go reference.
- [ ] Add race/stress tests for ownership and buffer reuse.
- [ ] Benchmark latency, throughput, allocations, bytes/op, memory peak, and scaling.
- [ ] Update `TENSOR_API.md`, `AUTOGRAD_API.md`, `COMPUTE_OPS.md`, `CORE_CONTRACTS.md`, and numerical compatibility tables only when implementation changes.
- [ ] Keep internal workstream status separate from public documentation; public docs describe shipped behavior only.

**Acceptance:** main CI and relevant platform checks pass, numerical tolerance tables are published, and no unverified API is described as supported.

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

- [ ] Public or internal API has an explicit semantic contract.
- [ ] Production implementation exists for every item marked implemented.
- [ ] Unit, negative, edge-case, integration, numerical, and relevant gradient tests pass.
- [ ] Optimized paths pass differential tests against Pure Go reference.
- [ ] Ownership, aliasing, cancellation, and concurrency are covered where relevant.
- [ ] Benchmarks record workload, hardware, Go version, backend, build tags, precision, and thread policy.
- [ ] Published API/support matrices match actual behavior.
- [ ] The corresponding implementation mapping in the master task index is updated only after verification.

## 7. Progress

| Area                          | Status                            | Evidence                          |
| ----------------------------- | --------------------------------- | --------------------------------- |
| Tensor metadata and ownership | Existing baseline; audit required | Tensor API/Core Contracts         |
| Dtype/numerical policy        | Partial; expand                   | Dtype and compute matrices        |
| Dense operations              | Partial; expand                   | Compute operations matrix         |
| Linear algebra                | Partial; expand                   | CPU Compute / benchmark artifacts |
| Sparse/ragged/nested          | Planned                           | Tests and operation matrix        |
| Advanced autograd             | Partial; expand                   | Autograd API and gradient checks  |
| RNG/reproducibility           | Partial; expand                   | Seed/state tests                  |
| Memory efficiency             | Existing baseline; optimize       | CPU/memory benchmarks             |
| Quantization semantics        | Partial; expand                   | Quantization compatibility        |
| Verification/docs             | Ongoing                           | Main CI and published docs        |

**Guardrail:** TASK_4 is complete only when numerical behavior is dependable for the declared support matrix. A large count of tensor operators is not a substitute for correctness.
