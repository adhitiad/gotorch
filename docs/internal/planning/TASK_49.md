# TASK 49 — CPU Performance, Go-Native AI Runtime, and Compiler Execution Gap Closure

> **Status:** Planned — scope accepted by the repository owner on 2026-12-15 as the next gap-closure workstream. No T49 implementation has started; every checkbox below remains open.
> **Priority:** P0 for the high-performance CPU engine and Go-native AI runtime; P1 for compiler optimization and compiler-specific competitive qualification.
> **Target branch:** `main`.
> **Dependencies:** TASK_12 (benchmark statistics and acceptance rules), TASK_15/TASK_18 (memory and residency), TASK_28/TASK_44/TASK_48 (CPU profiling and measured baselines), TASK_30/TASK_33/TASK_36 (LLM execution, compiler and packed-kernel foundations), TASK_38–TASK_43 (artifact and format interoperability), TASK_21/TASK_24 (runtime observability and inference scheduling), plus the relevant P0–P28 contracts.
> **Baseline references:** [TASK_48](TASK_48.md), [T48.5 requalification](../audit/TASK_48_REQUA_T48.5.md), [performance baselines](../../public/guides/PERFORMANCE_BASELINES.md), [known limitations](../../public/guides/KNOWN_LIMITATIONS.md), [model interoperability](../../public/guides/MODEL_INTEROP.md), and [release checkpoints](RELEASE_CHECKPOINTS.md).

---

## 1. Problem statement

The current repository contains substantial CPU, compiler, inference, quantization, storage and interoperability code, but the presence of a package or adapter does not establish broad or competitive support. The clean-tree evidence in TASK_48 shows mixed, workload-specific performance rather than general CPU competitiveness. The model runtime also has bounded format/architecture coverage, dense-dequantization paths for some quantized checkpoints, and remaining attention, batching and residency efficiency work. The compiler has a functional compiled decoder path, but it is not faster than eager execution across the recorded workloads.

The current evidence is the starting point, not a promise that this task has already fixed any gap:

| Area | Verified baseline / limitation | Required direction |
|---|---|---|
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

- [ ] Inventory the current compute, storage, memory, interop, quantization, transformer, inference, compiler, scheduler and serving paths before changing code.
- [ ] Build one capability matrix covering operation/format/architecture/dtype/layout/quantization/backend/platform and distinguish implemented, experimental, fallback-only, unsupported and unqualified.
- [ ] Freeze clean-tree baselines for the CPU and LLM workloads in TASK_12/TASK_48; record host CPU, OS/architecture, Go/toolchain, build tags, environment variables, thread counts, dependency versions, warm-up, sample count, median, dispersion/CV and memory allocation.
- [ ] Record existing dispatch and fallback decisions with source/test references. Identify duplicated or overlapping implementations that must be reused rather than replaced.
- [ ] Do not start performance tuning or publish a new competitive claim until TASK_48 T48.5 has a clean final-commit/native-CI decision. This audit may proceed read-only while that gate is pending.

**Acceptance:** the matrix maps every claim to source, tests and a support level; baseline artifacts are reproducible; known unsupported paths remain visible.

### T49.1 — SIMD/native CPU kernel path and dispatch (P0)

- [ ] Define what “native CPU kernel” means for each supported platform: Go-compiled architecture-specific implementation or a separately declared optional backend, never an implicit foreign-runtime dependency.
- [ ] Expand SIMD coverage only for validated dtype/layout/shape combinations and retain Pure Go fallback for all other cases.
- [ ] Make runtime feature detection, dispatch priority, opt-in flags, backend identity and fallback reason inspectable and testable.
- [ ] Add correctness, boundary, alignment, tail, zero-size, overflow, concurrent-use and unsupported-feature tests for each optimized kernel.
- [ ] Keep CPU feature discovery separate from GPU/TPU/NPU capability claims.

**Acceptance:** every optimized dispatch choice is deterministic from declared inputs/platform capabilities, observable in diagnostics, and differentially verified against Pure Go.

### T49.2 — Optimized GEMM and GEMV (P0)

- [ ] Profile and optimize matrix multiplication and matrix-vector multiplication across small, medium and large dimensions, including transposed operands and supported contiguous/strided layouts.
- [ ] Measure Pure Go, SIMD and optional OpenBLAS paths separately; do not hide BLAS startup, thread-pool or conversion overhead.
- [ ] Evaluate blocking/packing, cache reuse, vectorization and direct-output execution only when profiles identify a benefit.
- [ ] Preserve validation-before-write and alias/overlap safety for direct-output kernels.
- [ ] Add shape-specific dispatch thresholds only from repeated measurements and keep a safe fallback.

**Acceptance:** every claimed shape/dtype/layout combination has differential tests and clean before/after evidence; no workload regresses beyond the declared tolerance without an explicit, reviewed trade-off.

### T49.3 — Reduction and convolution kernels (P0)

- [ ] Optimize reductions with documented accumulation and deterministic/tolerance rules; cover representative sum/mean and other already-supported reductions before expanding the public surface.
- [ ] Audit convolution gaps and define a bounded first support profile (dimensions, dtype, layout, stride, padding, dilation, groups and bias) before implementation.
- [ ] Implement and benchmark only the declared convolution subset; unsupported modes must reject or fall back explicitly.
- [ ] Add adversarial tests for non-divisible tails, empty axes, overflow, non-contiguous inputs and numerical error.

**Acceptance:** supported reduction/convolution profiles are explicitly listed and differentially validated; unsupported variants do not masquerade as optimized execution.

### T49.4 — Kernel fusion and memory-traffic reduction (P0)

- [ ] Use profiles to identify adjacent operations whose fusion removes material intermediate allocations or memory passes.
- [ ] Implement narrowly scoped fused kernels without changing observable tensor semantics, autograd behavior or alias ownership.
- [ ] Measure bytes allocated/copied, peak live memory and end-to-end latency in addition to kernel time.
- [ ] Preserve unfused reference execution for differential testing and fallback.

**Acceptance:** each retained fusion has a repeatable material benefit, differential coverage and a documented ownership/lifetime argument.

### T49.5 — Thread scheduling and cache-aware CPU execution (P0)

- [ ] Audit intra-op parallelism, worker pools, GOMAXPROCS interaction, nested parallelism and optional BLAS thread settings.
- [ ] Introduce or refine bounded scheduling only where evidence shows a benefit; prevent oversubscription and unbounded goroutine creation.
- [ ] Evaluate cache-aware tiling, work partitioning, locality and small-workload serial thresholds for GEMM/GEMV/reduction/convolution.
- [ ] Define cancellation, shutdown, panic/error propagation and concurrent invocation semantics.
- [ ] Record single-thread and matched multi-thread results separately.

**Acceptance:** scheduling is bounded and race-tested; thread policy is reproducible; multi-thread gains are measured without regressing small workloads or local-operation latency.

### T49.6 — Backend differential and conformance suite (P0)

- [ ] Expand differential tests across Pure Go, SIMD and optional BLAS for every overlapping operation/dtype/layout.
- [ ] Add fuzz/property tests for shape arithmetic, strides, alignment, tail handling, aliasing and invalid inputs.
- [ ] Validate dispatch/fallback behavior on Windows AMD64, Linux AMD64 and Linux ARM64 native runners; cross-compilation alone is insufficient.
- [ ] Record per-backend numerical tolerances and reject unsupported paths explicitly.
- [ ] Add regression tests for every benchmark-driven kernel change.

**Acceptance:** no optimized backend is promoted without Pure Go differential coverage, fallback coverage and native platform evidence for the platforms it claims to support.

### T49.7 — Model-format and checkpoint interoperability gap closure (P0)

- [ ] Audit and extend the existing TASK_38–TASK_43 adapter/registry/conformance system; do not create a second loader registry.
- [ ] Maintain per-format/per-version/per-producer/per-architecture compatibility rows for GGUF, SafeTensors, ONNX, the native artifact format and the already-declared NPY/NPZ/raw-tensor profiles.
- [ ] Separate recognition, metadata parse, tensor decode, model assembly, forward execution, numerical parity and tokenizer/token parity in every support claim.
- [ ] Add new safe formats only after a concrete consumer, format specification, security/resource limits and conformance fixture are identified.
- [ ] For PyTorch and other pickle-based checkpoint exports, use an isolated converter boundary and safe, explicitly trusted conversion profile. Do not add a general pickle reader or treat arbitrary `.pt`, `.pth`, `.pkl`, `.ckpt` or `.bin` files as safe.
- [ ] Preserve dtype, tensor naming, tied-weight relationships, tokenizer/config metadata and provenance or report losses explicitly.

**Acceptance:** every supported row has a pinned fixture, format/version metadata, source-to-target mapping, resource limits, digest verification, negative tests and a declared maximum parity level. No blanket “all checkpoint formats” claim.

### T49.8 — GPTQ/AWQ/EXL2 packed CPU execution (P0)

- [ ] Reuse TASK_41 parsing/dequantization and existing quantized tensor contracts; do not conflate dequantizer correctness with packed execution.
- [ ] Define exact producer variants, bit widths, group sizes, scale/zero-point encoding, activation ordering, tensor packing and supported layer shapes for each kernel.
- [ ] Implement packed GEMV/GEMM or other justified CPU kernels only for declared variants; keep dense F32 dequantization as an explicit reference/fallback path.
- [ ] Differentially compare packed outputs/logits to the dequantized reference and the pinned source-framework/serving reference within declared tolerances.
- [ ] Measure model load time, peak/resident memory, bytes read, tokens/s and per-token latency; include conversion/dequantization overhead.
- [ ] Reject unsupported packings, bit widths, group layouts and architecture combinations instead of guessing from filenames.

**Acceptance:** each encoding/producer/shape combination has packed-kernel parity and benchmark evidence; unsupported encodings are reported, never silently approximated.

### T49.9 — Attention and KV-cache efficiency (P0)

- [ ] Profile attention prefill and incremental decode separately, including allocation, cache update, projection, normalization and attention kernels.
- [ ] Reuse TASK_30/TASK_36 cache and packed-weight ownership; improve cache layout, append/update, memory budgeting and eviction only with lifecycle-safe evidence.
- [ ] Define and implement bounded attention/KV execution for the declared architecture/dtype/shape subset; qualify block/paged KV and paged-attention kernels separately rather than claiming them from a block allocator alone.
- [ ] Cover causal masks, grouped-query attention, variable sequence lengths, cache growth, cancellation and concurrent sessions.
- [ ] Preserve logits/token parity against the same pinned reference before measuring speed.

**Acceptance:** prefill and decode have separate parity/performance records; cache memory is bounded and accounted; cache/session lifecycle passes race, cancellation and close/reuse tests.

### T49.10 — Prefill, continuous batching and streaming generation (P0)

- [ ] Audit existing generation and serving interfaces before adding APIs; identify whether token streaming, request batching and continuous admission already exist and qualify only the behavior actually implemented.
- [ ] Design iteration-level continuous batching with bounded admission, compatible request grouping, per-request state isolation, fairness and backpressure.
- [ ] Add chunked prefill or another bounded prefill strategy only when workload evidence justifies it.
- [ ] Define streaming token delivery, ordering, cancellation, client disconnect, queue limits, timeout and partial-generation error semantics.
- [ ] Ensure one request's cancellation, failure or cache eviction cannot corrupt another request's generation state.
- [ ] Measure TTFT, inter-token latency, throughput, queue delay and tail latency at multiple concurrency levels.

**Acceptance:** concurrent requests are isolated and bounded; streaming/cancellation/backpressure behavior is tested; throughput and latency are reported separately and do not imply multi-host support.

### T49.11 — Memory mapping, off-heap storage and model residency (P0)

- [ ] Reuse TASK_15/TASK_18 mapped storage, bounded readers, materialization cache and memory-budget APIs; do not add a parallel mmap or allocator subsystem.
- [ ] Reduce duplicate checkpoint/tensor copies where ownership and platform APIs permit; benchmark startup peak memory, resident memory, mapped bytes and steady-state footprint.
- [ ] Define model load, publish, active-use, unload, eviction and shutdown lifecycle with reference safety for concurrent inference sessions.
- [ ] Ensure mmap handles, file descriptors, page references, off-heap buffers and residency cache entries are released on all success/error/cancel paths.
- [ ] Enforce per-model and process budgets before allocation/materialization; expose measured versus estimated residency separately.

**Acceptance:** lifecycle and resource accounting are bounded, cross-platform tested and race-safe; no mapped/off-heap path is described as zero-copy unless measured and proven for that operation.

### T49.12 — Compiler graph optimization and operator fusion (P1)

- [ ] Audit and extend the existing compiler IR and lowering path; do not create a parallel compiler or silently bypass eager/reference semantics.
- [ ] Implement only justified graph passes such as dead-code elimination, constant folding, common-subexpression handling, layout propagation and operator fusion where supported by the current IR.
- [ ] Preserve observable errors, shape/dtype semantics, alias rules, autograd boundaries and deterministic fallback behavior.
- [ ] Add graph-level differential tests against eager execution and pass-level tests for transformed and rejected graphs.
- [ ] Track compile time, cache behavior, generated plan size and steady-state execution separately.

**Acceptance:** every optimization pass has correctness tests, explicit eligibility rules and measured end-to-end benefit on at least one declared workload; unsupported graphs remain on an explicit fallback or fail clearly.

### T49.13 — Shape/dtype-aware kernel selection and memory planning (P1)

- [ ] Select among supported kernels using declared shape, dtype, layout, CPU features and backend availability—not name-only capability flags.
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
2. CPU performance changes in T49.1–T49.6 must wait for a clean TASK_48 final baseline and native-CI decision. TASK_48 T48.5 verdict phase is complete (all lanes have final PASS/Partial/Measured decisions); native-CI matrix diverifikasi melalui simulasi lokal (semua platform build + test + SIMD + OpenBLAS tag lulus, tercatat di `TASK_48_REQUA_T48.5.md` §8) dan disetujui owner. Reuse the same TASK_12 statistical gates.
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

- [ ] T49.0 capability matrix and frozen clean baseline are reviewed and linked from the task record.
- [ ] Supported CPU kernel profiles (including GEMM, GEMV, reduction and the declared convolution subset) have explicit dispatch/fallback and Pure Go differential coverage.
- [ ] Backend tests cover numerical tolerances, invalid inputs, concurrency, unsupported paths and the native platform matrix.
- [ ] Every retained optimization has profile-backed before/after evidence; materiality and TASK_12 CV rules are not weakened.
- [ ] Format/quantization support is declared per producer/encoding/architecture and validated through execution/parity levels; unsafe pickle paths remain rejected or isolated as specified.
- [ ] LLM attention/KV, prefill, continuous batching and streaming behaviors have bounded resource, correctness, cancellation and concurrency tests for their declared profiles.
- [ ] Mapped/off-heap/model residency lifecycle and memory budgets are race-safe and tested on supported platforms.
- [ ] Per-workload CPU and model results are recorded as Pass/Partial/Blocked. A required performance target that remains Partial prevents a broad “competitive” completion claim; only an explicit, reviewed deferral may close an individual target.
- [ ] Windows AMD64, Linux AMD64 and Linux ARM64 native CI is green for the final supported scope; optional backend availability is stated per platform.

### P1 — Compiler and competitive qualification

- [ ] Compiler graph passes have eager/reference differential coverage and explicit eligibility/fallback rules.
- [ ] Shape/dtype/platform dispatch, memory planning and dynamic-shape handling are bounded, observable and concurrency-tested.
- [ ] Reproducible PyTorch, Candle, Burn and TensorFlow comparisons are published only for comparable workloads, with exact pinned environments and additive artifacts.
- [ ] No aggregate ranking, unsupported model-parity claim or hardware/distributed promotion is inferred from partial results.
- [ ] The cross-framework capability matrix is version-pinned, source-linked, maturity-labelled and ends in explicit implement/optimize/maintain/defer/out-of-scope decisions for each material gap.

### Final governance

- [ ] Public performance baselines and known limitations are updated from clean evidence only; historical records remain immutable.
- [ ] Security, API compatibility, ownership/lifetime, cancellation, portability and release-documentation reviews are complete.
- [ ] The task remains Planned/In Progress until every required gate above is evidenced. Planning this workstream does not mark any implementation item complete.

## 8. Expected deliverables

1. A source-linked CPU/runtime/compiler capability matrix.
2. Backend-specific kernel coverage, dispatch/fallback and differential tests.
3. Measured CPU, model-load, memory, prefill, decode, batching and streaming qualification artifacts.
4. Format/quantization compatibility rows and secure conversion/conformance records.
5. Compiler optimization, specialization and memory-planning tests/benchmarks.
6. Additive public performance/limitations updates and a final per-workload decision record.
7. Internal cross-framework capability matrix with evidence links, maturity labels and prioritized gap decisions.
