# TASK 5 — Advanced Compiler & Kernel Engineering

> **Status:** Planned  
> **Target branch:** `main`  
> **Baseline:** Current typed graph compiler, execution/memory planning, pass pipeline, placement, cache, and compute backend contracts  
> **Related published contracts:** `docs/public/guides/COMPILER.md`, `CORE_CONTRACTS.md`, `CPU_COMPUTE.md`, `PERFORMANCE_BASELINES.md`  
> **Dependency:** TASK_4 must establish stable tensor/numerical contracts before broad compiler lowering is promoted.

## 1. Objective

Make GoTorch's graph compiler turn supported graphs into correct, explainable, and measured execution plans. The compiler must do more than validate a graph or declare fusion patterns: it must select executable kernels, preserve semantics, plan resources, integrate with runtime, and demonstrate a reproducible benefit against the reference path.

TASK_5 owns graph-level optimization, lowering, kernel selection, execution planning, compiler caches, autotuning, and compiler/runtime integration. Tensor mathematics and general operation semantics remain in TASK_4.

## 2. Main-branch baseline

The main branch already documents these components:

- Typed DAG IR with stable graph/node/value identity and IR version.
- Operator schema, structural validation, static shape/dtype inference, and semantic validation.
- A limited declared graph operator set; current published compiler docs list placeholder, constant, add, mul, matmul, relu, and output as core declared operators.
- Constant folding, common-subexpression elimination, dead-code elimination, layout propagation under a contiguous-layout assumption, and limited graph fusion.
- Side-effect-aware pass rules and data-safe pass diagnostics.
- Backend placement policy, coverage/capability checks, explicit CPU fallback policy, execution plan and memory plan foundations, and compile cache.
- CPU reference, experimental SIMD, optional OpenBLAS dispatch contracts.
- Existing benchmark baselines for compile pipeline and execution-plan construction.

**Important boundaries:** no stable on-disk/wire Graph IR format is currently promised; dynamic/symbolic shapes are not broadly supported; compiler docs assume contiguous layout; fusion patterns do not prove a faster fused device kernel; reference accelerator placement is not hardware execution. The current graph operator list is not equivalent to full framework operator coverage.

Audit current source and tests on `main` before changing any of these components. Preserve working behavior; do not reimplement existing passes just to rename them.

## 3. Architecture rules

1. Keep Graph IR backend-neutral.
2. Keep lowered/kernel representation separate from high-level model graph.
3. Keep execution plan separate from both IRs.
4. Use TASK_4's dtype, shape, layout, alias, and numerical contracts.
5. Treat CPU Pure Go as the reference fallback.
6. Do not make CGo or vendor SDKs mandatory for core.
7. Make every pass deterministic, validated, diagnosable, and reversible on failure.
8. Distinguish compile time, first-run latency, steady-state execution, and runtime overhead.
9. Do not claim JIT/AOT or hardware acceleration unless executable behavior exists and tests prove it.

## 4. Work breakdown

### T5.0 — Main-branch compiler audit
- [ ] Audit compiler, compute, runtime, scheduler, memory, accelerator, and tests on `main`.
- [ ] Inventory IR, schemas, passes, placement, memory plan, execution plan, compile cache, kernel dispatch, and diagnostics.
- [ ] Record actual operator coverage and separate graph validation from executable runtime support.
- [ ] Establish graph correctness, compilation, execution, memory, and benchmark baselines.
- [ ] Identify API/IR compatibility constraints under the public SemVer policy.

**Acceptance:** every existing compiler component is classified with source and test evidence; no duplicate implementation is started.

### T5.1 — Typed Graph IR and operator schema
- [ ] Formalize value kinds: external input, constant, parameter, temporary, output, and mutable state.
- [ ] Complete operator schemas for arity, attributes, dtype constraints, shape constraints, layouts, side effects, alias behavior, and determinism.
- [ ] Replace unchecked generic attributes with typed validation at the schema boundary.
- [ ] Define producer/consumer, multi-output, graph-output, and mutation invariants.
- [ ] Add deterministic graph dump/fingerprint for debugging and cache identity.
- [ ] Version serialized Graph IR only after a compatibility and security design is accepted.
- [ ] Validate after every structural graph transform.

**Acceptance:** malformed graph/schema/attribute fails before planning or execution; fingerprints reflect structural semantics and reveal no tensor payload.

### T5.2 — Shape, dtype, layout, and symbolic constraints
- [ ] Expand inference only for operators that have TASK_4 contracts and reference tests.
- [ ] Add shape inference for supported broadcasting, batched matmul, reductions, reshape/transpose, convolution, and model operators.
- [ ] Add layout/stride constraints; define explicit materialization and conversion steps.
- [ ] Keep static shape specialization as baseline.
- [ ] Design symbolic dimensions and constraint solving as a separate opt-in capability.
- [ ] Validate divisibility, rank, equality constraints, bounds, byte-size, stride, and workspace overflow.
- [ ] Fail or fall back explicitly when a constraint cannot be resolved.

**Acceptance:** every compiler-supported operator has positive/negative inference tests; unresolved shapes never silently become arbitrary sizes.

### T5.3 — Pass manager and optimization pipeline
- [ ] Define pass metadata: name, version, preconditions, postconditions, invariants, required analyses, and invalidated analyses.
- [ ] Implement pipeline registry, ordering constraints, pass groups, and debug presets.
- [ ] Preserve existing constant-fold, CSE, DCE, shape, layout, and fusion semantics where valid.
- [ ] Add canonicalization, safe algebraic simplification, decomposition, and side-effect-aware scheduling where justified.
- [ ] Add deterministic iteration/fixpoint bounds.
- [ ] Run graph validation at transform boundaries.
- [ ] Preserve an immutable reference clone for differential execution.
- [ ] Make failed passes leave the caller with a valid graph or an untouched original.

**Acceptance:** pass ordering is deterministic; every pass has unit, invariant, and negative tests; no unsafe mutation survives failure.

### T5.4 — Generalized fusion and kernel groups
- [ ] Define fusion groups with boundaries, internal nodes, dependencies, inputs, outputs, dtype, layout, device, and side effects.
- [ ] Implement legality checks for fan-out, aliasing, mutation, layout, shape, dtype, synchronization, and backend capability.
- [ ] Add extensible pattern registry rather than hard-coded conditional growth.
- [ ] Prioritize elementwise and activation chains; evaluate matmul/activation and normalization only after executable kernels exist.
- [ ] Keep reduction, transpose, synchronization, and effect boundaries unless a legal specialized implementation exists.
- [ ] Generate executable fused reference kernels before enabling optimization by default.
- [ ] Measure launch/dispatch reduction, memory traffic, workspace, register pressure where available, and latency.

**Acceptance:** fused results pass reference parity and benchmarks show when fusion helps and when it should be skipped.

### T5.5 — Kernel contract, lowering, and selection
- [ ] Define kernel metadata for op/pattern, dtype, shape, layout, strides, alignment, device, workspace, deterministic mode, and capability.
- [ ] Lower Graph IR into kernel invocations or kernel groups without binding Graph IR to vendor APIs.
- [ ] Validate input/output arguments and storage offsets before dispatch.
- [ ] Register kernels with stable identity/version and explicit precedence.
- [ ] Select kernels deterministically from actual invocation support.
- [ ] Integrate Pure Go reference, experimental SIMD, and OpenBLAS only for their documented coverage.
- [ ] Define workspace allocation, cancellation boundaries, synchronization, error propagation, and lifetime.
- [ ] Expose a safe explain-dispatch result.

**Acceptance:** every step in an execution plan names a kernel that can execute its concrete invocation; unsupported calls return explicit errors or permitted fallbacks.

### T5.6 — CPU kernel engineering and specialization
- [ ] Add shape-aware kernel selection for high-value operators.
- [ ] Improve memory locality, blocking/tiling, loop order, and allocation behavior for matmul and compute-heavy kernels.
- [ ] Integrate SIMD only behind safe ISA/build/runtime capability checks and scalar fallback.
- [ ] Integrate OpenBLAS only when total end-to-end cost, including staging/CGo and thread control, is competitive.
- [ ] Prevent oversubscription between Go workers and BLAS threads.
- [ ] Add small-input scalar thresholds based on measurements.
- [ ] Evaluate AOT/template specialization before adding JIT or native code generation.
- [ ] Preserve a normal CGO-free core build.

**Acceptance:** optimized kernels pass differential tests; dispatch evidence proves which kernel ran; benchmarks cover end-to-end cost and not only vendor kernel time.

### T5.7 — Dependency-aware execution planner
- [ ] Define execution step dependencies, arguments, outputs, kernel identity, workspace, device, stream/queue, and side-effect metadata.
- [ ] Keep serial plan execution as deterministic baseline.
- [ ] Add bounded parallel scheduling for independent nodes.
- [ ] Use explicit worker, queue, memory, and device limits.
- [ ] Add cancellation and failure propagation.
- [ ] Preserve side-effect ordering and synchronization constraints.
- [ ] Add explain plan with critical path, backend decisions, and fallback reasons.

**Acceptance:** serial and parallel execution are equivalent within declared tolerance; scheduling never introduces unbounded goroutines or violates graph dependency.

### T5.8 — Memory planner and buffer lifetime
- [ ] Verify live-range analysis for fan-out, multiple outputs, side effects, aliasing, and asynchronous work.
- [ ] Include dtype, bytes, alignment, layout, device, workspace, and alias requirements in slot compatibility.
- [ ] Reuse storage only for non-overlapping lifetimes.
- [ ] Add memory-budget planning and explicit allocation failure behavior.
- [ ] Coordinate memory slots with backend completion events when asynchronous execution exists.
- [ ] Validate estimated peak bytes against runtime memory telemetry.
- [ ] Test cancellation, failure, cache eviction, and concurrent executions for leaks/use-after-release.

**Acceptance:** memory reuse is correctness-preserving and peak-memory estimates are measured against runtime behavior.

### T5.9 — Compile cache and autotuning
- [ ] Use semantic graph fingerprint, IR version, pass/compiler version, precision policy, compile options, backend/kernel identity, and device capability in cache identity.
- [ ] Exclude dynamic input data and parameters unless explicitly part of constant specialization.
- [ ] Define invalidation on IR, compiler, pass, kernel, backend, driver/runtime, and options changes.
- [ ] Bound cache by memory and entry count; make accounting and eviction deterministic and observable.
- [ ] Test concurrent Get/Put/Invalidate/Clear and plan lifetime.
- [ ] Add bounded autotuning candidates with warm-up and repeated timing.
- [ ] Store tuning results by hardware/backend/compiler fingerprint.
- [ ] Keep deterministic defaults and allow autotuning to be disabled.

**Acceptance:** no invalid plan reuse; autotuning results are reproducible and never reused for incompatible devices/backends.

### T5.10 — Runtime integration, profiling, and end-to-end validation
- [ ] Integrate compile/execute/cancel/close lifecycle with runtime sessions.
- [ ] Run supported graphs end-to-end through compiled execution.
- [ ] Compare compiled execution against cloned eager/reference graph.
- [ ] Record compile, dispatch, queue, kernel, transfer, synchronization, allocation, and workspace metrics.
- [ ] Separate compile overhead, cold-start, warm-up, and steady-state timing.
- [ ] Provide machine-readable profiler and explain-plan output.
- [ ] Ensure diagnostics do not expose model weights, inputs, or tensor values.
- [ ] Add graph corpus tests, property/fuzz tests, race tests, and stable benchmark suite.

**Acceptance:** graph workloads in the declared matrix compile and run correctly; compiled path is measured against eager/reference and shows explainable results.

### T5.11 — Compatibility and release
- [ ] Update `COMPILER.md`, `CORE_CONTRACTS.md`, architecture docs, and operator compatibility matrix.
- [ ] Document unsupported ops, dtypes, shapes, layouts, and backend paths.
- [ ] Add migration notes for breaking IR/API changes.
- [ ] Add required compiler tests to native CI and release verification.
- [ ] Keep public docs factual and free of planning-stage claims.

**Acceptance:** the compiler compatibility matrix is reproducible and matches code/tests on the release commit.

## 5. Dependencies and mapping

TASK_5 consumes TASK_4 tensor/numerical semantics. It enables TASK_6 model graph workloads, TASK_7 training execution, TASK_9 inference deployment, and TASK_12 performance measurement. Hardware-specific lowering remains experimental until actual device execution is separately proven.

## 6. Definition of Done

- [ ] Supported graph compiles and executes end-to-end.
- [ ] Every transform preserves graph invariants and observable semantics.
- [ ] Fused/optimized kernels pass differential correctness.
- [ ] Cache and planner pass concurrent/resource tests.
- [ ] Compiler/runtime profiling separates compile and execution cost.
- [ ] Native CI and compatibility documentation agree.
- [ ] Any performance claim includes reproducible baseline and environment.

## 7. Progress

| Area | Status | Evidence |
|---|---|---|
| Typed IR and validation | Existing baseline; audit required | COMPILER.md |
| Shape/dtype inference | Partial | COMPILER.md/operator schemas |
| Pass pipeline | Existing baseline; expand | COMPILER.md |
| Fusion | Limited patterns; expand | Fusion tests/benchmarks |
| Kernel lowering/selection | Partial | Compute backend contracts |
| Execution planning | Existing baseline; end-to-end proof required | Compile benchmarks |
| Memory planning | Existing baseline; validate | Memory planner tests |
| Cache/autotuning | Cache baseline; correctness audit required | Cache tests |
| Runtime compiled execution | Gap audit required | Eager/compiled parity |
| Performance validation | Ongoing | PERFORMANCE_BASELINES.md |

**Guardrail:** A graph pass or device placement contract is not proof of an executable optimized kernel.
