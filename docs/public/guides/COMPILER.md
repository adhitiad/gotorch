# Compiler IR, validation, and pass contracts

This guide documents the current GoTorch compiler graph IR contract. It is descriptive of implemented behavior, not a claim that every operator or optimization is supported.

## IR schema (node/value/graph)

- **Graph**: named container with stable `GraphID`, insertion-ordered nodes/values, and constant value storage. IDs are stable within the graph lifetime and never reused.
- **Node**: stable `NodeID`, `Op` (`OpType`), ordered `Inputs []*Value`, ordered `Outputs []*Value`, and `Attrs map[string]any`.
- **Value**: stable `ValueID`, `DType`, `Shape []int64`, `From *Node` (producer, nil for external/placeholder inputs), and explicit `Device` placement.
- **Value kinds**: `Graph.ValueKind(id)` derives `input`, `constant`, `parameter`, `temporary`, `output`, or `mutable-state` with priority parameter > mutable-state > constant > output > input > temporary. `MarkParameter` and `MarkMutableState` set explicit marks that survive `Clone`; parameter marks are restricted to external inputs. Kinds are derived from structure, so they cannot drift after a transform.
- **Supported core op types currently declared**: `placeholder`, `constant`, `add`, `sub`, `mul`, `div`, `matmul`, `relu`, `sigmoid`, `tanh`, `exp`, `log`, `sqrt`, `sum`, `mean`, `sum_axes`, `mean_axes`, `transpose`, `reshape`, `conv2d`, `softmax`, `output`, plus the fused ops `fused_add_relu`, `fused_add_sigmoid`, `fused_matmul_relu`, `fused_add_add`, `fused_mul_add`, `fused_mul_mul`, and `fused_elementwise_chain`. Unknown ops may be constructed only where APIs explicitly allow them, but validation/inference/execution support is limited to implemented contracts. See the operator and backend compatibility matrix below for per-operator executable status.
- `matmul` and `fused_matmul_relu` accept rank>=2 inputs with broadcast-compatible batch dimensions and infer `(batch..., M, N)` outputs; rank-1 inputs are rejected.

## IR versioning and serialization

- `compiler.IRVersion` is the current in-memory IR schema version and part of the compile-cache identity, so bumping it invalidates cached plans. `Graph.IRVersion()` exposes the schema version a graph conforms to.
- Additive operator registration is backward compatible for existing graphs and does not require a version bump. Removing or renaming an operator, changing an operator's arity/dtype/attribute semantics, or changing value identity requires a bump.
- Serialized Graph IR format version 1 is a deterministic JSON envelope (`format`, `version`, `sha256`, `payload`) defined in [ADR-0017](../adr/0017-serialized-graph-ir.md). `MarshalIR`/`WriteIR` encode and `UnmarshalIR`/`ReadIR` decode; see "Serialized Graph IR" below. Version mismatch fails explicitly with `ErrUnsupportedSerializationVersion`.

### Serialized Graph IR

- The payload stores graph name, next node/value IDs, values (dtype name, shape, layout name, device, alias/parameter/mutable marks), nodes with typed attributes in sorted order, and constant values sorted by value ID. Encoding is deterministic: decode-then-encode is byte-identical, and node/value IDs plus next-ID counters are preserved (the decoded graph receives a fresh process-local `GraphID`).
- Integrity: the envelope carries the SHA-256 hex digest of the exact payload bytes, verified before interpretation. The digest detects corruption/tampering; it is not a signature.
- Strict, bounded decoding for untrusted input: unknown fields are rejected at every level, attribute values decode only into a whitelist of Go types, floats are encoded as decimal strings (Inf/NaN constants round-trip), and hard limits apply (`MaxSerializedGraphBytes`, node/value counts, shape rank, name/attribute string lengths, attributes per node, total constant elements). Duplicate IDs, unknown references, multiple producers, invalid dtype/layout/device values, and negative/overflowing shapes are rejected through the normal validation path.
- The derived `_constant_value` node attribute is not stored; the constant table is canonical and the attribute is rebuilt on decode. Attribute types outside the whitelist fail explicitly at encode time.
- Compatibility: the decoder is strict, so even additive payload fields require an `IRVersion` bump; removing/renaming operators or changing field meanings likewise requires a bump. There is no silent best-effort decode of other versions.

## Graph capture (symbolic tracing)

`compiler.Capture(name, fn)` records a computation into a new graph by running `fn` with a `*Tracer`. The tracer exposes supported operations: `Input`, `Add`, `Mul`, `MatMul`, `Relu`, `Output`, and `Apply` for a registered `OpType`. Each call appends one IR node; `Capture` then infers dtype/shape and validates the graph.

```go
g, err := compiler.Capture("mlp", func(t *compiler.Tracer) {
    x := t.Input(dtype.Float32, []int64{2, 3})
    w := t.Input(dtype.Float32, []int64{3, 4})
    t.Output(t.Relu(t.MatMul(x, w)))
})
if err != nil {
    log.Fatal(err)
}
```

Capture is symbolic: it records the operations written in `fn`; it does not intercept arbitrary eager tensor calls. It is single-threaded and must be used only inside the callback. Unsupported operators, values from another graph, nil inputs, arity violations, and inference failures return the first error and no graph. At least one `Output` is required. The result has inferred metadata and is ready for `NewExecutionPlan`.

## Operator registry and inference

- Known compiler-supported operators are registered in `compiler.OpSchema` (`LookupOpSchema`, `RegisteredOps`).
- Schema menyatakan arity input/output, aturan dtype, dan hook inferensi/validasi. Operator saat ini tidak melakukan implicit dtype promotion; input dtype harus kompatibel sesuai kontrak op.
- Generic schema fields (`SupportedDTypes`, `SameInputDType`, `SameOutputDTypeAs`, `AliasesInput`, `Deterministic`) and declared attribute types are enforced by `ValidateWithArity`/`ValidateSemantics`. `fused_ops` must list at least two registered operators. Compiler-owned attributes (`side_effect`, `fused_ops`, `_constant_value`) are rejected on operators that do not declare them; non-reserved extension attributes are allowed but must be deterministically renderable for fingerprinting. `AliasesInput` operators (`output`) produce alias-constrained values.
- `InferNodeOutput` is a pure per-node function. `InferGraph` runs the same rules over a private graph clone and returns inferred metadata keyed by original value IDs without mutating the caller's graph. `AssignInferredOutputs` commits that metadata atomically after full inference and semantic validation, so a failed call leaves every output unchanged.
- Elementwise ops (`add`, `sub`, `mul`, `div`, `fused_add_relu`, `fused_add_sigmoid`, and the 3-input fused chains) require all inputs to have identical dtype and broadcast-compatible shapes (right-aligned; dimensions equal or one is 1); the output shape is the broadcast result, matching the compute broadcast contract. `relu`, `sigmoid`, `tanh`, `exp`, `log`, `sqrt`, and `output` are dtype/shape pass-through. `placeholder` and `constant` require output dtype/shape to be set explicitly.
- `matmul` and `fused_matmul_relu` infer `(batch..., M, K) @ (batch..., K, N) -> (batch..., M, N)` with broadcast-compatible batch dimensions and matching inner dimensions; rank-1 inputs are rejected.
- Reductions: `sum`/`mean` reduce all elements to a rank-0 scalar; `sum_axes`/`mean_axes` reduce the `axes` attr (`[]int`, empty means all axes) with optional `keep_dims` bool. `transpose` permutes axes via the required `perm` attr; `reshape` requires an exact `shape` attr (no negative or `-1` dimensions; element counts must match); `conv2d` is NCHW cross-correlation over `stride`/`padding`/`dilation` (`[]int` pairs, defaulting to `[1,1]`/`[0,0]`/`[1,1]`) and `groups`; `softmax` normalizes over the optional `axis` attr (default last). All of these ops execute through reference compute kernels on the dispatch path — none are schema-only registrations.
- Layout/stride: setiap `Value` mendeklarasikan `Layout` secara eksplisit. Zero value (`LayoutInvalid`) diperlakukan sebagai contiguous sesuai kontrak saat ini (`Value.EffectiveLayout`), dan layout valid selain contiguous ditolak saat validasi IR. Kontrak materialisasi bersifat eksternal: pemanggil mematerialisasi input non-contiguous ke contiguous (mis. `tensor.Contiguous`) sebelum masuk graph; tidak ada node konversi di IR. Stride value contiguous diturunkan row-major dari shape. `layout_propagation` menegakkan asumsi ini dan menjalankan optimasi layout eksekusi (pengurangan live range melalui pengurangan urutan producer-konsumen); transformasi stride belum didukung.
- Dynamic shape belum didukung; dimensi negatif/dinamis ditolak secara eksplisit saat konstruksi/validasi. Broadcasting didukung untuk op elementwise; bentuk yang tidak kompatibel dan hasil broadcast yang overflow ditolak secara eksplisit.

### Operator and backend compatibility matrix

The table below is the supported compiler surface. `TestCompatibilityMatrixMatchesCode` derives the row set from `RegisteredOps()` and checks the reference/SIMD/BLAS claims against the compute coverage matrix, so the table cannot silently drift from the code. "Schema dtypes" are what inference accepts; "compiled execution" is narrower and is what lowering plus CPU dispatch actually run.

| Op | Graph schema dtypes | Compiled CPU execution | Eager (`RunEager`) | Constraints |
|---|---|---|---|---|
| `placeholder` | explicit, any valid dtype | marker passthrough | seeded input passthrough | output dtype/shape must be set explicitly; shape must be non-empty at `AddValue` |
| `constant` | explicit, any valid dtype | marker passthrough; constant materialization supports float32/float64 only | constant table; float32/float64 only | payload stored as float64 values in the graph constant table |
| `add` | numeric (integer, float16/bfloat16/float32/float64, complex) | reference float16/bfloat16/float32/float64; SIMD float32/float64 when output has at least 32 elements | reference kernels | same input dtype; broadcast-compatible shapes |
| `sub` | numeric (integer, float16/bfloat16/float32/float64, complex) | reference float16/bfloat16/float32/float64; SIMD float32/float64 when output has at least 32 elements | reference kernels | same input dtype; broadcast-compatible shapes |
| `mul` | numeric (integer, float16/bfloat16/float32/float64, complex) | reference float16/bfloat16/float32/float64; SIMD float32/float64 when output has at least 32 elements | reference kernels | same input dtype; broadcast-compatible shapes |
| `div` | numeric (integer, float16/bfloat16/float32/float64, complex) | reference float16/bfloat16/float32/float64; SIMD float32/float64 when output has at least 32 elements | reference kernels | same input dtype; broadcast-compatible shapes; division by zero follows kernel IEEE semantics |
| `matmul` | numeric (integer, float16/bfloat16/float32/float64, complex) | reference floats; BLAS float32/float64 rank-2 contiguous when M*N*K reaches 32768 (requires the `gotorch_blas` build tag and a configured library; otherwise dispatch falls back to reference); SIMD float32/float64 rank-2 contiguous when output has at least 32 elements and no BLAS kernel is selected | reference kernels | rank at least 2; broadcast batch dimensions; inner dimensions equal |
| `relu` | real numeric (integer and float) | reference floats; SIMD float32/float64 when output has at least 32 elements | reference kernels | integer dtypes pass schema but have no kernel coverage, so lowering fails explicitly |
| `sigmoid` | float16/bfloat16/float32/float64 | reference floats | reference kernels | element-wise logistic sigmoid; same shape and dtype as input |
| `tanh` | float16/bfloat16/float32/float64 | reference floats | reference kernels | element-wise hyperbolic tangent; same shape and dtype as input |
| `exp` | float16/bfloat16/float32/float64 | reference floats; SIMD float32/float64 when output has at least 32 elements | reference kernels | element-wise natural exponential; same shape and dtype as input |
| `log` | float16/bfloat16/float32/float64 | reference floats; SIMD float32/float64 when output has at least 32 elements | reference kernels | element-wise natural logarithm; same shape and dtype as input |
| `sqrt` | real numeric (integer and float) | reference floats only | reference kernels | integer dtypes pass schema but have no kernel coverage, so lowering fails explicitly; negative inputs follow kernel semantics |
| `output` | passthrough (same as input) | marker passthrough | passthrough | exactly one input and one output; terminal; alias-constrained |
| `sum` | float16/bfloat16/float32/float64 | reference floats; SIMD float32/float64 when output has at least 32 elements | reference kernels | reduces all elements to a rank-0 scalar |
| `mean` | float16/bfloat16/float32/float64 | reference floats; SIMD float32/float64 when output has at least 32 elements | reference kernels | reduces all elements to a rank-0 scalar |
| `sum_axes` | float16/bfloat16/float32/float64 | reference floats | reference kernels | `axes` attr (`[]int`, empty means all axes); optional `keep_dims` |
| `mean_axes` | float16/bfloat16/float32/float64 | reference floats | reference kernels | `axes` attr (`[]int`, empty means all axes); optional `keep_dims` |
| `transpose` | float16/bfloat16/float32/float64 | reference floats | reference kernels | `perm` attr required and must be a permutation of the input axes |
| `reshape` | float16/bfloat16/float32/float64 | reference floats | reference kernels | exact `shape` attr required; negative and `-1` dimensions rejected; element counts must match |
| `conv2d` | float16/bfloat16/float32/float64, same input dtype | reference floats | reference kernels | NCHW cross-correlation; `stride`/`padding`/`dilation` pair attrs and `groups` with defaults `[1,1]`, `[0,0]`, `[1,1]`, `1` |
| `softmax` | float16/bfloat16/float32/float64 | reference floats | reference kernels | optional `axis` attr, default last axis |
| `gather` | float32/float64 table plus int64 indices | reference via custom CPU executor | same custom kernel | rank-2 table only; output shape is the indices shape plus the table row dimension; out-of-range indices fail before allocation |
| `concat` | float16/bfloat16/float32/float64, same input dtype | reference floats | reference kernels | exactly two inputs; required `axis` attr (negative counts from the end); all dimensions except the axis must match, the axis dimension is summed |
| `fused_add_relu` | real numeric, same input dtype | reference floats | same fused kernel | computes relu(a+b); broadcast shapes |
| `fused_add_sigmoid` | float16/bfloat16/float32/float64, same input dtype | reference floats | same fused kernel | computes sigmoid(a+b); broadcast shapes |
| `fused_matmul_relu` | real numeric, same input dtype | reference floats | same fused kernel | computes relu(a@b); matmul shape rules |
| `fused_add_add` | numeric, same input dtype | reference floats | same fused kernel | computes (a+b)+c; broadcast shapes |
| `fused_mul_add` | numeric, same input dtype | reference floats | same fused kernel | computes (a*b)+c; broadcast shapes |
| `fused_mul_mul` | numeric, same input dtype | reference floats | same fused kernel | computes (a*b)*c; broadcast shapes |
| `fused_elementwise_chain` | numeric, same input dtype | reference floats | same fused kernel | computes (a+b)*c; broadcast shapes |

Unsupported surface, stated explicitly:

- **Operators**: any `OpType` not registered in the table (including compute-only kernel names such as `where`, `stack`, which have reference compute coverage but no compiler schema (the embedding-style row lookup is the separate `gather` op above, with its own schema and executor, and the two-input `concat` above is the schema op used to materialize contiguous KV tensors)) cannot be lowered; inference/lowering fail with an explicit unsupported/invalid error rather than a silent passthrough. Compute-only ops are reachable only through the `compute` package API or hand-built plans, not through graph lowering.
- **Dtypes**: `bool` participates only in placeholder/constant/output passthrough; it has no arithmetic schema. Integer and complex dtypes pass inference for `add`/`mul`/`matmul`/`relu` and the fused elementwise ops, but no CPU kernel coverage exists for them, so compiled lowering fails with `ErrUnsupportedBackend` and eager dispatch fails at the registry. There is no implicit dtype promotion anywhere in the graph contract.
- **Shapes**: dynamic and symbolic dimensions are unsupported; negative dimensions are rejected at construction/validation and `reshape` rejects `-1`. Rank-0 values arise only as reduction outputs, not as `AddValue` inputs.
- **Layouts**: graph values declare contiguous layout (zero value means contiguous); other valid layouts are rejected at IR validation and there is no layout-conversion node, so callers materialize inputs before entering the graph.
- **Devices and backends**: the documented compiled execution path (`CPUExecutor`, `Session`, `RunCPU`) is CPU-only. The SIMD backend additionally requires a `GOEXPERIMENT=simd` build and runtime CPU feature detection; the BLAS backend requires the `gotorch_blas` build tag and a configured library path. In builds without them, planning/dispatch falls back deterministically to the reference backend instead of failing. A GPU backend kind is selectable only in `gotorch_gpu` builds for non-CPU devices and is not part of the CPU execution path described here.

### Symbolic dimensions (design, not implemented)

Static shape specialization is the only supported mode today. The designed opt-in extension is separate from the default path: named symbolic dimensions distinct from static `int64` dimensions, a constraint solver over equality, divisibility, and bounds, and plan/cache keys computed from the resolved specialization. Inference either resolves a symbolic dimension from constraints or fails explicitly; it never silently substitutes an arbitrary size. Until that design is implemented, negative dimensions remain rejected.

## Validation contract

`Graph.Validate()` checks structural graph safety: nil graph/node/value/output, duplicate IDs, unknown value references, empty op, no outputs, single-producer values, producer/input inconsistencies, DAG/cycle detection, negative dimensions, and shape element-count overflow. Errors include node/operator/value IDs and never include tensor data.

`ValidateWithArity()` adds known-operator contract checks: input/output count, known attribute types (`AttrSideEffect` must be bool), and per-operator dtype/shape/rank/output consistency when metadata is known. Unknown ops remain permissive for arity for backward compatibility.

`ValidateSemantics()` requires complete semantic metadata for known operators (known input/output dtype and shape) and validates the full operator contract. `InferGraph` runs structural/arity validation, infers outputs on a clone, then runs `ValidateSemantics()` on the inferred clone. `AssignInferredOutputs` commits only after both steps succeed. `NewExecutionPlan` requires `ValidateSemantics()` before planning. Memory planning validates and checks element-count and byte-size overflow before planning allocator slots.

Producer/consumer and graph-output invariants are checked by `Validate()`: each value has at most one producer, a node cannot list the same output twice, an `OpOutput` node is terminal with exactly one input and one output, and one value cannot be marked by two output nodes. Parameter marks must reference external inputs; stale marks are rejected. Every structural pass validates the graph after mutation, and `RunPipeline` validates after every pass.

## Graph dump and fingerprint

- `Graph.Dump()` returns a deterministic debug dump with node/value IDs and metadata. Constant tensor payloads are never printed; a constant appears as present with its element count.
- `Graph.Fingerprint()` returns a `sha256:` structural digest. Value IDs are canonicalized by first use, so equivalent graphs built with different identity assignments match. It covers ordered nodes, typed attributes, inputs/outputs, dtype/shape/effective-layout/device/alias/constant presence, and derived value kind. Constant payload is excluded.
- The fingerprint is order-sensitive and covers the ordered graph, not an isomorphism-invariant canonical form. Unsupported attribute value types fail explicitly. It is an identity aid for diagnostics and caching, not a serialized IR format.

## Lowering to execution plans

- `LowerGraph(g, selector, maxWorkers)` is the single-entry lowering path: it runs `AssignInferredOutputs`, then `NewExecutionPlan`. Use `NewExecutionPlan` directly only when the graph already has complete inferred metadata.
- `NewExecutionPlan` produces ordered `ExecutionStep`s with `ID`, `Op`, input/output value IDs, a `compute.KernelSpec` (`Operation`, `DType`, `Layout`), and the selected `compute.BackendKind`. It also records per-produced-value metadata (`Producer`, `Consumers`, `RefCount`, `IsOutput`, `Device`). Graph inputs are supplied at execution time and are not listed as produced values.
- `KernelSelector` is coverage-driven. Reference claims only coverage-matrix Reference entries (including all fused ops) plus registered graph markers (`placeholder`/`constant`/`output`, which execute as passthroughs); SIMD claims only documented coverage (currently float32/float64 add/sub/mul contiguous) and, during planning, only when the actual output has at least 32 elements; BLAS claims only documented float32/float64 matmul coverage and, during planning, only when planned matmul work `M*N*K` reaches 32768, below which staging plus call/thread overhead is not competitive end-to-end. Unknown ops and unsupported dtype/backend combinations fail with `ErrUnsupportedBackend` instead of being lowered to a backend that cannot execute them. The public `Select` method is representative selection without a concrete shape; planning uses the actual output shape, and concrete shape/storage compatibility is still revalidated at kernel dispatch. `CPUExecutor` then honors the plan's backend preference first (`ExecuteWithBackendPreference`) with deterministic registry-precedence fallback.
- `DefaultBackendPreference` is reference-first for deterministic, portable behavior. Callers opt into optimized backends explicitly, for example `NewKernelSelector(compiler.BackendPreference{compute.BackendSIMD, compute.BackendBLAS, compute.BackendReference})`. A nil or empty preference uses the default.
- Every step also carries a `KernelMetadata` contract: fusion pattern ID (empty for plain ops), compute operation, dtype, layout, output shape and derived contiguous strides, element alignment, execution device, estimated reference workspace (blocked row-accumulator bytes for matmul, zero for elementwise), schema determinism, selected backend with capability label, and coverage-matrix status. `ExecutionPlan.KernelInvocations()` projects steps into explicit kernel invocations (step, op, metadata, value bindings, backend) without binding Graph IR to any vendor API — backend choice enters only through `compute.BackendKind` and the selector.
- Every step also carries scheduler metadata planned at construction: `Dependencies` (producer steps of its inputs), `Dependents` (consumer steps of its outputs), `Queue` (device stream key), and `SideEffects` (originating node had the side-effect attribute). `ExecutionPlan.Steps()` returns defensive copies, including input/output/dependency ID slices and kernel metadata slices, so callers cannot mutate an immutable plan. `ValueInfo` also records each produced value's effective `Layout`.
- `ExecutionEngine.Run` executes steps sequentially in plan order and remains the deterministic baseline for executors that are not concurrency-safe. `ExecutionEngine.RunParallel` instead schedules independent steps in bounded waves: at most the plan's `MaxWorkers` executor calls run concurrently, ready bookkeeping is `O(number of steps)`, side-effect steps keep their relative plan order through explicit scheduling edges, cancellation stops new groups and cancels in-flight work through a derived context, and the first failure (in plan order within its group) is returned wrapped with step context while dependents never start. `RunParallel` requires a concurrency-safe `Executor`; `CPUExecutor` qualifies once `LoadConstants` has finished. `Outputs()` returns the value map from the last successful run.

## CPU execution and eager fallback

- `CPUExecutor` implements `compiler.Executor` and dispatches compiled steps to real CPU backends through `compute.Registry`. It supports add/mul/matmul/relu, compute-supported primitive ops, all fused ops as single fused reference kernels, and placeholder/constant/output markers. Before dispatch it validates produced-tensor metadata against the plan and validates every `compute.Argument` (metadata, storage offset, and strided byte span) plus the `KernelSpec` via `ValidateKernelArguments`; failures are returned with step context and no kernel runs. Output tensors are allocated from plan metadata; constant tensors can be seeded with `LoadConstants`.
- `tensor.Tensor.Storage()` exposes the borrowed storage handle and base offset needed to construct `compute.Argument` for backend dispatch; callers must treat the handle as borrowed for the duration of the operation.
- `RunCPU`/`RunCPUWithSelector` lower, plan, and execute a graph on the default CPU registry. `RunCPUWithEagerFallback`/`RunCPUWithSelectorAndEagerFallback` try compiled CPU execution and fall back to `RunEager` only when lowering/compilation fails with `ErrUnsupportedOperation` or `ErrUnsupportedBackend`; other errors are returned explicitly.
- `RunEager` executes supported graphs node-by-node in topological insertion order without building an execution plan. It is a fallback/compatibility path, not a replacement for compiled execution contracts.

### Workspace, cancellation, synchronization, and lifetime

- Workspace is per-invocation kernel scratch (the reference matmul blocked row accumulator; zero for elementwise kernels). It lives only for the duration of one kernel `Execute` call and is never retained between steps. `ExecutionPlan.WorkspaceBytes()` reports the overflow-checked plan total, and `CPUExecutor.WithMaxWorkspaceBytes` rejects any step whose planned workspace exceeds the configured per-invocation budget before dispatch. Output/intermediate tensors allocated by the executor live until the step completes; graph outputs are then owned by the caller via the engine results.
- Cancellation boundaries are cooperative and explicit: the engine checks the context before each step and while sending step results, `CPUExecutor` checks before dispatch, and compute kernels check context periodically inside their chunked loops. Cancellation returns `context.Canceled` (wrapped, `errors.Is`-visible) and no further steps run; a running kernel is never preempted mid-element.
- Synchronization is step completion: a dependent step starts only after its producer `Execute` returns. Serial `Run` preserves plan order for everything; `RunParallel` preserves dependency order plus the relative order of side-effect steps, with at most `MaxWorkers` concurrent executor calls. Custom parallel executors using the plan `MaxWorkers` bound must preserve the same dependency rule.
- Errors propagate with step/node context and wrap their sentinel (`%w`), so `errors.Is`/`errors.As` keep working for cancellation, unsupported operations/backends, and invalid arguments. Unsupported concrete invocations (for example a strided input to a SIMD-preferred step) fall back deterministically through registry precedence instead of executing an incapable kernel.

### Explain dispatch

- `ExecutionPlan.ExplainDispatch()` returns a data-safe per-step explanation: operation/pattern, selected backend, capability label, coverage status, determinism, workspace bytes, plan-level support verdict, and reason. It never contains tensor values.
- `CPUExecutor.ExplainStep(step, inputs)` returns the registry `DispatchDecision` for the concrete tensors (including loser candidates) without executing, using the same backend preference as real dispatch.

## Side effects and pass safety

- `AttrSideEffect` (`"side_effect"`, bool true) marks a node as side-effecting. Side-effect nodes must not be removed or reordered by optimization passes.
- Constant folding skips side-effect nodes. Dead-code elimination treats side-effect nodes as live roots.
- Passes must preserve graph validity and observable semantics for supported graphs.

## Diagnostics

Compiler pass diagnostics (`PassDiagnostic`) are data-safe: pass name, applied/changed/fallback, node counts, and reason string. They must not include tensor values or model parameters.

`ExecutionPlan.Explain()` returns a data-safe `PlanExplanation` (graph ID, max workers, critical path, and per-step op/backend/input/output IDs with dependencies, dependents, queue, side-effect flag, workspace bytes, and backend fallback reason). `ExecutionEngine.RunProfiled()` returns an `ExecutionProfile` with per-step and total execution duration.

## Compiler passes and optimization pipeline

Passes transform a graph in place and are executed by `RunPipeline` in the order resolved from pass metadata ordering constraints. Each built-in pass registers structured metadata (`PassMetadata`: name, version, group, preconditions, postconditions, invariants, required analyses, invalidated analyses, and runs-before/runs-after constraints). Callers that need the eager/reference (unoptimized) graph for correctness comparison should clone the graph with `Graph.Clone()` before running the pipeline and keep the clone as the reference.

### Default pass order

1. **shape_propagation** — propagates dtype/shape through the graph via `AssignInferredOutputs`.
   - Precondition: graph is structurally valid (`Validate`).
   - Postcondition: every known-operator output has a known dtype and shape.
   - Invariant: graph structure is not mutated; no tensor data is read or leaked; failed inference commits no partial metadata.
2. **constant_fold** — folds operations whose inputs are all constant values into a single constant node. Repeated until fixpoint.
   - Precondition: constant values are set on input values (`SetConstantValue`).
   - Postcondition: foldable constant operations are replaced by constant nodes, keeping the replacement at the folded node's topological position.
   - Invariant: side-effect nodes and `OpOutput` are never folded; arithmetic follows IEEE 754 float64 semantics (overflow yields `±Inf`, no wraparound); no tensor data in errors.
   - Foldable ops are `add`, `mul`, `matmul`, and `relu`. Unsupported operators are skipped (not errors) so fused/marker nodes can coexist with the pass. Matmul folding handles batched shapes with broadcast batch dimensions. Constant data length must equal the input element count; folded result length must equal the output element count; mismatches and unsupported shapes are explicit errors.
   - Diagnostics: `Changed` reflects the number of folded operations (the pass replaces one node with one node, so node counts stay equal).
3. **common_subexpression_elimination** — removes duplicate pure computations operating on the same inputs with the same attributes.
   - Precondition: shapes/dtypes known (run after `shape_propagation`).
   - Postcondition: no two live pure nodes compute identical expressions.
   - Invariant: only side-effect-free operators are eligible; aliasing is safe because values are immutable with a single producer; graph validity preserved.
   - Canonicalization: redundant `relu(relu(x))` chains are rewritten to `relu(x)` before deduplication (ReLU is idempotent, including for NaN/Inf under the current kernel semantics); chains touching side-effect nodes are left untouched. No floating-point reassociation or identity simplification (such as `mul(x, 0)` or `add(x, 0)`) is performed, because `-0`/NaN/Inf edge cases make those rewrites unsafe in general.
4. **dead_code_elimination** — removes nodes that do not contribute to any output.
   - Precondition: graph structurally valid.
   - Postcondition: only live nodes (outputs, side-effect nodes, and their transitive producers) remain.
   - Invariant: side-effect nodes are treated as live roots and never removed.
5. **layout_propagation** — confirms the contiguous-only layout assumption and applies execution layout optimization.
   - Precondition: graph structurally valid.
   - Postcondition: no value requires a non-contiguous layout for supported operations; layout is fixed contiguous (`tensor.LayoutContiguous`). Node order may be reordered to keep producers adjacent to consumers while remaining topologically valid.
   - Invariant: graph structure (nodes/values/edges) is not mutated; no stride/storage transformation is performed; the relative order of side-effect nodes is preserved by an explicit scheduling chain (each side-effect node depends on the previous side-effect node in the original order).
6. **fusion** — fuses adjacent fusible node pairs (e.g. `add`+`relu`) into fused nodes.
   - Precondition: graph structurally valid; fused ops registered in the operator registry.
   - Postcondition: fusible adjacent pairs are combined where legal.
   - Invariant: `CanFuseNode` legality rules (single consumer, compatible dtype) are enforced; fused op arity/contract validated like any operator.

### Enabling/disabling passes

`PassConfig.Disabled` contains pass names that `RunPipeline` must skip. This is used for debugging and differential testing against the eager/reference path (the uncloned original graph). Unknown names in `Disabled` are rejected explicitly.

### Pass registry, groups, and presets

- `PassRegistry.Register` validates metadata and rejects duplicate names and pass/metadata name mismatches. `LookupPassMetadata` and `RegisteredPasses` expose the built-in metadata in resolved pipeline order; returned slices are defensive copies.
- `PassRegistry.ResolveNames` topologically sorts a selected pass set from `RunsBefore`/`RunsAfter` constraints. Registration order is the deterministic tie-breaker, cycles and unknown passes fail explicitly, and the built-in constraints reproduce `DefaultPassOrder`.
- Pass groups are `analysis` (`shape_propagation`), `simplification` (`constant_fold`, `common_subexpression_elimination`, `dead_code_elimination`), `layout` (`layout_propagation`), and `fusion` (`fusion`).
- `PassConfig.Preset` selects a debug starting set: `default` (all passes), `analysis-only`, `no-fusion`, or `reference` (no passes; the graph is returned unchanged). `PassPresetConfig` builds a validated config. `Disabled` is applied after the preset. A custom `PassConfig.Registry` replaces the built-in registry for that run.

### Fixpoint bounds and validation boundaries

- Constant folding and fusion iterate to a fixpoint. Each scan changes at most one node, so the scan count is deterministically bounded by the initial node count + 1; exceeding the bound returns an explicit error instead of looping without progress.
- Every structural transform validates the graph at its exit boundary: `RunPipeline` validates after each pass, and standalone constant fold, CSE, DCE, layout propagation, `FuseGraph`, and single `FuseNodes` calls validate before returning success. Invalid graphs therefore fail at the transform that produced them, before planning or execution.
- Fused operators dispatch directly to single fused reference kernels (`CPUExecutor`/eager, one dispatch per fused step). No graph-level decomposition pass is registered; generalized kernel-group decomposition belongs with the kernel-selection work rather than the default optimization pipeline.

### Failure atomicity and reference clones

- `RunPipeline` is transactional: it snapshots the graph before the first pass and restores the caller's original graph when any pass fails or leaves an invalid graph. Diagnostics collected up to the failure are still returned. The standalone pass entry points (`ConstantFold`, `EliminateDeadCode`, `FuseGraph`/`FuseNodes`, and the `Run*` pass functions) likewise restore the input graph on error instead of leaving a partially transformed graph behind.
- `RunPipelineWithReferenceClone` captures a deep clone of the graph before any pass runs and returns it as the immutable-by-convention reference for differential execution against the optimized graph. The pipeline never touches the returned clone; callers must treat it as read-only. Pointer holders captured before a restore should be re-looked-up by ID after a failed run.

### Constant folding precision and overflow

- All arithmetic is float64 using IEEE 754 semantics.
- Overflow in add/mul produces `±Inf` per IEEE 754; there is no integer-style wraparound because the IR is floating-point only.
- Folding is deterministic for a given graph and input constants.
- Errors include node/operator/value IDs and never include tensor data.

## Fusion, placement, and dispatch

### Fusion kinds and boundaries

Operators are classified by `FusionKindOf` into elementwise, activation, linear, reduction, transpose, sync, or unknown. Legal adjacent-pair fusions are defined by the fusion pattern registry (`FusionPatternRegistry`, `DefaultFusionPatterns`), not by hard-coded conditionals:

- `add` + `relu`, `add` + `add`, `add` + `mul` (elementwise chains)
- `mul` + `add`, `mul` + `mul`
- `matmul` + `relu` (activation after linear)

Each `FusionPattern` declares its fused op, fusion kind, shape rule (elementwise same-shape or batched matmul), and decomposition into primitive ops. New patterns are added by registering metadata; duplicate IDs/pairs and unregistered or circular decompositions are rejected.

`IsFusionBoundary` marks reduction, transpose, and synchronization ops as fusion boundaries: they are never fused across because their semantics depend on full tensor layout or cross-element communication. `CheckFusionLegality` evaluates every legality dimension explicitly — structure, registered pattern, fan-out, side effects, mutation and alias marks on the internal value, known dtype/shape compatibility, the contiguous layout contract, synchronization boundaries, and reference-backend capability for the pattern decomposition — and `CanFuseNode` is true exactly when the report is legal. `DescribeFusionGroup` exposes a candidate group's boundaries: internal nodes/values, external inputs/outputs, producer dependencies, external consumers, dtype, layout, device, and side-effect flag. Fused nodes are inserted at a dependency-derived position (after all producers, before all consumers) and the fused graph is revalidated.

Pattern selection is priority-ordered: elementwise and activation chains (`FusionPriorityElementwise`) are fused before matmul+activation (`FusionPriorityDeferred`), and `FusionGroups` uses the same order. No normalization patterns are registered because the IR has no normalization operators or executable kernels for them yet. Boundaries are retained by default at both levels: the registry rejects patterns whose first or second op is a boundary op, reduction/transpose/sync-kind patterns fail the synchronization legality check, and side-effect nodes remain unfusable — a legal specialized implementation would have to be added explicitly before any of those boundaries can be crossed.

All seven registered fused ops execute as single reference kernels in `compute` (`fused_add_relu`, `fused_add_sigmoid`, `fused_add_add`, `fused_mul_add`, `fused_mul_mul`, `fused_elementwise_chain`, `fused_matmul_relu`): elementwise patterns read each input once through broadcast and write only the final result (no intermediate tensor), and matmul+relu applies ReLU as an epilogue inside the matmul kernel. Measured on one Windows AMD64 host (AMD Ryzen 5 5600G, Go 1.27.4, `-benchtime=200ms`, median of 5, `CGO_ENABLED=0`): add+relu on 16384 float32 elements fused 2.06 ms/op with 196608 bytes-moved, 0 workspace-bytes, 68816 B/op and 74 allocs/op, versus unfused 3.35 ms/op with 327680 bytes-moved, 65536 workspace-bytes, 136160 B/op and 110 allocs/op; matmul+relu on 64x64 float32 fused 9.85 ms/op versus unfused 10.22 ms/op (matmul dominates, so the saving is small there). Register pressure is not measurable from portable Go benchmarks and is not claimed. Reproduce with `go test -run '^$' -bench 'Benchmark(Fused|Unfused)(AddRelu|MatMulRelu)Execution' -benchmem -benchtime=200ms -count=5 ./src/compiler/`.

### Eager vs compiled nn benchmarks (T29.5)

The `src/nncompile` benchmarks compare eager `nn` tape execution against compiled execution of the lowered graphs on identical inputs, shapes, dtype (float64), and host (AMD Ryzen 5 5600G, Go 1.27.4, windows/amd64). "Steady-state" compiled execution uses `Session` (compile once, run repeatedly; each run still materializes graph constants); "RunCPU" lowers and runs per call. Compile time is measured separately (builder lowering + `Build` + `LowerGraph` per iteration, no execution). Allocation figures are Go `-benchmem` B/op and allocs/op per operation; `peak-heap-bytes` in raw output is a process-global sample and only comparable within one run. Plan peak bytes are the static `MemoryPlan.PeakBytes` of the compiled graph. Medians of 5 runs (`-benchtime=200ms`):

| Workload | Eager | Compiled steady (Session) | Compiled RunCPU (lower+run) | Compile only | Plan peak bytes |
|---|---|---|---|---|---|
| Linear+Sigmoid `[64,128]→256` | 3.27 ms/op, 4544656 B/op, 263 allocs | 7.78 ms/op, 4828141 B/op, 429 allocs | 8.55 ms/op, 5111193 B/op, 729 allocs | 2.91 ms/op, 2146655 B/op, 646 allocs | 524288 |
| Conv2D+ReLU `[2,16,28,28]→32ch` | 5.77 ms/op, 8872415 B/op, 323 allocs | 23.38 ms/op, 4541916 B/op, 434 allocs | 23.87 ms/op, 4603992 B/op, 763 allocs | — | 803072 |
| EncoderBlock `[2,16,64]` dim64 | 3.34 ms/op, 7356953 B/op, 3480 allocs | 12.87 ms/op, 6422196 B/op, 5291 allocs | 13.29 ms/op, 6938836 B/op, 8721 allocs | 1.32 ms/op, 2531800 B/op, 6873 allocs | 180224 |
| Linear+Sigmoid large `[256,1024]→1024` | 208.07 ms/op, 119602592 B/op, 317 allocs | 257.29 ms/op, 132494288 B/op, 430 allocs | — | — | 16777216 |

The pipeline-optimized encoder steady-state measured 14.39 ms/op with 5575000 B/op and 4891 allocs/op (plan peak 213000 bytes): fewer allocations than plain steady-state but slower on this host and shape, so no fusion latency benefit is claimed there. Overall on this host and build (reference backends, no BLAS tag) the compiled path is slower than eager tape execution at every measured size — by 2.4x–4.1x on the small workloads and 1.24x on the large matmul — because per-step dispatch/validation, generic staging, and per-run constant materialization dominate while eager `nn` calls optimized kernels directly. Compile time (1.3–2.9 ms for these graphs) is separate from steady-state execution and pays off only when a compiled graph is reused many times or fused/optimized. Reproduce with `go test -run '^$' -bench 'Benchmark(Eager|Compiled|Compile)' -benchmem -benchtime=200ms -count=5 ./src/nncompile/`.

#### Follow-up (2026-12-11): MemoryPlan slot reuse wired into CPUExecutor

The T29.4 evaluation deliberately left slot reuse unwired (the executor allocated a fresh tensor per step). It is now wired for the CPU path only: `CPUExecutor.WithMemoryPlan` leases per-slot heap storage for non-output, non-alias-constrained intermediates whose producer transitively depends on every consumer of the previous slot holder (the same precondition `MemoryPlan` uses when assigning slots, so it is also safe under `RunParallel`). Graph outputs and caller inputs are never leased, explicit GPU/TPU/NPU device placements and non-CPU backend kinds never lease, and any failed precondition falls back to the previous fresh allocation. `Session.Run` attaches the `MemoryPlan` produced by `Session.Compile`; `RunCPU` builds and attaches one per call (if planning fails, execution proceeds without reuse). A profitability gate keeps reuse off when the planner's reuse savings do not exceed the slot template cost, so small graphs keep the exact pre-reuse behavior. Tensor handles handed to the engine are independent retains over the pooled storage; dead intermediates in `ExecutionEngine.Outputs()` may therefore alias later values in the same slot (documented on `WithMemoryPlan`), while returned graph outputs never do.

Measured A/B in one process on the same host/build as the table above (medians of 5, `-benchtime=300ms`; `...NoSlotReuse` is the identical steady-state loop with `Memory` detached, i.e. fresh allocation per step): EncoderBlock `[2,16,64]` steady-state with reuse 13.24 ms/op, 5239378 B/op, 5442 allocs/op versus without reuse 13.21 ms/op, 5895189 B/op, 5256 allocs/op — allocation bytes drop 11% but latency is unchanged, because the remaining time is dominated by per-step dispatch/validation and reference-kernel staging through `io.ReaderAt`/`WriterAt` (confirmed by CPU profile: matmul/transpose staging and defer overhead lead, allocation zeroing is minor). Linear+Sigmoid steady-state is gated off (its planner reuse savings do not exceed template cost) and keeps the pre-reuse numbers. Reproduce with `go test -run '^$' -bench 'Benchmark(CompiledEncoderBlockSteadyState|CompiledEncoderBlockSteadyStateNoSlotReuse)' -benchmem -benchtime=300ms -count=5 ./src/nncompile/`. Slot reuse is therefore a memory/GC-pressure improvement, not a latency fix: the compiled path's 2x–6x latency gap to eager remains dominated by per-specialization compilation (decode steps) and per-step dispatch/validation plus elementwise staging in the reference kernels (steady state), and the "functional but not faster" classification below is unchanged.

Session-level template pool (2026-12-11): templates are no longer allocated per run. `Session` owns a shared `slotTemplatePool` keyed by (dtype, slot capacity, allocator slot) with lease tokens per (executor, slot, value), so concurrent runs and overlapping same-size slots never share live storage — contention falls back to fresh allocation, never to sharing. The pool is bounded by `SessionConfig.SlotPoolMaxBytes` (default 256 MiB; negative disables pooling) and closed on `Session.Stop` after in-flight runs drain; exceeding the budget falls back to fresh allocation, never an error. With a shared pool the profitability gate relaxes to any positive planner saving (template cost amortizes across runs); per-run owned pools (`RunCPU`, manual executors) keep the stricter gate. Measured on the encoder steady-state loop above (medians of 5): 3,048,048 B/op and 5178 allocs/op with the session pool versus 3,530,070 B/op and 5347 allocs/op with per-run templates (direct staging active in both) — about 0.48 MB and ~169 allocations saved per run, latency unchanged within noise. Reproduce with the same steady-state benchmarks in `src/nncompile`.

#### Follow-up (2026-12-11): direct slice staging in reference compute kernels

The staging cost named above is now attacked at its root for heap storage. `storage.DirectAccess` is a new optional interface (`DirectBytes() ([]byte, bool)`, borrowed-slice contract documented on the interface); only heap storage implements it today, and every other storage type keeps the exact `ReadAt`/`WriteAt` path. The reference backend's staged helpers (`readStageRaw`, `readStageFloats`, `writeStageFloats`), the contiguous elementwise kernel (direct output writes, guarded by a no-alias check against every input storage so in-place broadcast semantics of the copy path are preserved), the per-element generic helpers (`readFloatAt`/`readFloatElem`/`writeFloatAt`/`readIndexAt`), and the SIMD backend's staging helpers all try the direct slice first and fall back unchanged. Numerics are identical: the same decode/encode functions operate on the same bytes; differential tests compare heap (direct) against a `DirectAccess`-hiding wrapper (copy path) for elementwise, matmul, transpose, in-place broadcast aliasing, and released-storage failure.

Measured A/B on the same host/build (medians of 5; baseline is the identical tree with only `src/compute`+`src/storage` stashed, slot reuse active in both): EncoderBlock steady-state 10.80 ms/op, 3530070 B/op with direct staging vs 13.95 ms/op, 5239192 B/op without (−23% latency, −33% bytes); elementwise add float64 contiguous n=65536 0.94 ms/op, 544 B/op vs 1.52 ms/op, 1573410 B/op (−38%, staging copies eliminated); transpose float64 512x512 14.48 ms/op vs 21.84 ms/op (−34%); matmul float64 contiguous n=64 0.209 ms/op, 115088 B/op vs 0.249 ms/op, 213392 B/op (−16%, −46% bytes); strided-input add float64 n=65536 0.59 ms/op vs 8.11 ms/op (per-element `ReadAt` locking removed). Reproduce with `go test -run '^$' -bench 'BenchmarkCPU(Elementwise|MatMulReference|Transpose)' -benchmem -benchtime=200ms -count=5 ./src/compute/` and the encoder steady-state bench in `src/nncompile`. The compiled path remains slower than eager (dispatch/validation and per-specialization compilation still dominate at graph level, and decode still recompiled per step at the time of this measurement — superseded by the ADR-0022 bucketing follow-up below), so the classification below is unchanged; direct staging removes the staging component of that gap rather than the whole gap.

### Decoder session benchmarks and parity (T33.5)

Decoder parity is pinned at intermediate tensors, not only final logits (`src/nncompile/decoder_parity_t335_test.go`, `decoder_lowering_test.go`, `decoder_kv_test.go`): the embedding gather output is bitwise identical to eager (it is a copy), per-block outputs, the final hidden states, and per-layer KV state tensors match eager `ForwardWithKV` within 1e-9 relative for float64 and 1e-5 relative for float32 — the same tolerance the eager KV suites use. Shape coverage includes batch 1–3, single prefill, uneven chunks, token-by-token decode, and the test model's full `max_seq_len`. Layout contract: graph values declaring a non-contiguous layout are rejected with `ErrInvalidLayout` at validation/build, while runtime inputs supplied as strided views are read correctly by the reference kernels and produce the same contiguous outputs as the contiguous equivalent.

Measured on the same Windows AMD64 host (AMD Ryzen 5 5600G, Go 1.27.4, reference backends, no BLAS tag, medians of 5 at `-benchtime=200ms`, float64). "Decode step" compiled includes compiling the new static-shape specialization every token (the KV length grows each step); eager decode is one `ForwardWithKV` step with a fresh tape. Fallback/failure counts below are compiler-session profile totals for each whole benchmark loop (`failed-runs` stayed 0 everywhere; `plans-compiled` shows the per-step compile behavior directly).

| Workload | Eager | Compiled | Compile only | Plan peak bytes |
|---|---|---|---|---|
| Decode step, tiny 2-layer fixture | 0.89 ms/op, 2020410 B/op, 11189 allocs | 5.47 ms/op, 5302671 B/op, 41697 allocs (6.2x slower) | 4.07 ms/op, 4088138 B/op, 28239 allocs | 17088 |
| Prefill steady (cached graph), tiny | 0.84 ms/op, 1840676 B/op, 10694 allocs | 1.68 ms/op, 1282749 B/op, 13134 allocs (2.0x slower) | — | 5632 |
| Prefill steady (cached graph), sized 2-layer `[2,16,128]` | 21.2 ms/op, 69561708 B/op, 10819 allocs | 95.5 ms/op, 29177525 B/op, 13145 allocs (4.5x slower) | — | 1310720 |
| Pipeline optimization per new specialization | — | — | 2220 ms/op, 1592895600 B/op, 7223993 allocs | — |

No decoder workload measured a compiled benefit on this host and build, including the larger fixture where dispatch overhead should amortize best; the compiled decoder path is therefore classified **functional but not faster than eager** (about 2x–6x slower depending on the workload, dominated by per-specialization compilation on decode steps and per-step dispatch/validation on steady-state runs), and the pipeline remains opt-in for the reasons in the contract section below. Reproduce with `go test -run '^$' -bench 'Benchmark(CompileDecoder|CompiledDecoder|EagerDecoder)' -benchmem -benchtime=200ms -count=5 ./src/nncompile/`.

#### Follow-up (2026-12-11): bucketed KV capacity for decode steps (ADR-0022)

Per-token recompilation is removed by the bucketed static-shape contract in ADR-0022: decode graphs specialize on a power-of-two KV capacity instead of the exact length, the complete attention mask (causal + internal padding) becomes a per-step invocation input, and the session pads exact cached KV to capacity and repacks graph outputs back to exact length, keeping `KVState` canonical and exact. `DecoderSessionOptions.ExactShapes` restores the legacy per-length path. Measured on the tiny fixture (same host/build, medians of 5): compiled decode step ~2.5 ms/op with 5 plans compiled per ~100-step benchmark loop, versus 7.26 ms/op with plans-compiled == session-runs before bucketing; eager decode is ~1.0 ms/op on the same fixture. Bucketed and exact sessions produce bitwise-identical KV state and logits within tolerance on the tested float64/float32 fixtures, including across a bucket crossing (capacity 16 -> 32). The compiled path remains slower than eager, so the classification above is unchanged; what changed is that decode no longer recompiles per token.

### Decoder lowering contract (TASK_33 T33.1)

`src/nncompile` defines the contract that decoder lowering will consume, before any decoder operation itself is lowered. A `DecoderLoweringContract` pairs a `DecoderArchitectureSpec` (this revision accepts only the selected llama family: RMSNorm, SwiGLU, RoPE position, positive dimensions with `hidden = query_heads × head_dim`, KV heads dividing query heads, even head dimension, finite positive RoPE theta) with a `DecoderSpecialization` (batch, new-token length, total KV length, dtype, and whether an additive padding mask is an invocation input). Tensor roles are closed: `tokens`, `padding_mask`, `rope_cosine`, `rope_sine`, `parameter`, `kv_key`, `kv_value`, and `logits`. Invocation-time inputs are token ids (int64, created with `Builder.IndexInput`), the optional additive padding mask, RoPE cosine/sine slices for the new tokens, seeded parameters, and per-layer KV tensors when the specialization is a decode step (`kv_length > seq_len`); compile-time constants are reserved for values derived only from the specialization shapes (such as the causal mask that T33.2 lowering will generate), and logits are the graph output. Parameters are always seeded `ParameterInput` values — one per logical parameter name, with no separate `lm_head.weight` entry in tied mode — never graph constants, because snapshotting a full model into the graph constant table would materialize every parameter as float64 data. Shape specialization is part of the contract identity (`DecoderSpecialization.Key`): a different batch, sequence, or KV length requires a new contract and graph, never silent re-specialization of an existing builder, and lengths beyond the architecture maximum are rejected. `LowerInputs` validates the architecture, specialization, and the complete parameter set (names, dtypes, and shapes) before creating any graph value, so a failed call leaves the builder graph untouched and publishes no executable. This contract defines graph inputs only; embedding, RoPE, GQA attention, causal block, and LM head lowering follow in TASK_33 T33.2, and KV runtime integration in T33.3 — no decoder execution is claimed by the contract itself. T33.2 now implements that lowering for full-forward specializations: token embedding via the `gather` IR op (rank-2 table, int64 indices, bounds-checked before allocation), RoPE as a stacked-layout composition (swap halves by a constant 2×2 swap matmul, broadcast cosine/sine with a sign pattern), GQA by reshaping KV heads and broadcasting them to the query-head count, causal blocks and the tied or untied LM head as compositions of the existing builder operations, and explicit rejection of decode specializations on the full-forward entry point. T33.3 adds the KV path: per-layer KV graph inputs carry only the cached prefix (`kv_length − seq_len` positions), the new-token projections are concatenated behind them with the two-input `concat` IR op inside the graph, and the full per-layer key/value tensors are graph outputs for the next step. `CompiledDecoderSession` in `src/nncompile` owns the runtime side — it reuses `transformer.KVState` transactionally (state commits only on a fully successful step), validates the session's `generation.PrefixCacheKey` when one is supplied (a non-zero key must be proven), caches one compiled graph per static-shape specialization, and rejects padding masks on the KV path exactly like eager `ForwardWithKV`. The concatenation materializes ordinary contiguous K/V tensors; it is not a paged-attention kernel. T33.4 makes the default compiler pipeline opt-in for this runtime (`DecoderSessionOptions.Optimize`, default off): differential testing on a decode step graph shows constant folding has nothing to fold (no all-constant operations remain — shape-derived constants such as the causal mask always pair with runtime values, and all model parameters are seeded inputs, never graph constants, so parameter mutation between steps is observed by later steps), CSE eliminates duplicate computations, fusion fuses legal groups with identical outputs to the reference graph, and memory planning stays deterministic without reducing peak bytes on the tiny fixture. Enabling the pipeline costs roughly 1.5 s per newly compiled specialization on the two-layer test model at the original per-token specialization rate; bucketing (ADR-0022) amortizes that cost, but the pipeline remains off by default and reserved for workloads that reuse one shape many times; failures surface as step errors with explicit compiler-session profile counters, never as a silent eager fallback.

### Placement policy

`Place` maps each graph node to a backend using `PlacementPolicy`:

- **Fallback**: `PlacementFallbackNever` (error if no adapter), `PlacementFallbackAllowed` (CPU fallback), `PlacementFallbackRequired` (error unless explicitly allowed).
- **Minimum coverage**: only `CoverageExperimental` and `CoverageParityVerified` qualify for adapter placement. `CoverageReference` is never treated as a physical GPU/TPU/NPU accelerator.
- **Device required**: adapters with no discovered devices are skipped when `RequireDevice` is true.
- Placement decisions and dispatch diagnostics (`DispatchDiagnostic`) are data-safe: operation metadata, backend identities, and reasons only — never tensor values or model parameters.

### Memory planning

`NewMemoryPlan` builds a memory plan from an execution plan using greedy interval-graph coloring on live ranges:

- Live ranges run from a produced value's producer step to the step of its last consumer (never released before the final consumer, including fan-out to multiple consumers); externally owned placeholder inputs are live from first to last consumer. `ReleaseAfter(valueID)` returns the step whose completion releases the value.
- Values with overlapping live ranges receive different allocator slots. Reuse is permitted only when the previous value's last consumer is a transitive dependency ancestor of the new value's producer (so reuse is safe under both serial and parallel scheduling, not just plan-index order), the slot capacity covers the new value, and dtype, layout, device, alignment, and workspace requirements are all compatible (recorded via `ReuseFrom`). Graph outputs are never reused-overwritten.
- Values with alias constraints (views, shared tensors, externally owned memory) never share a slot; the plan reports `AliasViolation` when such sharing is planned.
- `PeakBytes` estimates concurrent memory usage at peak concurrency via live-range accounting; aggregate byte totals are overflow-checked against int64. `NewMemoryPlanWithBudget(g, plan, budgetBytes)` fails planning explicitly when the planned peak exceeds the budget (zero budget means unlimited). Peak estimates are validated against runtime heap telemetry in tests (observed allocation must stay within a documented sanity bound of the estimate); the estimate remains an upper bound on live value bytes, not a prediction of total process heap.
- There is no asynchronous backend execution today: kernel completion is the `Execute` return, and slot release is gated on the last consumer's completion event. A future async backend must delay slot release until its completion signal, not merely until dispatch.
- The plan is rejected when built from an execution plan whose graph ID differs from the graph being planned.
- `TotalBytes` sums byte sizes using element count × element size (not rank).

### Compile cache

`CompileCache` stores compiled execution plans keyed by `CompileCacheKey` (graph ID, IR version, node/value counts, input/output dtypes/shapes, layout, backend kinds/names, compile options, max workers). Keys are structural metadata only — no tensor data. The cache supports `Get`, `Put`, `Invalidate`, `InvalidateGraph`, `Clear`, and size-bounded eviction (`maxBytes`).

Semantic cache identity:

- `PutForGraph`/`GetForGraph`/`LowerGraphCached` key plans by semantic identity instead of raw graph ID: the graph fingerprint computed on an inferred clone (so pre- and post-inference graphs match), IR version, `CompilerVersion`, a fingerprint of the registered pass pipeline (name+version of every pass), precision policy, compile options, backend preference, kernel identities (name/version/precedence/backend of every registered kernel, or backend capability labels when no registry is given), device strings, layout, and max workers. Structurally equal graphs with different raw ID assignments therefore share one entry; `GetForGraph` returns a plan remapped to the target graph's value/node IDs.
- Dynamic input data and parameter payloads are never part of the identity. Constant payloads are included only when `CompileCacheOptions.IncludeConstants` is set (constant specialization), digested in canonical first-use order so ID-shuffled graphs still match.
- Identity components are derived purely from graph + options + registry on both sides, so callers must pass the same `CompileCacheOptions` to `PutForGraph` and `GetForGraph`; `LowerGraphCached` does this internally from its selector and worker arguments. Any change to IR version, compiler version, pass versions, kernel registrations, backend preference, precision policy, devices, or options produces a different key and therefore a miss rather than invalid reuse. `InvalidateFingerprint` and `InvalidateBackend` remove entries by semantic fingerprint or backend kind (e.g. after a backend/library change).
- Bounds are deterministic and observable: `NewCompileCacheWithLimits(maxBytes, maxEntries)` enforces both an estimated-byte budget (deterministic per-plan estimate, not Go heap size) and an entry-count limit. Eviction always removes the oldest-inserted entry first (FIFO by insertion sequence, never map-iteration order). `Stats()` reports entries, current/max bytes, max entries, and hit/miss/eviction/put counts. Legacy `Get`/`Put` keys (graph-ID based) remain supported; `NewCompileCache(maxBytes)` keeps its previous meaning (byte limit only).

Bounded autotuning:

- `Autotuner` evaluates at most 16 candidates, at most 10 warm-up calls and 25 measured repetitions per candidate (defaults 1 and 5), and picks the candidate with the smallest median duration (ties keep the earliest candidate). Candidates that error are disqualified. The zero value is disabled: `Tune` returns the deterministic default candidate (`Candidates[0]` if set, otherwise the reference/single-worker default) without measuring.
- `TuningStore` keeps results under `TuningFingerprint(hardwareID, candidate, compilerVersion, pipelineFingerprint)`. Lookup is exact-match only: a result measured on one hardware class, backend, worker count, compiler version, or pass pipeline is never reused for an incompatible combination. The store is bounded (`NewTuningStoreWithLimit`, default 1024 entries) with deterministic oldest-first eviction by insertion sequence, so long-lived processes cannot grow it without limit. `HardwareFingerprint()` identifies the host portably as GOOS/GOARCH/logical-processor count; callers with richer CPU information may construct their own hardware ID.

### Compiled sessions, runtime lifecycle, and profiling

- `Session` (`NewSession(SessionConfig)`) is a managed compile/execute/cancel/close lifecycle. It satisfies the `runtime.Component` interface structurally (`Name`/`Start`/`Stop`), so a session can be passed directly to `runtime.Manager` without an import cycle: `Start` creates the session-owned default CPU registry when none is configured, `Stop` closes the session and only the session-owned registry (caller-provided registries are never closed by the session), and both are idempotent. `Compile`/`Run` before `Start` or after `Stop` fail explicitly with `ErrInvalidState`.
- `Session.Compile` lowers a graph (through the session's semantic compile cache when configured) and builds its memory plan, returning a `CompiledGraph` with the plan, memory plan, plan explanation, fingerprint, measured compile duration, and cache-hit flag. `Session.Run` executes a compiled graph with a fresh executor/engine per call (safe for concurrent runs), honors context cancellation without exposing partial outputs, loads graph constants, and transfers ownership of output tensors to the caller.
- Per-run `ExecutionMetrics` record dispatches, total/kernel/sync time (sync is total minus kernel time, clamped at zero; on the parallel path kernel-time sum can exceed wall time), per-queue dispatch counts, workspace bytes (sum and peak), allocated output bytes, the memory-plan peak, and transfer bytes (zero on today's CPU-only path; non-CPU step bytes are counted when such steps exist). `Session.Profile()` separates timing stages explicitly: last/total compile time, cold start (first successful run), warm-up mean (the `WarmupRuns` runs after the first), steady-state median (runs after warm-up), and failed-run count. `Runs` counts every successful run; the duration samples used for the stage statistics are capped at the first 4096 recorded runs.
- Diagnostics are machine-readable and data-safe: `Session.ProfileJSON()` and `CompiledGraph.ExplainJSON()` emit JSON containing only metadata (ops, backends, queues, durations, byte counts, dependency structure) — never tensor values, model weights, or constant payloads. The `profiler` package's `Plan`/`Executor` reports remain the detailed per-step JSON surface and compose with any `compiler.Executor`.
- End-to-end validation corpus: `TestSessionCorpusCompiledVsEagerClone` runs the declared supported-graph matrix (elementwise chain, MLP matmul, broadcast add, transpose, sum-axes reduction, softmax, constant multiplication) through sessions and compares every output against eager execution of a cloned graph. `BenchmarkSessionCompile` and `BenchmarkSessionRunSteadyState` keep compile-stage and steady-state-execution costs separately measurable.