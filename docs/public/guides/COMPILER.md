# Compiler IR, validation, and pass contracts

This guide documents the current GoTorch compiler graph IR contract. It is descriptive of implemented behavior, not a claim that every operator or optimization is supported.

## IR schema (node/value/graph)

- **Graph**: named container with stable `GraphID`, insertion-ordered nodes/values, and constant value storage. IDs are stable within the graph lifetime and never reused.
- **Node**: stable `NodeID`, `Op` (`OpType`), ordered `Inputs []*Value`, ordered `Outputs []*Value`, and `Attrs map[string]any`.
- **Value**: stable `ValueID`, `DType`, `Shape []int64`, `From *Node` (producer, nil for external/placeholder inputs), and explicit `Device` placement.
- **Supported core op types currently declared**: `placeholder`, `constant`, `add`, `mul`, `matmul`, `relu`, `output`, plus the fused ops `fused_add_relu`, `fused_matmul_relu`, `fused_add_add`, `fused_mul_add`, `fused_mul_mul`, and `fused_elementwise_chain`. Unknown ops may be constructed only where APIs explicitly allow them, but validation/inference/execution support is limited to implemented contracts.
- `matmul` and `fused_matmul_relu` currently require rank-2 inputs. Batched/higher-rank matmul is not implemented and is rejected during inference/validation rather than lowered optimistically.

## IR versioning and serialization

- `compiler.IRVersion` is the current in-memory IR schema version and part of the compile-cache identity, so bumping it invalidates cached plans. `Graph.IRVersion()` exposes the schema version a graph conforms to.
- Additive operator registration is backward compatible for existing graphs and does not require a version bump. Removing or renaming an operator, changing an operator's arity/dtype/attribute semantics, or changing value identity requires a bump.
- There is no stable on-disk/wire serialized graph format yet. If serialization is added, it must include the IR version and explicit compatibility/rejection rules. Old/new version mismatch must fail explicitly.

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
- `InferNodeOutput` is a pure per-node function. `InferGraph` runs the same rules over a private graph clone and returns inferred metadata keyed by original value IDs without mutating the caller's graph. `AssignInferredOutputs` commits that metadata atomically after full inference and semantic validation, so a failed call leaves every output unchanged.
- Elementwise ops (`add`, `mul`, `fused_add_relu`, and the 3-input fused chains) require all inputs to have identical dtype and shape; the output matches them. `relu` and `output` are dtype/shape pass-through. `placeholder` and `constant` require output dtype/shape to be set explicitly.
- `matmul` and `fused_matmul_relu` infer `(M, K) @ (K, N) -> (M, N)`, require matching inner dimensions, and reject non-rank-2 inputs.
- Layout/stride: compiler saat ini mengasumsikan layout contiguous (`tensor.LayoutContiguous`) dan tidak melakukan inferensi/transformasi stride. Jika optimisasi layout ditambahkan, aturan inferensi layout/stride harus didefinisikan dan diuji. `layout_propagation` menegakkan asumsi ini dan menjalankan optimasi layout eksekusi (pengurangan live range melalui pengurangan urutan producer-konsumen); transformasi stride belum didukung.
- Dynamic shape belum didukung; dimensi negatif/dinamis ditolak secara eksplisit saat konstruksi/validasi. Broadcasting juga belum didukung; bentuk elementwise harus sama persis.

## Validation contract

`Graph.Validate()` checks structural graph safety: nil graph/node/value/output, duplicate IDs, unknown value references, empty op, no outputs, single-producer values, producer/input inconsistencies, DAG/cycle detection, negative dimensions, and shape element-count overflow. Errors include node/operator/value IDs and never include tensor data.

`ValidateWithArity()` adds known-operator contract checks: input/output count, known attribute types (`AttrSideEffect` must be bool), and per-operator dtype/shape/rank/output consistency when metadata is known. Unknown ops remain permissive for arity for backward compatibility.

`ValidateSemantics()` requires complete semantic metadata for known operators (known input/output dtype and shape) and validates the full operator contract. `InferGraph` runs structural/arity validation, infers outputs on a clone, then runs `ValidateSemantics()` on the inferred clone. `AssignInferredOutputs` commits only after both steps succeed. `NewExecutionPlan` requires `ValidateSemantics()` before planning. Memory planning validates and checks element-count and byte-size overflow before planning allocator slots.

## Lowering to execution plans

- `LowerGraph(g, selector, maxWorkers)` is the single-entry lowering path: it runs `AssignInferredOutputs`, then `NewExecutionPlan`. Use `NewExecutionPlan` directly only when the graph already has complete inferred metadata.
- `NewExecutionPlan` produces ordered `ExecutionStep`s with `ID`, `Op`, input/output value IDs, a `compute.KernelSpec` (`Operation`, `DType`, `Layout`), and the selected `compute.BackendKind`. It also records per-produced-value metadata (`Producer`, `Consumers`, `RefCount`, `IsOutput`, `Device`). Graph inputs are supplied at execution time and are not listed as produced values.
- `KernelSelector` is op-family-aware. The reference path covers every registered compiler op, including `placeholder`/`constant`/`output` markers and fused ops. SIMD only claims float32/float64 add/sub/mul/div/neg/relu/exp/log/sum/mean/matmul; BLAS only claims float32/float64 matmul. Unknown ops and unsupported dtype/backend combinations fail with `ErrUnsupportedBackend` instead of being lowered to a backend that cannot execute them. Concrete shape/storage compatibility is still revalidated at kernel dispatch.
- `DefaultBackendPreference` is reference-first for deterministic, portable behavior. Callers opt into optimized backends explicitly, for example `NewKernelSelector(compiler.BackendPreference{compute.BackendSIMD, compute.BackendBLAS, compute.BackendReference})`. A nil or empty preference uses the default.
- `ExecutionPlan.Steps()` returns defensive copies, including input/output ID slices, so callers cannot mutate an immutable plan.
- `ExecutionEngine` executes steps sequentially in plan order. The plan's `MaxWorkers` bound is exposed for parallel executors; the built-in engine keeps executor calls serial so non-thread-safe executors remain valid. `Outputs()` returns the value map from the last successful `Run`.

## CPU execution and eager fallback

- `CPUExecutor` implements `compiler.Executor` and dispatches compiled steps to real CPU backends through `compute.Registry`. It supports add/mul/matmul/relu, compute-supported primitive ops, fused add/mul/matmul-relu chains by decomposition, and placeholder/constant/output markers. Output tensors are allocated from plan metadata; constant tensors can be seeded with `LoadConstants`.
- `tensor.Tensor.Storage()` exposes the borrowed storage handle and base offset needed to construct `compute.Argument` for backend dispatch; callers must treat the handle as borrowed for the duration of the operation.
- `RunCPU`/`RunCPUWithSelector` lower, plan, and execute a graph on the default CPU registry. `RunCPUWithEagerFallback`/`RunCPUWithSelectorAndEagerFallback` try compiled CPU execution and fall back to `RunEager` only when lowering/compilation fails with `ErrUnsupportedOperation` or `ErrUnsupportedBackend`; other errors are returned explicitly.
- `RunEager` executes supported graphs node-by-node in topological insertion order without building an execution plan. It is a fallback/compatibility path, not a replacement for compiled execution contracts.

## Side effects and pass safety

- `AttrSideEffect` (`"side_effect"`, bool true) marks a node as side-effecting. Side-effect nodes must not be removed or reordered by optimization passes.
- Constant folding skips side-effect nodes. Dead-code elimination treats side-effect nodes as live roots.
- Passes must preserve graph validity and observable semantics for supported graphs.

## Diagnostics

Compiler pass diagnostics (`PassDiagnostic`) are data-safe: pass name, applied/changed/fallback, node counts, and reason string. They must not include tensor values or model parameters.

`ExecutionPlan.Explain()` returns a data-safe `PlanExplanation` (graph ID, max workers, per-step op/backend/input/output IDs). `ExecutionEngine.RunProfiled()` returns an `ExecutionProfile` with per-step and total execution duration.

## Compiler passes and optimization pipeline

Passes transform a graph in place and are executed by `RunPipeline` in a fixed order. Each pass documents its precondition, postcondition, and invariant. Callers that need the eager/reference (unoptimized) graph for correctness comparison should clone the graph with `Graph.Clone()` before running the pipeline and keep the clone as the reference.

### Default pass order

1. **shape_propagation** — propagates dtype/shape through the graph via `AssignInferredOutputs`.
   - Precondition: graph is structurally valid (`Validate`).
   - Postcondition: every known-operator output has a known dtype and shape.
   - Invariant: graph structure is not mutated; no tensor data is read or leaked; failed inference commits no partial metadata.
2. **constant_fold** — folds operations whose inputs are all constant values into a single constant node. Repeated until fixpoint.
   - Precondition: constant values are set on input values (`SetConstantValue`).
   - Postcondition: foldable constant operations are replaced by constant nodes, keeping the replacement at the folded node's topological position.
   - Invariant: side-effect nodes and `OpOutput` are never folded; arithmetic follows IEEE 754 float64 semantics (overflow yields `±Inf`, no wraparound); no tensor data in errors.
   - Foldable ops are `add`, `mul`, `matmul`, and `relu`. Unsupported operators are skipped (not errors) so fused/marker nodes can coexist with the pass. Matmul folding handles rank-2 matrices only (the lowering contract). Constant data length must equal the input element count; folded result length must equal the output element count; mismatches and unsupported shapes are explicit errors.
   - Diagnostics: `Changed` reflects the number of folded operations (the pass replaces one node with one node, so node counts stay equal).
3. **common_subexpression_elimination** — removes duplicate pure computations operating on the same inputs with the same attributes.
   - Precondition: shapes/dtypes known (run after `shape_propagation`).
   - Postcondition: no two live pure nodes compute identical expressions.
   - Invariant: only side-effect-free operators are eligible; aliasing is safe because values are immutable with a single producer; graph validity preserved.
4. **dead_code_elimination** — removes nodes that do not contribute to any output.
   - Precondition: graph structurally valid.
   - Postcondition: only live nodes (outputs, side-effect nodes, and their transitive producers) remain.
   - Invariant: side-effect nodes are treated as live roots and never removed.
5. **layout_propagation** — confirms the contiguous-only layout assumption and applies execution layout optimization.
   - Precondition: graph structurally valid.
   - Postcondition: no value requires a non-contiguous layout for supported operations; layout is fixed contiguous (`tensor.LayoutContiguous`). Node order may be reordered to keep producers adjacent to consumers while remaining topologically valid.
   - Invariant: graph structure (nodes/values/edges) is not mutated; no stride/storage transformation is performed; side-effect ordering is preserved.
6. **fusion** — fuses adjacent fusible node pairs (e.g. `add`+`relu`) into fused nodes.
   - Precondition: graph structurally valid; fused ops registered in the operator registry.
   - Postcondition: fusible adjacent pairs are combined where legal.
   - Invariant: `CanFuseNode` legality rules (single consumer, compatible dtype) are enforced; fused op arity/contract validated like any operator.

### Enabling/disabling passes

`PassConfig.Disabled` contains pass names that `RunPipeline` must skip. This is used for debugging and differential testing against the eager/reference path (the uncloned original graph).

### Constant folding precision and overflow

- All arithmetic is float64 using IEEE 754 semantics.
- Overflow in add/mul produces `±Inf` per IEEE 754; there is no integer-style wraparound because the IR is floating-point only.
- Folding is deterministic for a given graph and input constants.
- Errors include node/operator/value IDs and never include tensor data.

## Fusion, placement, and dispatch

### Fusion kinds and boundaries

Operators are classified by `FusionKindOf` into elementwise, activation, linear, reduction, transpose, sync, or unknown. `CanFuse` defines legal adjacent-pair fusions:

- `add` + `relu`, `add` + `add`, `add` + `mul` (elementwise chains)
- `mul` + `add`, `mul` + `mul`
- `matmul` + `relu` (activation after linear)

`IsFusionBoundary` marks reduction, transpose, and synchronization ops as fusion boundaries: they are never fused across because their semantics depend on full tensor layout or cross-element communication. `CanFuseNode` additionally rejects side-effect nodes and requires single-consumer, dtype-compatible input/output. Fused nodes are inserted at a dependency-derived position (after all producers, before all consumers) and the fused graph is revalidated.

### Placement policy

`Place` maps each graph node to a backend using `PlacementPolicy`:

- **Fallback**: `PlacementFallbackNever` (error if no adapter), `PlacementFallbackAllowed` (CPU fallback), `PlacementFallbackRequired` (error unless explicitly allowed).
- **Minimum coverage**: only `CoverageExperimental` and `CoverageParityVerified` qualify for adapter placement. `CoverageReference` is never treated as a physical GPU/TPU/NPU accelerator.
- **Device required**: adapters with no discovered devices are skipped when `RequireDevice` is true.
- Placement decisions and dispatch diagnostics (`DispatchDiagnostic`) are data-safe: operation metadata, backend identities, and reasons only — never tensor values or model parameters.

### Memory planning

`NewMemoryPlan` builds a memory plan from an execution plan using greedy interval-graph coloring on live ranges:

- Live ranges run from a produced value's producer step to the step of its last consumer (never released before the final consumer); externally owned placeholder inputs are live from first to last consumer.
- Values with overlapping live ranges receive different allocator slots; non-overlapping values may share a slot when the later value fits (size-aware buffer reuse, recorded via `ReuseFrom`).
- Values with alias constraints (views, shared tensors, externally owned memory) never share a slot; the plan reports `AliasViolation` when such sharing is planned.
- `PeakBytes` estimates concurrent memory usage at peak concurrency via live-range accounting; aggregate byte totals are overflow-checked against int64.
- The plan is rejected when built from an execution plan whose graph ID differs from the graph being planned.
- `TotalBytes` sums byte sizes using element count × element size (not rank).

### Compile cache

`CompileCache` stores compiled execution plans keyed by `CompileCacheKey` (graph ID, IR version, node/value counts, input/output dtypes/shapes, layout, backend kinds/names, compile options, max workers). Keys are structural metadata only — no tensor data. The cache supports `Get`, `Put`, `Invalidate`, `InvalidateGraph`, `Clear`, and size-bounded eviction (`maxBytes`).