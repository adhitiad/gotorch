# Compiler IR, validation, and pass contracts

This guide documents the current GoTorch compiler graph IR contract. It is descriptive of implemented behavior, not a claim that every operator or optimization is supported.

## IR schema (node/value/graph)

- **Graph**: named container with stable `GraphID`, insertion-ordered nodes/values, and constant value storage. IDs are stable within the graph lifetime and never reused.
- **Node**: stable `NodeID`, `Op` (`OpType`), ordered `Inputs []*Value`, ordered `Outputs []*Value`, and `Attrs map[string]any`.
- **Value**: stable `ValueID`, `DType`, `Shape []int64`, `From *Node` (producer, nil for external/placeholder inputs), and explicit `Device` placement.
- **Supported core op types currently declared**: `placeholder`, `constant`, `add`, `mul`, `matmul`, `relu`, `output`. Unknown ops may be constructed only where APIs explicitly allow them, but validation/inference/execution support is limited to implemented contracts.

## IR versioning and serialization

- `compiler.IRVersion` is the current in-memory IR schema version.
- There is no stable on-disk/wire serialized graph format yet. If serialization is added, it must include IR version and explicit compatibility/rejection rules. Old/new version mismatch must fail explicitly.

## Operator registry and inference

- Known compiler-supported operators are registered in `compiler.OpSchema` (`LookupOpSchema`, `RegisteredOps`).
- Schema menyatakan arity input/output, aturan dtype, dan hook inferensi/validasi. Operator saat ini tidak melakukan implicit dtype promotion; input dtype harus kompatibel sesuai kontrak op.
- Shape/dtype inference dilakukan oleh `InferNodeOutput`/`InferGraph` berdasarkan registry. `InferGraph` memvalidasi semantik setelah inferensi.
- Layout/stride: compiler saat ini mengasumsikan layout contiguous (`tensor.LayoutContiguous`) dan tidak melakukan inferensi/transformasi stride. Jika optimisasi layout ditambahkan, aturan inferensi layout/stride harus didefinisikan dan diuji.
- Dynamic shape belum didukung; dimensi negatif/dinamis ditolak secara eksplisit saat konstruksi/validasi.

## Validation contract

`Graph.Validate()` checks structural graph safety: nil graph/node/value/output, duplicate IDs, unknown value references, empty op, no outputs, single-producer values, producer/input inconsistencies, DAG/cycle detection, negative dimensions, and shape element-count overflow. Errors include node/operator/value IDs and never include tensor data.

`ValidateWithArity()` adds known-operator contract checks: input/output count, known attribute types (`AttrSideEffect` must be bool), and per-operator dtype/shape/rank/output consistency when metadata is known. Unknown ops remain permissive for arity for backward compatibility.

`ValidateSemantics()` requires complete semantic metadata for known operators (known input/output dtype and shape) and validates the full operator contract. `InferGraph` runs structural/arity validation, infers outputs, then runs `ValidateSemantics()`. `NewExecutionPlan` requires `ValidateSemantics()` before planning. Memory planning validates and checks element-count and byte-size overflow before planning allocator slots.

## Side effects and pass safety

- `AttrSideEffect` (`"side_effect"`, bool true) marks a node as side-effecting. Side-effect nodes must not be removed or reordered by optimization passes.
- Constant folding skips side-effect nodes. Dead-code elimination treats side-effect nodes as live roots.
- Passes must preserve graph validity and observable semantics for supported graphs.

## Diagnostics

Compiler pass diagnostics (`PassDiagnostic`) are data-safe: pass name, applied/changed/fallback, node counts, and reason string. They must not include tensor values or model parameters.

## Compiler passes and optimization pipeline

Passes transform a graph in place and are executed by `RunPipeline` in a fixed order. Each pass documents its precondition, postcondition, and invariant. Callers that need the eager/reference (unoptimized) graph for correctness comparison should clone the graph with `Graph.Clone()` before running the pipeline and keep the clone as the reference.

### Default pass order

1. **shape_propagation** — propagates dtype/shape through the graph via `InferGraph`.
   - Precondition: graph is structurally valid (`Validate`).
   - Postcondition: every known-operator output has a known dtype and shape.
   - Invariant: graph structure is not mutated; no tensor data is read or leaked.
2. **constant_fold** — folds operations whose inputs are all constant values into a single constant node. Repeated until fixpoint.
   - Precondition: constant values are set on input values (`SetConstantValue`).
   - Postcondition: foldable constant operations are replaced by constant nodes.
   - Invariant: side-effect nodes and `OpOutput` are never folded; arithmetic follows IEEE 754 float64 semantics (overflow yields `±Inf`, no wraparound); no tensor data in errors.
3. **common_subexpression_elimination** — removes duplicate pure computations operating on the same inputs with the same attributes.
   - Precondition: shapes/dtypes known (run after `shape_propagation`).
   - Postcondition: no two live pure nodes compute identical expressions.
   - Invariant: only side-effect-free operators are eligible; aliasing is safe because values are immutable with a single producer; graph validity preserved.
4. **dead_code_elimination** — removes nodes that do not contribute to any output.
   - Precondition: graph structurally valid.
   - Postcondition: only live nodes (outputs, side-effect nodes, and their transitive producers) remain.
   - Invariant: side-effect nodes are treated as live roots and never removed.
5. **layout_propagation** — confirms the contiguous-only layout assumption.
   - Precondition: graph structurally valid.
   - Postcondition: no value requires non-contiguous layout; layout is fixed contiguous (`tensor.LayoutContiguous`).
   - Invariant: graph is not mutated; no stride/layout optimization is performed.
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

`IsFusionBoundary` marks reduction, transpose, and synchronization ops as fusion boundaries: they are never fused across because their semantics depend on full tensor layout or cross-element communication. `CanFuseNode` additionally rejects side-effect nodes and requires single-consumer, dtype-compatible input/output.

### Placement policy

`Place` maps each graph node to a backend using `PlacementPolicy`:

- **Fallback**: `PlacementFallbackNever` (error if no adapter), `PlacementFallbackAllowed` (CPU fallback), `PlacementFallbackRequired` (error unless explicitly allowed).
- **Minimum coverage**: only `CoverageExperimental` and `CoverageParityVerified` qualify for adapter placement. `CoverageReference` is never treated as a physical GPU/TPU/NPU accelerator.
- **Device required**: adapters with no discovered devices are skipped when `RequireDevice` is true.
- Placement decisions and dispatch diagnostics (`DispatchDiagnostic`) are data-safe: operation metadata, backend identities, and reasons only — never tensor values or model parameters.

### Memory planning

`NewMemoryPlan` builds a memory plan from an execution plan using greedy interval-graph coloring on live ranges:

- Values with overlapping live ranges receive different allocator slots.
- Non-overlapping values may share a slot (buffer reuse).
- `PeakBytes` estimates concurrent memory usage at peak concurrency.
- `AliasViolation` checks that no two simultaneously live, alias-constrained values share a mutable storage slot.
- `TotalBytes` sums byte sizes using element count × element size (not rank).

### Compile cache

`CompileCache` stores compiled execution plans keyed by `CompileCacheKey` (graph ID, IR version, node/value counts, input/output dtypes/shapes, layout, backend kinds/names, compile options, max workers). Keys are structural metadata only — no tensor data. The cache supports `Get`, `Put`, `Invalidate`, and size-bounded eviction (`maxBytes`).