# Graph Exchange Compatibility Matrix

This guide is the published compatibility boundary for **graph**
exchange: importing executable graphs and model definitions from
ONNX, TensorFlow, and JAX/Flax into GoTorch, mapping them onto the
canonical `ONNXModel` form, executing them, and — for the supported
subset — lowering them to compiler IR. Checkpoint **weights-only**
conversion is a separate boundary covered by the checkpoint
migration sections of [Model Interoperability](MODEL_INTEROP.md);
converting weights never by itself claims graph or architecture
compatibility.

## How to read the statuses

Support is never a single blanket flag. Each format records five
independent statuses:

- **Parse** — the bounded parser accepts the bytes and rejects
  malformed input with stable errors under `ONNXLimits` budgets.
- **Map** — the source graph is converted into `ONNXModel` values,
  lowering layout and parameter conventions explicitly.
- **Execute** — the mapped graph runs under `ONNXExecutor` through
  the closed executable registry.
- **Parity** — outputs match the source framework's own eager
  outputs on pinned fixtures within the test tolerances.
- **Lower** — the mapped graph lowers to compiler IR
  (`LowerONNXModel`/`RunCompiledONNX`) and runs through
  `compiler.Session`.

A format can parse and map without executing (for example an
operator outside the closed registry), and can execute without
lowering (operators without a compiler IR op run only through the
explicit, reported executor fallback). Every row below names the
evidence for the statuses it claims: Go test names and the
TASK_42 audit records (T42.0 inventory, T42.1 ONNX expansion,
T42.2 TensorFlow, T42.3 JAX/Flax, T42.4 compiler lowering, T42.5
this guide). Machine-readable TASK_43 compatibility records
currently cover the TASK_41 quantization rows in code
(`Task41CompatibilityMatrix`); graph-format records are TASK_43
corpus work and are not claimed here — the evidence anchors in
this guide are the exact tests and audits behind each row.

## Format matrix

| Format (producer pinned) | Parse | Map | Execute | Parity | Lower | Dynamic shapes |
|---|---|---|---|---|---|---|
| ONNX protobuf (importer in-tree, no producer dependency) | IR 7..10, default opset 7..22, bounded limits, optional contained external data | builder/importer into `ONNXModel`; exporter back to protobuf | closed registry of 33 operators (see below) | per-operator golden tests and graph round-trips | 20 operators lower; others fail prescan before execution | symbolic declared dims accepted at parse/execute (runtime inference); lowering requires fully static shapes |
| TensorFlow frozen GraphDef (TensorFlow 2.22.0 tooling outside core) | bounded `tensorflow.GraphDef` parser | subset translation to `ONNXModel` (see TF table) | via `ONNXExecutor` | frozen MLP and NHWC CNN fixtures match eager TF outputs | only when every declared input shape is static | Placeholder `-1` dims accepted and executed with runtime shapes; lowering rejects them |
| TensorFlow frozen SavedModel (TF 2.22.0) | bounded `saved_model.pb` parser, signature selection | same frozen subset; signature keys become value names | via `ONNXExecutor` | frozen SavedModel fixture matches eager TF output | only when statically shaped | same as GraphDef |
| JAX/Flax StableHLO text (JAX 0.12.1 / Flax 0.12.12) | bounded MLIR-text lexer/parser for `func.func` modules | StableHLO subset translation (see StableHLO table); private calls inlined | via `ONNXExecutor` | eight JAX/Flax fixtures match eager outputs | static-only subset; ops without compiler IR (Max, ReduceMax, …) go through reported fallback | rejected at conversion (`?`/`*` dims) |
| MLX graphs | NO-GO | NO-GO | NO-GO | NO-GO | NO-GO | NO-GO — no loadable MLX runtime exists on the Windows x86_64 reference host; no claim is made and no MLX code runs in core |

External runtimes are never required at run time: TensorFlow and
JAX are used only by outside tooling to produce the pinned
artifacts above.

## ONNX operator, opset, and execution matrix

The importer accepts IR versions 7..10 and default-domain opsets
7..22; every node must use the default domain. The per-operator
opset/dtype table is canonical in
[Model Interoperability](MODEL_INTEROP.md#onnx-operator-coverage)
(`ValidateOperator` enforces it); this guide records the execution
grouping the table does not show:

- **Compute-kernel operators** (dispatched to the caller's
  `compute.Backend`): Add, Sub, Mul, Div, Neg, Exp, Log, Relu,
  Sigmoid, Tanh, Max, Min, ReduceSum, ReduceMean, MatMul
  (rank>=2 with batch broadcast), Transpose, Reshape, Softmax,
  Concat, Conv (2D NCHW; executor applies optional bias).
- **Executor-kernel operators** (Pure Go inside `ONNXExecutor`,
  backend-independent): Gemm, LogSoftmax, MaxPool, AveragePool,
  LayerNorm, Gelu, ReduceMax, ReduceMin.
- **QDQ/QOperator kernels**: QuantizeLinear, DequantizeLinear,
  DynamicQuantizeLinear, MatMulInteger, QLinearAdd.

That is 33 executable ONNX operators in total. Operators outside
the closed registry — control flow (`If`/`Loop`/`Scan`), custom
domains, sparse or string operators, `ConvTranspose`, and
QOperators beyond the selected set (for example `QLinearConv`) —
are rejected with stable diagnostics and never executed through a
hidden external process.

**Compiler lowering** accepts 20 of these operators directly:
Add, Sub, Mul, Div, Neg (decomposed to Mul by −1), Exp, Log, Relu,
Sigmoid, Tanh, MatMul, ReduceSum, ReduceMean, Transpose, Reshape,
Softmax, LogSoftmax (decomposed to Softmax then Log), Gemm
(decomposed to Transpose?/MatMul/Mul(alpha)?/Add(beta·C)?),
Concat, Conv. All other executable operators fail lowering at a
deterministic prescan — before any execution or state mutation —
with the full unsupported list on the lowering report, and run
only when the caller explicitly enables the reported executor
fallback.

## TensorFlow operator subset matrix

Only frozen graphs are accepted: variables must already be folded
to `Const` by TensorFlow tooling outside core. The whole graph
must stay inside the subset — an unsupported operator anywhere,
including dead branches, rejects the import before execution.

| TensorFlow op | ONNX mapping | Notes |
|---|---|---|
| Placeholder | graph input | dtype attr required; `-1` dims become runtime-shaped inputs |
| Const | initializer | `tensor_content` or repeated fields; materialized lazily at point of use |
| Identity | elided alias | signature renames propagate back to the producing node |
| NoOp | dropped | control dependencies are not values |
| MatMul | MatMul | `transpose_a/b` become Transpose nodes |
| BiasAdd | Add | NHWC broadcasts trailing; NCHW bias materialized as `[1,C,1,1]` |
| Add, AddV2, Sub, Mul, Div | Add, Sub, Mul, Div | |
| Neg, Exp, Log, Relu, Sigmoid, Tanh | same-named ONNX ops | |
| Conv2D | Conv | NHWC transposed to NCHW with filter permuted `[kh,kw,i,o]→[o,i,kh,kw]`; SAME padding made explicit, asymmetric SAME rejected |
| MaxPool, AvgPool | MaxPool, AveragePool | NHWC transposed; `count_include_pad=true` rejected for AvgPool |
| Softmax, LogSoftmax | Softmax, LogSoftmax | axis attr (default −1) |
| Reshape | Reshape | shape input must be a constant int64 tensor |
| Transpose | Transpose | perm attr; absent perm reverses axes (same in TF and ONNX) |
| ReduceMean, ReduceSum | ReduceMean, ReduceSum | axes constant input; keep_dims mapped |

Rejected TensorFlow surface includes variables and resources
(`VarHandleOp`, `ReadVariableOp`), partitioned calls
(`StatefulPartitionedCall`, `PartitionedCall`), control flow,
multi-output ports (port ≠ 0), custom ops, and string/complex/
quantized/resource dtypes. Standard `tf.saved_model.save` output
is therefore out of subset: export a frozen GraphDef first (see
migration below). Signature selection for frozen SavedModel
prefers an explicitly named signature, then `serving_default`,
then `default`, then the single remaining non-init signature;
signature input/output keys become the converted value names.

## StableHLO (JAX/Flax) operator subset matrix

The declared export path is textual StableHLO from
`jax.jit(fn).lower(...).as_text("stablehlo")` (JAX 0.12.1). The
binary `jax.export.serialize()` form is deliberately not claimed.

| StableHLO op | ONNX mapping | Notes |
|---|---|---|
| `stablehlo.constant` | initializer | dense nested lists, scalars, and hex forms decoded by element type |
| `stablehlo.add` / `stablehlo.subtract` / `stablehlo.multiply` / `stablehlo.divide` | Add / Sub / Mul / Div | |
| `stablehlo.maximum` / `stablehlo.minimum` | Max / Min | |
| `stablehlo.exponential` / `stablehlo.log` / `stablehlo.tanh` / `stablehlo.sqrt` / `stablehlo.negate` | Exp / Log / Tanh / Sqrt / Neg | |
| `stablehlo.dot_general` | MatMul | leading identity batch prefix, contracting = trailing (lhs) / leading (rhs) matrix dims, exactly one free dim per side |
| `stablehlo.broadcast_in_dim` | elided identity, or Reshape + Mul(ones) | decomposition because Expand is not in the executor |
| `stablehlo.reshape` | Reshape | result shape from the signature type |
| `stablehlo.transpose` | Transpose | `dims` attr (absent = reverse) |
| `stablehlo.concatenate` | Concat | `dim` attr, normalized positive |
| `stablehlo.reduce` (applies add/maximum/minimum) | ReduceSum / ReduceMax / ReduceMin | scalar constant init required (0 / −inf / +inf resp.) |
| `stablehlo.convolution` | Conv | layout derived from `dim_numbers` labels; groups=1, reverse=false, lhs_dilate=1, symmetric pads |
| `stablehlo.reduce_window` (maximum reducer) | MaxPool | rank-4 NHWC interpretation; generic-form props parsed |

Calls to private helper functions are inlined recursively (depth
bounded by `MaxDepth`), so JAX-decomposed patterns such as relu
(maximum with broadcast zero) and softmax/log-softmax
(reduce/subtract/exp/reduce/log) execute from their decomposed
ops — no fused-operator claim is made. Everything else —
`sine`, `slice`, `compare`, `select`, gather/scatter, dtype
`convert`, dynamic indexing, `while`/`if`, `custom_call`, and
multi-result calls — is rejected with the operator named.

## Dtype matrix

| Format | Parsed element types | Executable compute dtypes |
|---|---|---|
| ONNX | float32, float64, float16, bfloat16, bool, int8/16/32/64, uint8/16/32/64 (complex unsupported) | registry-gated per operator; float compute ops are float32/float64, QDQ/QOps use their declared quantized dtypes |
| TensorFlow | FLOAT, DOUBLE, INT32, UINT8, INT16, INT8, INT64, BOOL, BFLOAT16, HALF, UINT16, UINT32, UINT64 | same ONNX registry gating after mapping; integer tensors serve as initializers, axes, and shape inputs |
| StableHLO | f32, f64, f16, bf16, i1, i8/ui8, i16/ui16, i32/ui32, i64/ui64 | same ONNX registry gating after mapping |
| MLX | — | NO-GO on this host |

## Dynamic-shape matrix

| Path | Declared dynamic dims | Runtime execution | Compiler lowering |
|---|---|---|---|
| ONNX import → executor | symbolic dims (`dim_param`) accepted, not treated as concrete shapes | shapes inferred from actual input tensors | rejected: lowering requires fully static declared shapes |
| TensorFlow → ONNXModel → executor | Placeholder `-1` dims accepted, rank tracked internally | runtime shapes (dynamic-batch MLP fixture) | rejected unless every input is static (static-batch fixture lowers and matches) |
| StableHLO → ONNXModel → executor | `?`/`*` dims rejected at conversion | static shapes only | static shapes only; ops without compiler IR use reported fallback |
| MLX | — | NO-GO | NO-GO |

## Architecture and backend matrix

Graph exchange claims are operator-based, not
architecture-based: any graph whose operators stay inside the
closed registry executes, whatever architecture produced it.
Pinned parity fixtures cover MLP, CNN (NHWC convolution +
pooling), log-softmax, batched matmul, and transpose/reshape/
broadcast/concat computation shapes from JAX, Flax, and TensorFlow
sources. Decoder-only model assembly from checkpoints is a
separate contract (see the checkpoint assembly contract in
[Model Interoperability](MODEL_INTEROP.md)); ONNX graphs of such
models execute exactly when all their operators are in the closed
registry.

| Backend/path | Covers | Selection |
|---|---|---|
| Pure Go reference CPU backend | every compute-kernel operator (correctness baseline) | explicit `compute.Backend` argument to `NewONNXExecutor` |
| Other compute backends (SIMD/BLAS via the compute registry) | compute-kernel operators only, per-op capability negotiation | `NegotiateONNXCapabilities`; an unsupported invocation falls back explicitly to the Pure Go reference and increments `FallbackCount` — never silently, never on run failure |
| Executor-internal kernels | Gemm, LogSoftmax, pools, LayerNorm, Gelu, ReduceMax/Min, QDQ/QOps | backend-independent Pure Go in the executor |
| Compiler session | the 20 lowerable operators, static shapes only | `RunCompiledONNX` reuses compiler passes, memory planning, and kernel selection shared with nncompile |

Fixture parity evidence was measured on Windows AMD64 (the
primary platform); build and test coverage across Linux AMD64 and
Linux ARM64 follows the repository CI matrix (see
[Platform Support](PLATFORMS.md)). No performance claim is made
by this matrix.

## Conversion and migration guide

**ONNX.** Parse with `ParseONNX`/`ImportONNX` under explicit
`ONNXLimits`; external tensor data stays disabled unless the
caller opts in with containment and checksum rules (see the
external-data contract in
[Model Interoperability](MODEL_INTEROP.md)). Execute via
`ONNXExecutor`, or lower via `RunCompiledONNX` when the graph is
statically shaped and inside the lowering subset.

**TensorFlow.** Freezing happens outside core with TensorFlow
tooling, for example by capturing constants and converting
variables to constants, then:

```go
model, err := interop.ParseTFGraphDef(graphDefBytes, interop.DefaultONNXLimits(), nil)
```

Pass explicit output tensor names (e.g. `"add_1:0"`) when sink
inference is not the intended output set. For a frozen
SavedModel, use `ParseTFSavedModel`/`ImportTFSavedModel` with an
optional signature name. A standard `tf.saved_model.save` package
(varariables + partitioned call) will be rejected — that
rejection is the boundary working as declared, not a fallback
case.

**JAX/Flax.** Export outside core, then import the text:

```python
text = jax.jit(fn).lower(*examples).as_text("stablehlo")
```

```go
model, err := interop.ParseStableHLO([]byte(text), interop.DefaultONNXLimits(), "")
```

Parameters captured by the jitted function become initializers;
parameters passed as function arguments become graph inputs in
JAX pytree flattening order, so callers must supply them in that
order. Weights-only checkpoint conversion (Orbax/TF/PyTorch
checkpoint files) remains the TASK_40 boundary; importing a
checkpoint does not import its graph.

**MLX.** No conversion path is declared on this host. Do not
route MLX graphs through these APIs expecting support; reopen
only when a loadable MLX runtime exists for fixture production.

**Fallback semantics (all formats).** Compiler lowering never
falls back silently: unsupported operators fail at prescan with
the sorted list on the report before any execution, and executor
fallback runs only when the caller sets
`AllowExecutorFallback`, with `FallbackUsed`/`FallbackReason`
recorded on the report.

## Exact unsupported-case lists

**ONNX:** non-default domains; opsets outside 7..22 or IR outside
7..10; operators outside the 33-op closed registry (including
`If`/`Loop`/`Scan`, `ConvTranspose`, sparse/string ops, and
unselected QOperators such as `QLinearConv`); `Gemm transA`;
`Reshape allowzero=true`; `AveragePool count_include_pad`;
`Gelu approximate` other than `none`; `Conv auto_pad` other than
`NOTSET`; asymmetric conv pads; int4/uint4 quantization; external
data without opt-in/containment/checksum; dynamic shapes at
lowering.

**TensorFlow frozen subset:** any operator outside the TF table
above (including in dead branches); variables/resources and
partitioned calls; control flow; input ports other than 0;
string/complex/quantized/resource/variant dtypes; asymmetric
SAME padding; `AvgPool count_include_pad=true`; Conv/pool
without declared spatial input dims; Reshape with non-constant
shape input; dynamic shapes at lowering.

**StableHLO subset:** dynamic (`?`/`*`) tensor dims at entry;
any operator outside the StableHLO table; multi-result calls;
dot_general layouts outside the segment rules; grouped or
transposed convolution; asymmetric convolution pads;
reduce_window reducers other than maximum and non-rank-4
windows; reduce init values that are not the exact scalar
constants (0/−inf/+inf); unknown element types.

**MLX:** everything, on this host — declared NO-GO rather than
partial support.

## Evidence index

| Claim family | Evidence |
|---|---|
| ONNX parse bounds, limits, error taxonomy | ONNX importer tests (`onnx_test.go`, `onnx_compatibility_test.go`) |
| ONNX executable registry (33 ops) | `TestCompatibilityAuditOperatorMatrix`, per-operator executor tests in `onnx_execute_*_test.go` |
| Max/Min/ReduceMax/ReduceMin execution | `TestONNXExecutorMaxMinElementwise`, `TestONNXExecutorReduceMaxMin` |
| Compiler lowering prescan/fallback | `TestRunCompiledONNXParityWithExecutor`, `TestLowerONNXUnsupportedFailsBeforeExecution`, `TestLowerONNXDynamicShapeRejected` |
| TensorFlow frozen subset parity | `TestTFGraphDefMLPFrozenParity`, `TestTFGraphDefConvFrozenParity`, `TestTFSavedModelFrozenParity`, `TestTFGraphDefMLPStaticBatchCompilesAndMatches` (`src/interop/testdata/tensorflow-graph/`) |
| TensorFlow rejections | `TestTFSavedModelUnfrozenRejected`, `TestTFGraphDefUnsupportedErfRejected`, `TestTFGraphDefMalformedAndLimits`, `TestTFGraphDefCorruptInputsDoNotPanic` |
| StableHLO/JAX/Flax parity | `TestStableHLOMLPParity`, `TestStableHLOCNNParity`, `TestStableHLOLogSoftmaxParity`, `TestStableHLOMiscParity`, `TestStableHLOShapesParity`, `TestStableHLOBatchedMatMulParity`, `TestStableHLOFlaxMLPParity`, `TestStableHLOFlaxCNNParity` (`src/interop/testdata/jax-stablehlo/`) |
| StableHLO rejections & lowering boundary | `TestStableHLOUnsupportedSineRejected`, `TestStableHLODynamicShapeRejected`, `TestStableHLOMLPReportsExecutorFallbackWhenLowered`, `TestStableHLOMalformedAndLimits` |
| This matrix stays current | `TestGraphExchangeDocsMatchRegistries` fails when an operator is added to a registry/subset without a guide row |
| Backend negotiation/fallback counting | executor capability negotiation tests and the lifecycle contract linked from [Model Interoperability](MODEL_INTEROP.md) |
