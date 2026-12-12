# TASK 42 — ONNX & External-Framework Graph/Model Exchange

> **Status:** In progress — T42.0 audit, T42.1 (both tranches), T42.2 TensorFlow frozen-graph boundary, T42.3 JAX/Flax StableHLO boundary (MLX NO-GO deferred on this host), and T42.4 compiler lowering complete (see [T42.0 audit](../audit/TASK_42_AUDIT_T42.0.md), [T42.1 audit](../audit/TASK_42_AUDIT_T42.1.md), [T42.2 audit](../audit/TASK_42_AUDIT_T42.2.md), [T42.3 audit](../audit/TASK_42_AUDIT_T42.3.md), and [T42.4 audit](../audit/TASK_42_AUDIT_T42.4.md)); T42.5 remains planned. Broad framework compatibility is not claimed.
> **Target branch:** main
> **Proposed release checkpoint:** v1.2.0 (provisional).
> **Priority:** P1.
> **Dependencies:** TASK_5; TASK_6; TASK_11; TASK_14; TASK_24; TASK_29; TASK_33; TASK_38; TASK_39; TASK_40.

## 1. Objective

Expand graph and model exchange beyond the currently declared ONNX subset while keeping source-framework semantics explicit. Graph import is different from tensor checkpoint reading; graph parsing is different from executable operator support.

## 2. Existing ownership

- TASK_11 owns the current bounded ONNX import/export and operator parity boundary.
- TASK_5 owns GoTorch graph IR, compiler validation and execution planning.
- TASK_29/TASK_33 own selected neural-network and decoder lowering.
- TASK_40 owns external checkpoint conversion; this task owns graph/operator exchange semantics.
- External runtimes are optional test oracles/conversion tools, never mandatory core execution dependencies.

## 3. Work breakdown

### T42.0 — Graph exchange and operator capability audit

- [x] Inventory ONNX parser/exporter, opset bounds, shape inference, external tensor data, operator registry and execute-parity tests. (Evidence: [T42.0 audit](../audit/TASK_42_AUDIT_T42.0.md) §2 — importer IR 7..10/opset 7..22 with bounded limits, opt-in external data, exporter/builder round-trip, embedded-only artifact adapter, runtime shape inference in the executor, and the two distinct registries (25-operator compatibility matrix vs 18-operator closed executable registry) inventoried file:line.)
- [x] Map source-framework operators to GoTorch IR and compute kernels. (Evidence: audit §3 — per-operator mapping to existing nn/compute kernels for all parse-only candidates; compiler IR and nncompile lowering assessed, with the ONNX→compiler.OpType mapping identified as explicit T42.4 work rather than assumed string equality.)
- [x] Identify unsupported control flow, dynamic shapes, custom domains, sparse/quantized and stateful operators. (Evidence: audit §3 — enumerated unsupported classes with rejection points: If/Loop/Scan, non-default domains, sparse/string ops, QOperators beyond the selected three, dynamic dimensions at execution, non-2D conv/pool, arbitrary-axis concat, and the importer attribute rejections.)
- [x] Select exact model fixtures and source-framework/exporter versions. (Evidence: audit §4 — torch 2.12.0+cpu export verified unavailable without the pip `onnx` package (fixture strategy: Go-authored graphs + torch-eager reference values); TensorFlow 2.22.0 SavedModel and frozen GraphDef verified producible; JAX 0.12.1 export serialization blocked on missing `flatbuffers`; MLX runtime unavailable on this host (NO-GO/deferred).)

**Acceptance:** operator/opset gaps map to concrete implementations and tests, not protobuf parsing alone. (Evidence: audit §§3, 5 — tranche-1/tranche-2 operator selection tied to existing kernels and per-operator parity tests, with explicit GO/NO-GO per subtask.)

### T42.1 — ONNX opset and operator expansion

- [x] Extend only selected opset versions/operators with defined shape, dtype and layout semantics. (Evidence: [T42.1 audit](../audit/TASK_42_AUDIT_T42.1.md) §1 — tranche 1 only per T42.0 §5: Gemm (11+, rank-2, transA=0), Reshape (13+, allowzero=0), Transpose (13+), Softmax (11+), LogSoftmax (11+) added to the closed executable registry with defined shape rules, dtype sets, and allowed attributes. Tranche 2 operators remain parse-only.)
- [x] Add import, validation, export, execute and round-trip parity tests for each operator. (Evidence: audit §2 — `TestONNXExecutorGemm*`, `TestONNXExecutorReshape`, `TestONNXExecutorTranspose`, `TestONNXExecutorSoftmaxAndLogSoftmax`, and the Gemm→Softmax marshal/parse/execute round-trip with capability negotiation, all against manually computed expectations.)
- [x] Validate graph limits, external-data references, symbolic dimensions and unsupported attributes. (Evidence: existing importer limits/external-data containment and attribute validation retained; executor re-checks transA/allowzero/attribute allowlist, dynamic declared dimensions remain rejected at execution, and output-element gates apply to inferred shapes — audit §1/§3.)
- [x] Preserve atomic graph construction and stable unsupported diagnostics. (Evidence: builder/importer validation unchanged in structure; new operators reject unsupported attributes/dtypes/shapes with `ErrUnsupportedOperation`/`ErrUnsupportedDType`/`ErrInvalidArgument` before partial execution, covered by the tranche-1 rejection tests and the updated closed-registry rejection test now using Conv.)

**Acceptance:** every newly claimed operator/opset has pinned reference fixtures and execute parity; parse-only operators remain non-executable. (Evidence: audit §2 — fixtures are Go-authored graphs via the existing builder (per T42.0 §4 selection; pip `onnx` unavailable in this environment) with independently computed expected values. Tranche 2 (audit §4) subsequently landed Concat/Conv/MaxPool/AveragePool/LayerNorm/Gelu with the same parity pattern, so every float operator in the compatibility matrix is now executable at its declared opset/dtypes; operators outside the closed registry remain rejected.)

### T42.2 — TensorFlow graph export/import boundary

- [x] Select an exact SavedModel/GraphDef export subset or documented conversion-to-ONNX path. (Evidence: [T42.2 audit](../audit/TASK_42_AUDIT_T42.2.md) §1 — frozen GraphDef and frozen SavedModel meta-graphs only, converted to the canonical `ONNXModel` (`ParseTFGraphDef`/`ParseTFSavedModel` in `src/interop/tensorflow_convert.go`); operator/dtype subset enumerated, field numbers pinned from TF 2.22 descriptors.)
- [x] Define signatures, variables, resources, control-flow and layout semantics. (Evidence: audit §1–§2 — signature selection order and key→value renaming, NHWC↔NCHW transposition with filter permutation, explicit SAME padding, Identity elision with backward rename propagation, control-dependency dropping, device attr ignored for the CPU subset; variables/resources/control flow are outside the subset by definition.)
- [x] Keep TensorFlow/Python tooling optional and outside GoTorch core. (Evidence: parser/converter are pure Go over `pbReader` with `ONNXLimits` budgets; TF 2.22 was used only in the external venv to produce pinned fixtures under `src/interop/testdata/tensorflow-graph/`.)
- [x] Reject unsupported resource/stateful/custom operations. (Evidence: deterministic prescan over the whole graph rejects any operator outside the subset with sorted names before execution — `TestTFSavedModelUnfrozenRejected` on genuine `tf.saved_model.save` output and `TestTFGraphDefUnsupportedErfRejected`; audit §4.)

**Acceptance:** pinned exported graphs map to GoTorch IR with forward parity for the declared subset. (Evidence: audit §4 — frozen MLP and NHWC CNN GraphDefs and a frozen SavedModel match eager TF 2.22 outputs (`expected.json`) through `ONNXExecutor`; the statically-shaped MLP variant additionally lowers through T42.4 compiler IR with parity, `TestTFGraphDefMLPStaticBatchCompilesAndMatches`.)

### T42.3 — JAX/Flax and MLX graph/model exchange

- [x] Select exact serialization/export paths and model families; do not infer support from framework name. (Evidence: [T42.3 audit](../audit/TASK_42_AUDIT_T42.3.md) §1–§2 — declared path is textual StableHLO from `jax.jit(...).lower(...).as_text("stablehlo")` (JAX 0.12.1), resolving the T42.0 `flatbuffers` gate with no new dependency; binary `jax.export.serialize()` explicitly not claimed. Model families pinned: JAX MLP/CNN/log-softmax/batched-matmul and Flax Dense/Conv modules. MLX is NO-GO/deferred on this host (no loadable runtime, re-verified this session), so no MLX support is inferred from the name.)
- [x] Reuse TASK_40 for parameter/checkpoint conversion and TASK_39 for tensor containers. (Evidence: audit §4 — captured parameters become `ONNXModel` initializers through the shared tensor-container path (TASK_39); function-argument parameters become ordered graph inputs by JAX pytree flattening. Checkpoint-file conversion itself remains TASK_40's boundary and is not claimed here.)
- [x] Map layout, parameter names, positional encoding, fused operators and dtype semantics explicitly. (Evidence: audit §2/§4 — convolution layout derived from StableHLO `dim_numbers` labels, rank-4 `reduce_window` declared as NHWC pooling, broadcast decomposed via Reshape+Mul(ones), private-function calls inlined so JAX-decomposed relu/softmax map per-op without fused claims, element-type mapping table f32/f64/f16/bf16/i1..ui64 with float-only executable registry semantics. Positional encoding needs no special case: it decomposes to already-mapped ops.)
- [x] Keep platform-specific MLX behavior separate from portable Go core. (Evidence: no MLX code exists in core; MLX is documented NO-GO/deferred in audit §1 with the import-failure evidence — reopening requires a loadable MLX runtime, not a name-based claim.)

**Acceptance:** every declared source has pinned graph/weight fixtures, architecture mapping and independent parity. (Evidence: audit §6 — eight pinned StableHLO fixtures under `src/interop/testdata/jax-stablehlo/` (JAX MLP/CNN/log_softmax/misc/shapes/batched-matmul, Flax MLP/CNN) execute via `ONNXExecutor` with parity against eager JAX/Flax outputs; sine/dynamic-shape/malformed inputs rejected explicitly; supporting ONNX Max/Min/ReduceMax/ReduceMin registry additions carry their own parity tests.)

### T42.4 — Compiler lowering and execution integration

- [x] Lower imported graphs into canonical GoTorch IR with deterministic node/parameter mapping. (Evidence: [T42.4 audit](../audit/TASK_42_AUDIT_T42.4.md) §1–§2 — `LowerONNXModel` in `src/interop/onnx_lowering.go`: declared-order placeholders, initializer float constants snapshot, explicit OpOutput markers, per-node deterministic ValueMapping/NodeMapping verified across repeated lowerings in `TestRunCompiledONNXParityWithExecutor`.)
- [x] Reuse compiler passes and compute registry; do not create a second graph executor. (Evidence: `RunCompiledONNX` compiles through `compiler.Session` (LowerGraph passes, memory planning, kernel selection) shared with nncompile; no new executor was created — the pre-existing ONNXExecutor remains only as the explicit fallback path.)
- [x] Provide eager/reference fallback only when explicit, semantically valid and reported to callers. (Evidence: `ONNXLoweringOptions.AllowExecutorFallback` gates the ONNXExecutor fallback; `ONNXLoweringReport.FallbackUsed/FallbackReason` records it — covered by `TestLowerONNXUnsupportedFailsBeforeExecution`.)
- [x] Fail unsupported operators before partial execution/state mutation. (Evidence: prescan collects all non-lowerable operators into sorted `UnsupportedOps` and fails before graph construction/execution; dynamic declared shapes and non-constant Reshape shapes also fail at lowering — audit §2.)

**Acceptance:** supported imported graphs execute end-to-end with deterministic diagnostics and reference parity. (Evidence: audit §3 — compiled Gemm→Softmax and Conv→Reshape→Transpose chains match direct ONNXExecutor outputs; QLinearAdd graph fails lowering first and succeeds only via reported fallback.)

### T42.5 — Compatibility documentation

- [ ] Publish format, opset, operator, dtype, dynamic-shape, architecture and backend matrices.
- [ ] Add migration/conversion documentation and exact unsupported-case lists.
- [ ] Link every claim to TASK_43 evidence.

**Acceptance:** parser support, graph mapping, executable operator support and model parity remain separate statuses.

## 4. Non-goals

- Full TensorFlow or JAX runtime embedding.
- Complete ONNX opset coverage by default.
- Executing unsupported operators via hidden external processes.
- Treating weights-only conversion as graph or architecture compatibility.

## 5. Definition of Done

- [ ] Selected graph formats/operators have pinned specs and fixtures.
- [ ] Graph import/export/execute parity is proven for every claimed subset.
- [ ] Compiler integration reuses canonical GoTorch IR/runtime.
- [ ] External runtimes remain optional.
- [ ] Public claims match TASK_43 evidence.
