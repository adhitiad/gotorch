# TASK 29 — Neural Network & Transformer Compiler Integration

> **Status:** Planned — documentation and acceptance specification only; no compiler integration is claimed.
> **Priority:** P1
> **Target branch:** `main`
> **Related:** [TASK.md](TASK.md) §3.2 · [ARCHITECTURE.md](../../public/guides/ARCHITECTURE.md) · [CORE_CONTRACTS.md](../../public/guides/CORE_CONTRACTS.md) · [TASK_7.md](TASK_7.md)

## 1. Problem statement

GoTorch has compiler graph/IR, validation, optimization, and execution-planning components. The remaining engineering question is how much of the existing `nn` and transformer execution path can be lowered into that compiler and run with semantics equivalent to the eager path.

This task is not a rewrite of the compiler and does not assume that all eager operations can be captured automatically. It must first define an explicit supported subset and preserve a clear fallback/error contract for unsupported nodes.

## 2. Goals

- Audit the actual compiler IR, execution engine, operator registry, and `nn` execution path.
- Define a typed lowering boundary from supported neural-network operations to compiler IR.
- Execute supported compiled graphs with eager/reference parity.
- Add transformer graph support incrementally, based on real model/operator coverage.
- Make unsupported operations, dynamic shapes, and fallback behavior explicit.

## 3. Checklist

### T29.0 — Compiler and model execution audit

- [x] Inventory graph IR nodes, validators, passes, fusion rules, execution plan, and runtime executor.
- [x] Inventory `nn` modules and transformer operations actually used by existing model implementations.
- [x] Identify which operations are explicitly traced/captured and which remain eager-only.
- [x] Record current shape, dtype, layout, mutation, aliasing, and autograd constraints.
- [x] Identify duplicate operator definitions or semantic mismatches between eager and compiler paths.

### T29.1 — Lowering contract

- [x] Define how each supported `nn` operation maps to typed compiler IR.
- [x] Preserve shape/dtype inference, broadcasting, layout, and error semantics.
- [x] Define parameter and constant ownership/lifetime across compilation and repeated execution.
- [x] Define dynamic-shape specialization and invalidation policy before implementing it.
- [x] Specify whether backward/training graphs are in scope; do not imply compiler-autograd integration unless verified.

### T29.2 — Neural-network lowering

- [x] Implement lowering for a minimal, explicitly selected set of stable `nn` layers.
- [x] Add parity tests against eager execution for outputs and parameter gradients where supported.
- [x] Cover repeated runs, input mutation, parameter updates, cancellation, and executor close.
- [x] Verify compiled execution does not retain stale tensors or mutable parameter snapshots.
- [x] Expose the supported operation matrix in documentation.

### T29.3 — Transformer lowering

- [x] Select a transformer block whose complete operator path is already supported by GoTorch.
- [x] Lower attention, normalization, positional encoding, feed-forward, and residual operations only where their underlying kernels exist.
- [x] Verify masks, causal semantics, shape variants, and dtype behavior.
- [x] Do not claim full transformer/model compilation from a partial block or synthetic graph.
- [x] Add an end-to-end compiled model fixture before broadening the support claim.

### T29.4 — Optimization and runtime

- [x] Add or extend graph fusion only where semantics and numerical parity are preserved.
- [x] Evaluate memory planning and buffer reuse with explicit lifetime/aliasing tests.
- [x] Verify graph validation rejects unsupported or malformed nodes before execution.
- [x] Ensure cancellation and runtime errors do not expose partially committed outputs.
- [x] Keep eager/reference fallback explicit; never silently claim a graph ran compiled when it fell back.

### T29.5 — Benchmark and documentation

- [ ] Compare eager and compiled execution on identical inputs, shapes, dtype, and hardware.
- [ ] Separate compile/setup time from steady-state execution.
- [ ] Report allocations and memory in addition to latency.
- [ ] Document the exact compiled subset, unsupported nodes, and fallback behavior.
- [ ] Run compiler, NN, model, and documentation test suites.

## 4. Non-goals

- Replacing the existing compiler IR without an audit.
- Automatic capture of every eager Go function.
- Claiming full PyTorch `torch.compile` parity.
- Treating a graph that only validates or produces an execution plan as proof of compiled model execution.
- Enabling accelerator kernels; physical GPU/TPU/NPU execution is outside this task.

## 5. Exit criteria

- At least one explicitly supported `nn` execution path lowers and executes through the compiler.
- Eager/compiled output parity passes for the declared matrix.
- Parameter, tensor, and executor lifetimes are correct across repeated runs.
- Unsupported graph operations fail or use a documented, observable fallback.
- Documentation and benchmarks distinguish compilation, execution, and fallback.

## 6. Evidence record

Record lowered operators, source paths, graph fixtures, eager/compiled parity, shapes/dtypes, benchmark commands, compile time, steady-state metrics, and CI evidence.

### T29.0 evidence — compiler and model execution audit (2026-12-10)

Audit of the actual implementations (`src/compiler`, `src/nn`, `src/transformer`, `src/compute` coverage), not of names. No production code changed.

**Compiler inventory.** `Graph`/`Node`/`Value` are typed, immutable-identity IR (`graph.go`): `OpType` constants cover placeholder, constant, add, mul, matmul, relu, output, sum/mean, sum_axes/mean_axes, transpose, reshape, conv2d, softmax (attrs: axes/keep_dims/perm/shape/axis/stride/padding/dilation/groups), plus fused ops registered in `op_registry.go` (fused_add_relu, fused_matmul_relu, fused_add_add, fused_mul_add, fused_mul_mul, fused_elementwise_chain) — 22 registered schemas total, each with inference + validation hooks and a determinism declaration. Validators come in three tiers: structural `Validate()` (DAG, single producer, no duplicate outputs, output-node invariants, negative dims, numel overflow), `ValidateWithArity()`/`ValidateSemantics()` (known-op arity, declared attribute types, dtype/shape contracts, complete metadata required). Inference (`infer.go`) is pure per node with right-aligned broadcast and overflow checks; `AssignInferredOutputs` commits atomically. `LowerGraph` = `AssignInferredOutputs` + `NewExecutionPlan`; the plan carries per-step `KernelSpec`/backend selection (coverage-driven selector; reference-first default; SIMD claims only documented coverage with ≥32 output elements; BLAS only rank-2 contiguous f32/f64 at M·N·K ≥ 32768), scheduler metadata (dependencies/dependents/queue/side-effects), and per-value metadata. Passes (default order): shape_propagation → constant_fold → common_subexpression_elimination → dead_code_elimination → layout_propagation → fusion, with fixpoint bounds, per-pass validation, and failure atomicity via snapshot/restore. Fusion patterns are exactly the six fused ops above, gated by `fusion_legality.go` (side-effect, mutation, and shape rules). Runtime executors: sequential `ExecutionEngine.Run`, bounded-wave `RunParallel` (requires concurrency-safe executor), `CPUExecutor` dispatching through the compute registry with plan-metadata validation before any kernel runs, and the explicit eager fallback `RunEager`/`RunCPUWithEagerFallback` (fallback only on `ErrUnsupportedOperation`/`ErrUnsupportedBackend` at lowering, and the fallback flag is returned to the caller).

**`nn`/transformer inventory (actual execution paths).** Ten stateful layer types execute on the core autograd Tape through `nn.Context`: Linear, Activation (relu/sigmoid/tanh/gelu/gelu_tanh/silu), Conv2D, Pool2D (max/avg), LayerNorm, RMSNorm, Dropout, MSELoss (none/mean/sum), CrossEntropyLoss, PackedLinear (forward-only leaf). Functional `nn` operations (29 registered `nn.*` custom ops, Backward-only) cover linear/matmul/bias-add/scale/concat-time/reshape/transpose/activations/softmax/log-softmax/norms/losses/conv/pool/embedding/rope/attention, plus wrappers delegating to core tape rules (Concat/Stack/Split/Where/Gather/Scatter/Solve and the factorizations). Transformer models (TokenEmbedding, LearnedPositionEmbedding, RotaryEmbedding, MultiHeadAttention, FeedForward/SwiGLU, Encoder/Decoder blocks and stacks, DecoderOnly/Encoder/EncoderDecoder models, LMHead tied/untied, QuantizedLinear) compose those primitives eagerly on the Tape; there is no nn-to-compiler lowering today (`NEURAL_NETWORKS.md` states this explicitly).

**Capture vs eager-only.** `compiler.Capture` is symbolic tracing: the `Tracer` exposes only `Input`, the convenience wrappers `Add`/`Mul`/`MatMul`/`Relu`/`Output`, and generic `Apply` for registered ops (`trace.go`). It does not intercept eager tensor calls, and no code path lowers an `nn.Module` into a graph — `nn` execution is entirely eager-on-Tape today. Everything reachable via `Tracer.Apply` for the 22 registered ops is capturable in principle; everything else (all other `nn` layers/ops) is eager-only until T29.2/T29.3 lower it explicitly.

**Constraints recorded.** Shapes are static only (dynamic/symbolic dims are a designed-but-unimplemented extension; negative dims and reshape `-1` are rejected; rank-0 values arise only as reduction outputs, and `AddValue` rejects empty shapes). Dtypes: no implicit promotion anywhere; the schema accepts numeric (incl. integer/complex) dtypes for arithmetic ops but compiled CPU execution covers floats only (plus int64 control leaves in `nn`), so integer/complex graphs pass inference yet fail lowering with `ErrUnsupportedBackend`. Layouts: graph values are contiguous-only (zero value = contiguous); non-contiguous inputs must be materialized by the caller before entering the graph; there is no layout-conversion node. Mutation/aliasing: values have exactly one producer; `output` is an alias-constrained passthrough; `AliasConstraint` protects externally owned values from allocator reuse; parameter/mutable marks (`MarkParameter` — external values only, `MarkMutableState`) exist on the IR value kind and survive clone/serialization. Autograd: compiler graphs are inference-only forward computations — there is no backward/training graph concept in the compiler today, and `nn` training gradients flow exclusively through Tape rules.

**Duplicate/mismatch findings.** (1) Operator names overlap across three layers with different contracts: compute kernels (`add`, `matmul`, `conv2d`, … in `compute`), compiler IR ops (same spellings, narrower dtype/shape surface, no bias/groups semantics differences for conv beyond attrs), and `nn.*` autograd custom ops (`nn.linear`, `nn.conv2d`, … with bias as a separate operand and grouped-conv absent) — lowering must map semantics, not names. (2) `nn.relu` vs compiler `relu` vs compute `OpReLU` agree on the forward function but only the `nn` variant carries a gradient rule. (3) Compiler `softmax` (axis attr, default last) vs `nn.softmax` custom op vs compute softmax: same forward math, different registration surfaces. (4) Eager fallback executes through the same compute kernels (`runEagerCompute`), so eager/compiled parity for the registered subset is structural rather than a separate implementation — but fallback is only observable via the returned flag, which T29.4 must keep honest. (5) `constant` payloads are `[]float64` in the graph table with float32/float64-only materialization, while `nn` parameters are owned `*nn.Parameter` tensors — the parameter ownership/lifetime contract for lowering is therefore a T29.1 decision still to make, not an existing mechanism.

### T29.1 evidence — lowering contract implemented as `src/nncompile` (2026-12-10)

The contract is realized as new code (not only prose) in `src/nncompile`, a leaf package importing `compiler`, `nn`, `tensor`, `dtype`, and `errs`, so `nn` and `compiler` remain decoupled and neither import graph changes. No existing `nn`/`compiler` behavior changes except one additive accessor (`nn.Activation.OpName`).

**Mapping (typed IR).** `Builder.Input` creates unproduced external values (the `Tracer.Input` pattern — no placeholder node), `ParameterInput` additionally applies `MarkParameter`, and `ConstantParameter` snapshots an `*nn.Parameter` into a graph `OpConstant` node's constant table (defensive copy, float32/float64 only). `Linear` lowers to transpose(weight) → matmul [→ add(bias)] with an explicit rank-2 input check mirroring eager `Linear.Forward`; `Activation` lowers only ReLU today and rejects Sigmoid/Tanh/GELU/GELUTanh/SiLU explicitly with `ErrUnsupportedOperation`; `BiasAdd`, `Add`, `Mul`, `MatMul`, `Relu`, `Softmax` (axis derived from the input rank at lowering time), and `Output` map to the correspondingly named IR ops. Inference and validation are inherited unchanged: `Build` requires at least one recorded output and runs `AssignInferredOutputs`, so broadcasting, dtype equality, shape inference, layout (contiguous-only), and error sentinels are exactly the compiler's. Lowering-time rejections recorded by test: non-float32/float64 input dtypes (`ErrUnsupportedDType`), dynamic/negative shapes (rejected by `AddValue`), non-rank-2 Linear inputs, and unsupported activation variants.

**Parameter and constant ownership.** Two explicit modes, never mixed in one graph: (a) constants — `ConstantParameter` copies the eager parameter's current values into the graph at lowering time; later eager `Parameter.Update` does not affect the compiled graph (pinned by test), and the constant is not marked as a parameter, so passes treat it as immutable; (b) seeded inputs — `ParameterInput` values are marked parameters (`IsParameter`/`ValueKindParameter` verified by test) and `SeedParameterInputs` borrows the parameter's current tensor per execution, so updates between runs are observed without recompilation. Tensor lifetime follows the existing contracts: snapshots owned by the builder/graph, seeded inputs borrowed from the caller, graph constants owned by the executor and released on close. Backward/training graphs are explicitly **out of scope**: lowered graphs are forward inference only; no compiler-autograd integration is implied or implemented.

**Dynamic-shape policy (defined before any implementation).** Static shapes only, as today: every `Input`/`ParameterInput` fixes its shape at lowering time, `AddValue` rejects negative/dynamic dimensions, and a graph is specialized to those shapes. A future symbolic-dimension extension (per `COMPILER.md`) must key plan/cache identity on the resolved specialization and invalidate by shape change loudly; until then, a differently-shaped input fails validation/inference rather than silently re-specializing. This stage implements no dynamic-shape support.

Commands (2026-12-10, `go1.27.4 windows/amd64`): `go test ./src/nncompile ./src/nn ./src/compiler -count=1` PASS (five contract tests: Linear with/without bias parity vs eager, constant-snapshot freeze, dtype/dynamic-shape rejections, rank-2 rejection, seeded-parameter parity + mark/kind, ReLU lowering with Sigmoid rejection); `go vet` and `gofmt -l` clean on touched packages.

### T29.2 evidence — neural-network lowering (2026-12-10)

Minimal explicitly selected set lowered in `src/nncompile` on top of the T29.1 contract, plus the compiler IR schemas needed to execute it. Forward inference only; gradient parity is out of scope by the T29.1 contract (no backward/training graph), so the "parameter gradients where supported" item is satisfied by the explicit non-support statement, not by gradient tests.

**Compiler IR additions.** Four unary ops registered with float16/bfloat16/float32/float64 schemas (`src/compiler/graph.go` constants, `op_registry.go` schemas reusing `inferPassThrough`/`validateUnaryPassthroughOp`): `sigmoid`, `tanh`, `exp`, `log`. Dispatch added in both execution paths (`cpu_executor.go` Execute switch and `isComputeOp`, `eager.go` `RunEager` case) onto the existing reference compute kernels of the same names. `docs/public/guides/COMPILER.md` gained one matrix row per new op (reference floats, no SIMD claim — the coverage matrix declares SIMD only for add/sub/mul) and the unsupported-surface note no longer lists `exp` as compute-only; `TestCompatibilityMatrixMatchesCode` derives the row set from `RegisteredOps()` and passes.

**Builder lowering (`src/nncompile/builder.go`).** `Conv2D`: `conv2d` node with symmetric stride/padding attrs `[s,s]`/`[p,p]`, dilation `[1,1]`, groups 1 (exactly eager `nn.Conv2D`, which has no dilation/groups), plus optional bias composed as reshape `[out]→[1,out,1,1]` + add; rank-4/NCHW, dtype, stride/padding, and channel checks fail at lowering. `Activation`: ReLU/Sigmoid/Tanh as direct IR ops; SiLU composed as `x*sigmoid(x)`; GELU-tanh composed as `0.5*x*(1+tanh(0.7978845608028654*(0.044715*x^3+x)))` in the same operation order as `nn.geluTanhForward`, using rank-1 scalar constants broadcast by IR elementwise rules; exact GELU (erf) rejected with `ErrUnsupportedOperation`. `Dropout`: identity lowering only for eval mode or probability 0 (matching eager, whose output aliases the input variable); training mode with probability > 0 rejected with `ErrUnsupportedOperation` because a static graph cannot draw a fresh RNG mask per forward — a frozen mask must never be silently presented as dropout. `Sigmoid`/`Tanh`/`Reshape`/`Transpose` also exposed as functional builder ops; `SupportedOps()` updated.

**Parity evidence (`src/nncompile/builder_t292_test.go`, float64 tolerance 1e-9 abs+rel unless noted).** Activation table vs eager for relu/sigmoid/tanh/silu/gelu_tanh on `{-2,-0.5,0,0.7,3}` plus float32 tanh within 1e-6; Conv2D with bias (in 2, out 3, kernel 3, stride 2, padding 1) and without bias parity vs eager; rank-3 and channel-mismatch Conv2D rejections; Dropout eval identity and p=0 train identity parity, train p>0 rejection. Known numerical note: compute sigmoid uses the naive `1/(1+exp(-x))` form while eager `nn` uses the stable branch; parity holds within tolerance on the tested range, and extreme tails follow the compute kernel's own overflow behavior (documented kernel semantics, not new lowering behavior).

**Lifecycle evidence.** Repeated runs of one graph are bit-identical; in-place input mutation (`tensor.Write`) between runs is observed; constant-mode parameter updates after lowering do not affect the compiled graph (snapshot frozen); seeded `ParameterInput` mode observes `Parameter.Update` between runs without re-lowering and matches eager after the update; a pre-cancelled context fails `RunCPU` with `context.Canceled` and nil outputs; a manually built plan/executor/engine run succeeds, the first run's output tensor remains readable by its owner after `CPUExecutor.Close()`, and a second run on the closed executor fails instead of reusing released constants (no stale tensor retention).

**Documentation.** Supported matrix exposed in `SupportedOps()`, the package contract comment, `docs/public/guides/COMPILER.md` (IR rows), and the four `docs/public/usage/{en,id,jp,zh}/nncompile.md` pages.

Commands (2026-12-10, `go1.27.4 windows/amd64`): `go test ./src/nncompile/ -count=1` PASS (T29.1 + T29.2 suites); `go test ./src/compiler/ ./src/nn/ ./src/compute/ -count=1` PASS; `go test ./...` PASS (all packages); `go vet ./...` and `gofmt -l .` clean; `powershell -File .github/scripts/validate-docs.ps1` PASS ("Validasi dokumentasi dan cakupan API lulus"); `CGO_ENABLED=0` cross-builds of `src/compiler` + `src/nncompile` for linux/amd64, linux/arm64, windows/amd64 PASS.

### T29.2 audit correction — CSE constant merging and chained lowering (2026-12-10)

Post-implementation audit of commit `e3016cc` found two load-bearing defects, both fixed and pinned by regression tests. This subsection is additive; it does not rewrite the T29.2 evidence above.

**Finding 1 (compiler CSE silently corrupts constants).** `RunCommonSubexpressionElimination` keyed nodes by op + input IDs + attrs. `OpConstant` nodes have no inputs and their value lives in the graph constant table, so *every* constant node produced the identical key `{constant, "", ""}` and all consumers were rewired to the first constant's value. The same applied to `OpPlaceholder` nodes (distinct external inputs merged). Reproduction: the composed GELU-tanh graph (four distinct scalar constants) executed correctly via `RunCPU` but produced wrong values after the default pipeline; disabling only `common_subexpression_elimination` restored parity, and enabling only that pass reproduced the corruption. This also affected any multi-constant graph (e.g. Linear weight+bias constants) run through the pipeline — pre-existing in the compiler, exposed by T29.2. Fix (`src/compiler/passes.go`): CSE now skips `OpConstant` and `OpPlaceholder` leaves entirely, and the key additionally includes output dtype/shape. Regression: `TestCSEPreservesDistinctConstants` (distinct constants and placeholders survive CSE; executed result `(x+2)+(x+3)` parity), plus `TestT292OptimizedPipelineParity` in nncompile (full default pipeline on the composed GELU-tanh graph).

**Finding 2 (chained lowering rejected valid compositions).** Graph node outputs carry `Invalid` dtype and nil shape until `AssignInferredOutputs` at `Build`, so a layer consuming another layer's output failed lowering-time metadata checks: Conv2D→GELU-tanh failed outright (scalar constants were created with `Invalid` dtype and rejected at Build), Conv2D→Conv2D and Linear→Linear failed rank/dtype checks. Fix (`src/nncompile/builder.go`): `apply`/`applyAttrs` now run `compiler.InferNodeOutput` per created node and commit dtype/shape immediately (preserving nil-vs-rank-0 distinction), so chained layers see real metadata; `geluTanh` additionally rejects non-float32/float64 dtypes and rank-0 inputs explicitly (rank-1 scalar constants would otherwise broadcast a scalar to rank-1). `ConstantParameter` no longer creates an orphan unproduced `AddValue` per constant (value was discarded; the constant now attaches directly to its node output), and its shape copy preserves rank-0. Regression: `TestT292ChainedLoweringParity` (Conv→GELU-tanh, Conv→Conv, Linear→Linear, Linear→SiLU vs chained eager).

**Additional audit coverage.** `TestUnaryActivationOpsExecution` pins the new `sigmoid`/`tanh`/`exp`/`log` schemas through both `RunCPU` and `RunEager` against closed-form math (the COMPILER.md matrix rows claim both paths). `TestT292GELUTanhFloat32Parity` pins float32 GELU-tanh parity within 1e-5 (scalar constants materialize as float32, unlike eager float64 math). `TestT292RepeatedRunsBitIdentical` upgrades the repeated-run claim to exact equality (`reflect.DeepEqual`), backing the earlier evidence wording. Residual noted, not changed: `Graph.Fingerprint` explicitly excludes constant payloads by documented design (`fingerprint.go`), so graphs differing only in constant values share a fingerprint; plans do not embed constants (executors load them from the graph), but compile-cache consumers should not treat fingerprint equality as value equality.

Commands (2026-12-10, `go1.27.4 windows/amd64`): `go test ./src/nncompile/ ./src/compiler/ ./src/nn/ ./src/compute/ -count=1` PASS; `go test ./...` PASS (all packages, exit 0); `go vet` and `gofmt -l` clean on touched packages; `validate-docs.ps1` PASS. `go test -race` could not link locally (host `zig cc` missing `synchronization` library); race coverage is CI-Linux per repo policy and was not claimed locally.

### T29.3 evidence — transformer lowering for one selected block (2026-12-10)

**Selected block: `transformer.EncoderBlock`** (self-attention → residual add → Norm1 → feed-forward → residual add → Norm2, exactly the eager order in `block.go`). Lowering lives in `src/nncompile/transformer.go` (`EncoderBlock`, `MultiHeadAttention`, `FeedForward`, `SwiGLU`, `Norm`, `LearnedPosition`) on top of T29.1/T29.2 builder methods. One additive accessor was added to `transformer` (`EncoderBlock.FeedForwardModule`, mirroring the T29.1 `Activation.OpName` precedent) because the block stores its feed-forward only as a func value. This is a **partial-block support claim only**: decoder blocks, full models/stacks, LM head, and token embedding are not lowered, and no full transformer/model compilation is claimed.

**New compiler IR ops (needed by normalization composition):** `sub`, `div`, `sqrt` registered in `src/compiler` (constants, schemas mirroring add/mul and relu respectively, dispatch in `CPUExecutor` + `isComputeOp` + `RunEager`) onto the existing reference compute kernels, with `COMPILER.md` matrix rows (sub carries the SIMD coverage claim; div/sqrt reference-only) and the unsupported-surface list updated. `TestSubDivSqrtExecution` pins all three through `RunCPU` and `RunEager`; `TestCompatibilityMatrixMatchesCode` passes over the enlarged registry.

**Lowering semantics (mirroring eager formulas exactly):** LayerNorm/RMSNorm composed from mean-over-last-axis (`mean_axes` keepDims), sub/mul/add, sqrt, div — `gamma*normed+beta` and `(gamma*x)/sqrt(mean(x²)+eps)` with eager association order, gamma/beta/eps as graph constants. Attention: q/k/v/o `nn.Linear` projections (non-`*nn.Linear` projectors rejected), reshape/transpose per head, scores `(Q·Kᵀ)/sqrt(headDim) + mask` with the additive `-Inf` mask built exactly like eager `attentionMask` (causal upper triangle and/or padding), softmax over the last axis, output projection. Learned positional encoding: sliced table constant `[1,L,D]` + add, exactly the gather-per-position eager result at static shapes. EncoderBlock composes the above in eager order.

**Explicit exclusions (rejected at lowering with `ErrUnsupportedOperation`, recorded by test):** RoPE-positioned attention (no slice/rotate IR operation exists to compose the even/odd pair rotation), GQA/MQA (`kvHeads != queryHeads`; no repeat-head IR operation), exact erf GELU feed-forward/blocks (no erf kernel), token embedding (no gather IR operation), decoder blocks and full models (not in this stage's selected set). A padding mask that blocks every key for some batch row is also rejected (`ErrInvalidArgument`): eager attention yields zero probabilities there while the compute softmax kernel yields NaN, so lowering silently would diverge.

**Parity evidence (`src/nncompile/builder_t293_test.go`, float64 tolerance 1e-9 abs+rel unless noted):** LayerNorm/RMSNorm vs eager on `[2,3,4]` plus feature-mismatch rejection; attention parity for plain, causal, padding, causal+padding, and cross-lengths (`Lq≠Lk`, distinct K/V) shapes; GQA/RoPE/all-padding/bad-mask-length rejections; FeedForward (gelu_tanh) and SwiGLU parity, exact-GELU rejection; **end-to-end fixture**: real `EncoderBlock` instances (LayerNorm+GELU-tanh with padding mask; RMSNorm+SwiGLU with causal attention) lowered whole and executed against eager `Block.Forward`; learned-position parity and over-length rejection; float32 encoder fixture parity within 1e-4 (dtype behavior verified without implicit promotion).

Commands (2026-12-10, `go1.27.4 windows/amd64`): `go test ./src/compiler/ ./src/nncompile/ ./src/transformer/ ./src/nn/ ./src/compute/ ./src/inference/ -count=1` PASS; `go test ./...` PASS (no FAIL lines); `go vet` and `gofmt -l` clean on touched packages; `validate-docs.ps1` PASS; `CGO_ENABLED=0 GOOS=linux GOARCH=arm64 go build` of compiler/nncompile/transformer PASS.

### T29.4 evidence — optimization and runtime hardening (2026-12-10)

**Fusion extension `fused_add_sigmoid` (semantics-preserving).** Added end-to-end mirroring `fused_add_relu`: compute kernel `OpFusedAddSigmoid` (single-pass broadcast elementwise in `fused_reference.go`, sigmoid formula identical to the staged reference), coverage declaration, compiler pattern/schema/`FusionKindOf` classification (sigmoid is no longer a fusion boundary), dispatch in `CPUExecutor` and `RunEager`, COMPILER.md matrix row (now seven fused ops). Parity: `TestReferenceFusedElementwiseParity/add_sigmoid{,_broadcast_f64}` in compute, `TestFusedAddSigmoidPipelineParity` in compiler (pipeline-formed fused node bit-identical to unfused on float64 through both `RunCPU` and `RunEager`), and `TestT294OptimizedLinearSigmoidFusion` in nncompile (lowered Linear+bias→Sigmoid fuses and stays bit-identical). Float32 follows the existing fused convention (register float64 math without intermediate storage rounding; tolerance-based parity in compute tests).

**Fusion legality aligned with broadcast contract.** `FusionShapeElementwise` legality previously required *identical* shapes for all external inputs, rejecting the dominant bias-add pattern (`[2,3] + [3]`) even though inference (`inferElementwise`) and the fused compute kernels both support right-aligned broadcast. Legality now folds known shapes with `broadcastIRShape` and rejects only genuinely incompatible shapes (`TestFusionBroadcastLegality`). This enables existing elementwise patterns as well as the new one on lowered graphs; `TestT294OptimizedEncoderBlockParity` pins the full encoder fixture through the default pipeline (bit-identical to unoptimized compiled execution on float64, parity vs eager).

**Memory planning evaluation.** `MemoryPlan` (live-range slot assignment with alias constraints and optional budgets) is computed by `Session.Compile` and surfaced as `PeakBytes` in run metrics, but the executor currently allocates a fresh tensor per step and does **not** consume slot reuse — a deliberate safe state: wiring storage-level reuse in would need view/offset handling per slot and risks output aliasing for modest memory savings. This stage therefore evaluates rather than rewires: `TestT294MemoryPlanProperties` pins plan invariants on a lowered encoder graph (overlapping live ranges never share a slot, placeholder inputs never share with overlapping values, `AliasViolation()==false`, peak/total accounting sane, `NewMemoryPlanWithBudget(...,1)` rejected explicitly), and `TestT294ExecutorFreshnessAndInputImmutability` pins runtime aliasing behavior (outputs of run 1 unchanged by run 2, distinct tensors per run, caller input tensors never mutated).

**Validation before execution.** `TestT294ValidationBeforeExecution`: unknown-op graph and dtype-mismatched add graph fail `RunCPU` with nil outputs; a built nncompile graph tampered after `Build` (invalid transpose perm) is likewise rejected at lowering with nil outputs — no kernel runs on malformed graphs.

**Cancellation and runtime-error atomicity.** `TestT294CancellationMidRun` (context cancelled after the first step via a wrapping executor) and `TestT294RuntimeErrorAtomicity` (sentinel error injected mid-run) both pin: error propagates (`context.Canceled` / sentinel via `errors.Is`), `ExecutionEngine.Outputs()` is nil (nothing partially committed exposed), produced tensors are closed, and caller-supplied input tensors stay alive and unmutated. `RunCPU`/`Session.Run` additionally return nil outputs on any run error.

**Explicit fallback.** `TestT294FallbackExplicit` pins all three flag paths of `RunCPUWithEagerFallback`/`...WithSelectorAndEagerFallback`: compiled success reports `fellBack=false`; a SIMD-only selector makes sigmoid lowering fail with `ErrUnsupportedBackend`, eager takes over and reports `fellBack=true` with correct values; an unknown-op graph fails with `fellBack=false` and nil outputs (no silent success claim). Note the precise contract: `fellBack=true` means the eager path was taken; if eager also fails, the returned error wraps both failures and outputs are nil.

Commands (2026-12-10, `go1.27.4 windows/amd64`): `go test ./src/compiler/ ./src/compute/ ./src/nncompile/ ./src/transformer/ ./src/nn/ -count=1` PASS; `go test ./...` PASS (no FAIL lines); `go vet` and `gofmt -l` clean on touched packages; `validate-docs.ps1` PASS.

**T29.4 follow-up audit (cancellation/error atomicity and fallback honesty, 2026-12-10).** The two runtime checklist items above were re-audited end-to-end (serial and parallel engines, `Session.Run`, `RunCPU`, `RunEager`, fallback API). Serial/parallel engines and all `RunCPU`/`Session` entry points already returned nil outputs with produced tensors closed on failure (pinned in the first T29.4 pass; parallel cancellation now also pinned by `TestT294ParallelCancellationAtomicity`, and engine reuse semantics — a failed rerun leaves the last successful `Outputs()` map intact while closing the failed run's tensors — by `TestT294EngineRerunFailureKeepsLastSuccess`). One real defect was found and fixed in `RunEager`: tensors created by the call itself (seeded constants and node intermediates) were never closed on error paths, and intermediates were not released on success, unlike `RunCPU`'s seeded cleanup. `RunEager` now tracks caller-owned inputs and closes exactly the tensors it created — all of them on error (outputs nil), all but the returned outputs on success, never caller inputs (`TestRunEagerFailureKeepsCallerInputs`, `TestRunEagerPassthroughKeepsOutputOpen`). Fallback flag semantics were clarified in code docs and pinned for the remaining path: when compiled lowering fails with a backend error and eager *also* fails, the API returns `fellBack=true` (the eager path was taken) with both errors wrapped and nil outputs (`TestT294FallbackEagerFailureReportsAttempt`); no path returns outputs without the flag. The stale `RunEager` supported-ops doc list was also corrected. One reuse caveat is now pinned explicitly: when a single engine+executor pair is reused across runs, a failed rerun closes that run's produced tensors including executor-loaded constants shared with the previous run (so intermediate map entries aliasing constants may be closed); graph *output* tensors are freshly allocated per run and remain intact, and the supported `RunCPU`/`Session.Run` paths create a fresh executor per run so this reuse corner does not arise there.

Creating this task does not mean the compiler already executes the listed models.
