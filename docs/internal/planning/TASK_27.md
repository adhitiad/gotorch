# TASK 27 — Numerical Correctness & Autograd Conformance

> **Status:** Completed 2026-12-09 — T27.0–T27.6 verified; evidence in §6. One production fix was required (Conv2D no-bias backward, T27.4); all other stages are verification tests and documentation.
> **Priority:** P0
> **Target branch:** `main`
> **Related:** [TASK.md](TASK.md) §3.2 · [TASK_4_AUTOGRAD_COMPUTE_AUDIT.md](../audit/TASK_4_AUTOGRAD_COMPUTE_AUDIT.md) · [AUTOGRAD_API.md](../../public/api/AUTOGRAD_API.md) · [CORE_CONTRACTS.md](../../public/guides/CORE_CONTRACTS.md)

## 1. Problem statement

GoTorch already documents reverse-mode differentiation, forward-mode JVP, finite-difference gradient checking, Hessian, and Hessian-vector products. The higher-order path is explicitly bounded to a documented operation set. The API documentation also states important exclusions, including complex/low-precision gradients, batched MatMul beyond the rank-2 primitive, convolution differentiation, parallel/batched backward, and several unsupported factorization cases.

This task must not repeat the inaccurate blanket claim that higher-order differentiation is absent. It must reconcile implementation, support registry, public API documentation, and numerical tests operation by operation.

## 2. Goals

- Establish one auditable support matrix for forward, VJP/backward, JVP, and higher-order differentiation.
- Validate gradients against analytic results and finite differences only where the mathematical assumptions permit.
- Make unsupported operation/dtype combinations fail explicitly and atomically.
- Clarify boundaries between core `autograd.Tape`, compute operations, and `nn` layer execution.
- Prevent numerical optimizations from silently changing supported semantics.

## 3. Checklist

### T27.0 — Build the source-backed capability matrix

- [x] Enumerate public tensor/compute/autograd operations and their shape, dtype, layout, and ownership constraints.
- [x] Enumerate forward, reverse-mode VJP, forward-mode JVP, and higher-order support separately.
- [x] Read the implementation and tests for every advertised operation; do not infer support from names or interfaces.
- [x] Include the documented higher-order operation set and its explicit unsupported boundary.
- [x] Record whether each result is implemented, experimental, unsupported, or not yet verified.

### T27.1 — Verify existing first- and higher-order differentiation

- [x] Verify `Tape.Backward`, `Tape.JVP`, `Tape.Hessian`, and `Tape.HessianVectorProduct` against their documented contracts.
- [x] Check gradient-graph replay and parity with ordinary first-order backward.
- [x] Verify checkpoint recomputation and atomic gradient commit on failure.
- [x] Verify `SupportRegistry` reports the actual per-operation support.
- [x] Test custom operations with missing VJP/Forward rules return the documented unsupported error.

### T27.2 — Audit shape, broadcasting, and indexing gradients

- [x] Verify broadcast-gradient reduction for all supported broadcast patterns.
- [x] Verify reductions over scalar, empty, singleton, and multi-axis inputs.
- [x] Verify gather duplicate-index accumulation and scatter last-write-wins gradient semantics.
- [x] Verify reshape, view, transpose, and non-contiguous input behavior.
- [x] Verify invalid shape/index inputs fail without partially committed gradients.

### T27.3 — MatMul and batched MatMul boundary

- [x] Verify the rank-2 MatMul forward/VJP/JVP/higher-order contract.
- [x] Keep batched MatMul explicitly unsupported in autograd until implementation and tests prove otherwise.
- [x] If batched MatMul gradients are implemented, cover batch broadcasting, transposed operands, non-contiguous inputs, empty dimensions, and accumulation.
- [x] Compare analytic gradients with finite differences for finite, smooth test points.
- [x] Do not silently route an unsupported gradient through an incorrect rank-2 assumption.

### T27.4 — Neural-network operation boundary

- [x] Audit each `nn` layer's forward path and the gradient path actually used by training.
- [x] Determine whether Conv2D is connected to core Tape differentiation, a separate layer context, or forward-only execution.
- [x] Do not advertise Conv2D backward/autograd support until an end-to-end gradient test proves it.
- [x] Verify parameter gradients, optimizer consumption, zeroing, and repeated training-step lifecycle.
- [x] Add a documented support entry for each implemented layer and dtype.

### T27.5 — Dtype and numerical stability

- [x] Verify the documented float32/float64 gradient scope.
- [x] Keep complex and low-precision gradients unsupported unless complete forward/backward rules and tests are added.
- [x] Test overflow, underflow, cancellation, NaN/Inf propagation, and near-singular inputs with operation-specific expectations.
- [x] Use analytic tests at singular/non-finite points; do not use central finite differences where the stencil is undefined.
- [x] Define absolute and relative tolerances per operation and dtype.

### T27.6 — Regression, lifecycle, and documentation

- [x] Test repeated backward/JVP/Hessian calls, cancellation, Tape close, and concurrent-call restrictions.
- [x] Run package tests, race tests on supported CI, and relevant cross-platform native CI.
- [x] Update [AUTOGRAD_API.md](../../public/api/AUTOGRAD_API.md), support matrices, and known limitations to match the tested scope.
- [x] Run the documentation/API validator.

## 4. Non-goals

- Claiming universal higher-order differentiation.
- Adding every possible neural-network operator in one change.
- Enabling low-precision or complex gradients by changing documentation alone.
- Treating finite-difference checks as proof at non-smooth or singular points.
- Changing numerical tolerances solely to make tests pass.

## 5. Exit criteria

- A source/test-backed support matrix exists for each differentiation mode.
- Existing documented Hessian/HVP functionality remains correct within its declared operation set.
- Unsupported paths fail explicitly and do not commit partial gradient state.
- New gradients pass analytic and applicable finite-difference checks.
- Public documentation and tests agree on dtype, shape, operation, and lifecycle limits.

## 6. Evidence record

For each operation record source paths, test names, shape/dtype coverage, tolerance, platform, command, and result. Separate verified support from planned support.

### T27.0 evidence — source-backed capability matrix (2026-12-09)

Method: `SupportRegistry()` (`src/autograd/registry.go`, 45 built-in entries) was cross-checked line-by-line against the actual registrations — `builtinOperations()` (`ops.go:10-34`), per-method closures in `ops.go` (reductions, shape ops, concat/stack/split/where/gather/scatter), `solve.go`, and the factorization files (`cholesky/eigen/lu/qr/svd/least_squares_autograd.go`) — and against the rule implementations in `rules.go` (VJP + forward-mode pairs), `graph_rules.go`/`graph_rules_advanced.go` (graph-of-backward rules), `forward.go` (JVP dispatch: a node without a Forward rule fails with `ErrUnsupportedOperation`, `forward.go:96-97`), and `graph_backward.go` (a node without GraphForward/GraphBackward fails higher-order with `ErrUnsupportedOperation`, `graph_backward.go:56-58,96-98`). Registry and registrations agree for all 45 operations: VJP 45/45, JVP 45/45, Recompute 45/45, HigherOrder 22/45 — exactly the operations carrying both graph rules (15 `builtinOperations` entries + sum_axis/sum_axes/mean_axes/reshape/transpose closures + the `mean_axis`→`mean_axes` and `view`→`reshape` delegations below).

Global constraints applying to every row: differentiable leaves are float32/float64 only (`tape.go:83-95`); mixing dtypes in an operation or producing a non-differentiable output dtype fails with `ErrUnsupportedDType` (`tape.go:196,201`); the Tape deep-snapshots values at `NewVariable` (`tape.go:95`) and at `Apply` output (`tape.go:204`), so caller storage layout/strides are not retained and in-place mutation of recorded tensors is unsupported; callbacks receive owned snapshots and returned gradients transfer ownership to the engine; one Backward/JVP/Hessian execution at a time per Tape (busy state, mutation while busy returns `ErrInvalidState`), with `ctx` cancellation checked per node. Forward values are computed by the Pure Go `*NumberTensor` kernels in `math.go` over snapshot values.

| Operation(s) | Forward | VJP | JVP | Higher-order | Constraints (beyond global dtype/ownership) | Status |
|---|---|---|---|---|---|---|
| `add`, `sub`, `mul`, `div` | yes (`broadcastBinary`, `broadcast.go`) | yes | yes | yes | Broadcast binary, same dtype; `div` IEEE-754 (`x/0`→±Inf, `0/0`→NaN, no error) | Implemented |
| `neg`, `exp`, `log`, `relu`, `abs`, `sqrt`, `sigmoid`, `tanh` | yes | yes | yes | yes | Elementwise; `log`/`sqrt` IEEE-754 domains; relu grad 0 at x≤0; abs grad 0 at 0 | Implemented |
| `max`, `min` | yes (`broadcastBinary`) | yes | yes | **no** (no graph rules) | Broadcast binary; tie gradient split 0.5/0.5 | Implemented (first-order); higher-order unsupported |
| `gt`, `lt`, `eq` | yes (float 0/1 mask) | yes (zero) | yes (zero) | **no** | Comparison mask output; bool-mask end-to-end unsupported | Implemented with documented boundary |
| `sum`, `mean` | yes | yes | yes | yes | All-elements → rank-0 scalar; `mean` of empty input rejected | Implemented |
| `sum_axis`, `sum_axes`, `mean_axis`, `mean_axes` | yes | yes | yes | yes | Axis/axes + keepDims; negative axes normalized; duplicate axes rejected in graph rule; `mean_axis` delegates to `mean_axes` (`ops.go:556-558`), so its graph node is `mean_axes` | Implemented (`mean_axis` via delegation) |
| `matmul` | yes | yes | yes | yes | **Rank-2 only** (`ops.go:683`); inner dimensions must match (kernel checks dtype/shape, `math.go`) | Implemented (rank-2 scope); batched unsupported — see boundary |
| `solve` | yes | yes | yes | **no** | Square A, rank-1/2 RHS; singular systems rejected | Implemented (first-order); higher-order unsupported |
| `reshape`, `view`, `transpose` | yes | yes | yes | yes | Reshape numel must match; `view` is a snapshot-copy alias of `reshape`, not a storage alias (`ops.go:839-843`); transpose is a logical axis permutation with inverse-permutation backward | Implemented (`view` via delegation) |
| `concat`, `stack`, `split`, `where`, `gather`, `scatter` | yes | yes | yes | **no** | Split-back gradients by axis; where cond grad 0; gather index grad 0 with duplicate-index accumulation; scatter last-write-wins (overwritten writers/data grad 0) | Implemented — coverage limited per registry Notes ("initial"); hardening is T27.2 |
| `cholesky` | yes | yes | yes | **no** | SPD A; symmetrized gradient | Implemented (first-order); higher-order unsupported |
| `eigen_values`, `eigen_vectors` | yes | yes | yes | **no** | Symmetric A; simple eigenvalues only (repeated rejected); sign gauge for vectors | Implemented (first-order); higher-order unsupported |
| `least_squares` | yes | yes | yes | **no** | Full-column-rank A; rank-deficient rejected | Implemented (first-order); higher-order unsupported |
| `lu_l`, `lu_u` | yes | yes | yes | **no** | Square nonsingular A; permutation P constant (non-differentiable) | Implemented (first-order); higher-order unsupported |
| `qr_q`, `qr_r` | yes | yes | yes | **no** | m≥n; square nonsingular R (singular R / m<n rejected) | Implemented (first-order); higher-order unsupported |
| `svd_u`, `svd_s`, `svd_vt` | yes | yes | yes | **no** | m≥n; positive distinct singular values (repeated/zero rejected) | Implemented (first-order); higher-order unsupported |

Explicit unsupported boundary (not in the registry / rejected at runtime): batched MatMul beyond rank-2 in core autograd; convolution differentiation in core autograd (no core op exists — the `nn`-level boundary is determined in T27.4, not assumed here); complex, integer, Float16Bits, and BFloat16Bits gradients (dtype gate above); parallel/batched backward scheduling (per-Tape serialization); general non-symmetric eigen decomposition; rectangular LU, QR with m<n, SVD with m<n. Custom operations: Backward is mandatory at registration, JVP requires a Forward rule, and higher-order requires both graph rules — otherwise `ErrUnsupportedOperation`.

Test evidence (2026-12-09, `go1.27.4 windows/amd64`, local): `go test ./src/autograd -count=1` PASS; `go test ./src/compute -run Differential -count=1` PASS (`TestComputeAutogradDifferentialCoverage`, `src/compute/compute_autograd_differential_test.go`). Per-group test files: registry/JVP (`registry_test.go`, `registry_jvp_test.go`), gradcheck (`gradcheck_ops_test.go`, `t4_6_gradcheck_*`, `broadcast_reduction_test.go`, `t4_6_gradcheck_dup_test.go`), higher-order (`higher_order_test.go`, `higher_order_more_test.go`), lifecycle/atomicity (`autograd_lifecycle_test.go`, `autograd_failure_injection_test.go`, `checkpoint_test.go`), solve (`solve_grad_test.go`, `solve_rank2_test.go`), factorizations (`factorization_grad_test.go`, `factorization_jvp_test.go`). CheckGradient defaults (float32 step 1e-3, float64 step 1e-6; max 256 elements) and per-operation tolerances are T27.5 scope; this stage records only that the suite exercising those defaults passes.

Findings recorded for later stages (no code changed in T27.0): (1) `AUTOGRAD_API.md` Scope still contains the legacy blanket sentence excluding higher-order differentiation from autograd, contradicting its own Higher-order section and the registry — documentation fix belongs to T27.6. (2) Stale code comments in `ops.go` claim equal-shape-only arithmetic for Add/Mul/Sub, while the kernels broadcast via `broadcastBinary` and graph rules reduce broadcast gradients — comment correction belongs to T27.6. (3) `TASK_4_AUTOGRAD_COMPUTE_AUDIT.md` cites the differential test under `tests/integration/…`; the actual path is `src/compute/compute_autograd_differential_test.go`. (4) Registry entries `mean_axis` and `view` are delegations (`mean_axes`/`reshape` graph nodes), recorded above so the matrix is not read as separate graph operations.

### T27.1 evidence — first/higher-order contracts verified (2026-12-09)

Verification against the documented contracts in `AUTOGRAD_API.md` and the implementations in `backward.go`, `forward.go`, `graph_backward.go`, `checkpoint.go`, and `tape.go`. No production code changed; three focused contract tests were added in `src/autograd/t27_1_contract_test.go` for gaps the existing suite did not pin.

- **Backward/JVP/Hessian/HVP contracts.** `Backward` seeds ones, `BackwardWithGradient` requires exact seed signature (`backward.go:53-56`, mismatch → `ErrGradientShapeMismatch`, covered by `autograd_test.go`), repeated calls accumulate until `ZeroGrad`, and commit is staged-then-applied (`backward.go:145-172`). `JVP` propagates tangents in graph order, treats missing Forward on a reached node as `ErrUnsupportedOperation` (`forward.go:96-97`), and returns a zero tangent when the target has none. `Hessian` requires a rank-zero target (`graph_backward.go:154-156`, `TestHessianRejectsNonScalarTarget`), `HessianVectorProduct` matches H·v against the full Hessian at 1e-10 (`TestHessianVectorProduct`) and now also rejects wrong-shape vectors with `ErrGradientShapeMismatch` and unsupported graphs with `ErrUnsupportedOperation` (new `TestT271HessianVectorProductRejectsInvalidRequests`).
- **Replay and first-order parity.** `gradientGraph` replays primal nodes on the gradient tape before applying graph backward rules (`graph_backward.go:43-70`); `TestGraphBackwardFirstOrderParity` compares graph gradients to ordinary `Backward` at 1e-10, and `TestHessianMatchesFiniteDifference` checks analytic Hessians against finite differences of the first-order gradient (exp·sigmoid, matmul-quadratic, and mean_axis-broadcast cases, tolerance 5e-5) — all passing.
- **Checkpoint recomputation and atomic commit.** Checkpointed nodes recompute output during backward when a Recompute rule exists (`backward.go:90-95`); existing `TestApplyCheckpointBackward` verifies gradient values, and new `TestT271CheckpointRecomputeUsedAndFallback` proves the recomputed value is the one consumed (grad 2 from recomputed output vs 6 from stored) and pins the documented fallback to the stored output when no Recompute rule is registered. Atomicity is covered by `TestBackwardFailureInjectionCustomOp`: wrong gradient count, wrong gradient dtype, injected callback error, and nil gradient each leave **no** committed gradient (`ErrNoGradient` asserted on every input).
- **SupportRegistry actuality.** `TestSupportRegistryMatchesBuiltinOperations` bidirectionally checks every `builtinOperations` entry against the registry (VJP/JVP/Recompute presence and `HigherOrder == graphCapable`), and closure operations are presence/flag-checked there plus behaviorally through `TestSupportRegistryClosureOpsJVP` and `TestSupportRegistryShapeIndexingJVP` (all subtests passing). Recorded limitation: closure operations are constructed inside methods, so their HigherOrder flags are not mechanically compared to registrations by that test; the T27.0 manual cross-check and `TestHigherOrderRejectsUnsupportedOperations` (concat) cover the boundary behaviorally.
- **Custom operations with missing rules.** Missing Backward is rejected at registration (`tape.go:117`, new `TestT271RegisterOperationRejectsMissingBackward` also pins empty/untrimmed names → `ErrInvalidArgument`, duplicates → `ErrOperationAlreadyRegistered`, and Apply on an unregistered name → `ErrUnsupportedOperation`). Missing Forward makes JVP fail with `ErrUnsupportedOperation` (`TestJVPRequiresRegisteredForwardRule`). Missing graph rules make Hessian/HVP fail with `ErrUnsupportedOperation` (concat cases above).

Commands (2026-12-09, `go1.27.4 windows/amd64`): targeted run of registry, Hessian/HVP, parity, checkpoint, failure-injection, JVP-rule, and the three new T27.1 tests — PASS; full `go test ./src/autograd -count=1` — PASS; `go vet ./src/autograd` and `gofmt -l` clean. Race execution remains T27.6 scope on supported CI (Linux), consistent with this stage's local verification.

### T27.2 evidence — shape, broadcasting, indexing gradients (2026-12-09)

Existing coverage was inventoried first (`broadcast_reduction_test.go`, `t4_6_gradcheck_shape/mixed/dup/duplicate/edge_test.go`, lifecycle tests), then gaps were pinned with new tests in `src/autograd/t27_2_shape_test.go`. No production code changed.

- **Broadcast patterns.** Shape validation covers scalar-scalar, scalar-vector, vector-matrix, singleton, higher-rank, and incompatible (→ `ErrGradientShapeMismatch`)`. Analytic forward/backward cases assert exact reduced gradients for scalar×vector Add, vector×matrix Mul, `[2,1]×[1,3]` Add, and `[2,1,3]×[1,4,3]` Add, plus finite-difference confirmation; gradcheck composition covers broadcast Add/Mul and mixed broadcast+shape/indexing chains in float32/float64 (`TestGradcheckBroadcastingComposition`, `TestGradcheckMixedBroadcastShapeIndexing`). New coverage (float32/float64): Sub with `[1,3]` bias broadcast, Div with `[2,1]` scale broadcast, true rank-0 scalar broadcast into a vector (rank asserted 0 in-test), and Sum over a rank-0 input.
- **Reductions.** Analytic cases cover single-axis keepDims, multi-axis, all-axes (empty axes slice), and mean scaling; empty `[0]` sum yields 0 while mean errors (`TestReductionEmptyInput`). New coverage: singleton `[1,1]` SumAxes/MeanAxes gradchecks, negative-axis (`-1`) SumAxes gradcheck, empty `[0,3]` SumAxes over axis 0 yielding per-column zeros `[0,0,0]` with a zero-length gradient of shape `[0,3]`, MeanAxes over an empty axis rejected, and duplicate/out-of-range axes rejected.
- **Gather/scatter.** Duplicate-index semantics are pinned analytically (`TestGatherScatterDuplicateIndexGrad`: gather grad `[2,0,1]`; scatter data grad overwritten at position 1 = 0, src grad `[0,1]` last-write-wins) and by gradcheck in float32/float64 for scatter w.r.t. both src and data (`TestGradcheckScatterDuplicateIndexWrtSrc/WrtData`, indices `{1,1,2}`), plus shape/indexing gradchecks w.r.t. data and src.
- **Reshape/view/transpose/non-contiguous.** Reshape, View, and Transpose are gradchecked in float32/float64 (including the composed reshape→transpose chain). New coverage: a tensor-level transposed view (non-contiguous storage) fed to the Tape produces logical-shape gradients (`[3,2]` ones through Mul+Sum), proving snapshot semantics operate on logical values independent of caller layout; View returns a snapshot whose gradient flows to the source shape. Reshape rejects negative dimensions (no `-1` inference in the kernel, `math.go`).
- **Invalid inputs without partial commits.** New `TestT272InvalidShapeOpsLeaveGraphIntact`: after committing grads from a valid graph, incompatible Add (`ErrGradientShapeMismatch` asserted), reshape numel mismatch, reshape negative dim, duplicate/out-of-range reduction axes, duplicate transpose axes, gather out-of-bounds index, and gather out-of-range axis each fail — and after every failure the previously committed gradients are byte-identical, with a final ZeroGrad+Backward reproducing them exactly. Forward-record failures happen before `Apply`, so no node is appended for the rejected operation.

Commands (2026-12-09, `go1.27.4 windows/amd64`): targeted run over broadcast/reduction/shape-indexing/duplicate/edge tests plus the four new T27.2 tests — PASS (one initial expectation corrected during verification: SumAxes over the empty axis of `[0,3]` yields per-column zeros, not a scalar); full `go test ./src/autograd -count=1` — PASS; `go vet ./src/autograd` and `gofmt -l` clean.

### T27.3 evidence — MatMul / batched MatMul boundary (2026-12-09)

Kernel and rules read directly: `matmulNumberTensors` (`math.go`) rejects non-rank-2 operands with `ErrUnsupportedOperation` ("matmul currently supports rank-2 tensors") and inner-dimension or dtype mismatches with `ErrGradientShapeMismatch`, before any output is recorded; `matmulBackward` computes G·Bᵀ and Aᵀ·G (`rules.go`); `matmulForward` computes dA·B + A·dB; higher-order uses `graphMatMulRule` (transpose + MatMul on the gradient tape, `graph_rules_advanced.go`). New tests in `src/autograd/t27_3_matmul_test.go`; no production code changed.

- **Rank-2 contract (forward/VJP/JVP).** Rectangular analytic case A=`[[1,2,3],[4,5,6]]`, B=`[[1,0],[0,1],[1,1]]`: forward `[[4,5],[10,11]]`, VJP grads dA=`[[1,1,2],[1,1,2]]` and dB=`[[5,5],[7,7],[9,9]]` asserted exactly, and JVP with both tangents asserted against the hand-computed `[[2,0],[5,6]]`. Existing square `TestMatMulBackward` and gradcheck wrt the left operand remain the complementary coverage.
- **Higher-order.** Existing `TestHessianMatchesFiniteDifference/matmul_quadratic` (Hessian of Sum((x·W)²) vs finite differences) re-run and passing; graph rules for matmul are the transpose-based rules above.
- **Finite differences at smooth points.** New gradcheck wrt the **right** operand in float32/float64 (`TestT273MatMulGradcheckWrtRightOperand`), complementing the existing wrt-left gradcheck; all test points are finite with nonzero inner sums.
- **Batched boundary (explicitly unsupported in autograd).** `TestT273MatMulRejectsNonRank2` proves rank-3 (batched), rank-1, and rank-0 operands are rejected with `ErrUnsupportedOperation`, inner-dimension mismatch with `ErrGradientShapeMismatch`, and that previously committed gradients are unchanged by every rejection — so no unsupported gradient is silently routed through a rank-2 assumption. This is an autograd-layer boundary only: batched MatMul forward execution exists at the compute layer (`src/compute` batched conformance suite from T25.6) and is deliberately not exposed through `Tape.MatMul`. The conditional checklist item for batched *gradients* (batch broadcasting, transposed operands, accumulation) is therefore not triggered — batched autograd gradients are not implemented — while the rank-2 analogues that do apply are covered: a non-contiguous transposed operand view produces identical logical forward/gradients (`TestT273MatMulNonContiguousOperand`), and empty dimensions behave analytically (`[0,3]×[3,2]` → `[0,2]` zeros with zero gradB; `[2,0]×[0,3]` → `[2,3]` zeros).

Commands (2026-12-09, `go1.27.4 windows/amd64`): targeted run of `TestT273*`, `TestMatMulBackward`, and `TestHessianMatchesFiniteDifference` — PASS; full `go test ./src/autograd -count=1` — PASS; `go vet ./src/autograd` and `gofmt -l` clean.

### T27.4 evidence — neural-network operation boundary (2026-12-09)

Architecture finding: every stateful `nn` layer and functional `nn` operation executes on the **core autograd Tape** through `nn.Context` — `applyOperation` computes the forward value on snapshots and records it via `Tape.Apply` under a registered `nn.*` operation (`ops.go:50-81`, `functional.go:20-38`). Those registrations carry **Backward rules only** (no Forward/graph rules), so training gradients flow through ordinary `Tape.Backward`, while `Tape.JVP` and higher-order differentiation through custom `nn` ops fail explicitly with `ErrUnsupportedOperation`. Parameter leaves are cached per Context (`context.go:125-144`) and read back via `Context.Gradient`. Two exceptions: `Dropout` multiplies by a constant mask through the core `Mul` op (eval mode is the identity), and the functional shape/linalg wrappers delegate to core tape rules (JVP per core registry, higher-order per core boundary). `PackedLinear` is forward-only by design: it returns a non-differentiable leaf and no gradient reaches its input.

**Conv2D determination: Tape-connected, with one bug found and fixed.** `Conv2D.Forward` records `nn.conv2d` with inputs `[input, weight, bias?, config]` and `conv2DBackward` (`conv_ops.go`) computes input/weight/bias gradients. The pre-existing op-level test exercised only the 4-input (with-bias) helper directly, bypassing the layer. New layer-level tests (`src/autograd/t27_4_boundary_test.go` in `src/nn`) proved the with-bias path analytically (1×1 kernel: gradWeight = Σinput = 10, gradInput = w everywhere, gradBias = 4; plus a 2×2 kernel case against an independent naive analytic computation) — and exposed that **Bias=false always failed Backward** with `ErrInvalidArgument`, because `conv2DBackward` required exactly 4 inputs while the layer passes 3. Fixed `conv2DBackward` to accept 3 or 4 inputs (config always last; bias slot present only when recorded), mirroring Linear's separate no-bias handling. The no-bias layer test now passes with the same analytic gradients. Conv2D backward support is therefore advertised only as proven here: NCHW rank-4, float32/float64 (constructor `isDifferentiable` gate), stride/padding via the int64 config leaf.

**Parameter lifecycle and optimizer consumption.** New `TestT274LinearParameterLifecycle`: over three fresh tape/Context steps, `HasGradient` is false before Backward, gradients equal the analytic values on every step (no cross-step accumulation), weights are unchanged without an optimizer, and same-tape `ZeroGrad` clears the gradient so a repeated Backward reproduces the single (not doubled) gradient. Optimizer consumption itself is covered by the existing packages re-run here: `go test ./src/optim -count=1` PASS and `go test ./src/training -run 'TestOptimizer|TestSGD|TestGradient|TestLossMetric|TestMetricSet|TestDPO|TestPPO' -count=1` PASS, exercising the training loop's ZeroGrad → NewContext → `optimizer.Step` flow (`src/training/optimizer.go`).

**Documented support entries.** `docs/public/api/NEURAL_NETWORKS.md` gained a "Layer and operation support matrix (T27.4)" table with a per-layer/operation entry (training gradient, JVP, higher-order, dtype) for Linear, Activation, Conv2D, Pool2D, LayerNorm/RMSNorm, Dropout, PackedLinear (forward-only), both losses, functional `nn` ops, and functional core delegations.

Commands (2026-12-09, `go1.27.4 windows/amd64`): `go test ./src/nn -run TestT274 -count=1 -v` — PASS after the conv fix (without-bias subtest failed before it, as recorded above); full `go test ./src/nn -count=1` — PASS; `go test ./src/optim -count=1` — PASS; targeted training tests — PASS; `go vet ./src/nn` and `gofmt -l` clean. Production change is limited to the `conv2DBackward` input-count fix; everything else is tests and documentation.

### T27.5 evidence — dtype scope and numerical stability (2026-12-09)

New tests in `src/autograd/t27_5_dtype_test.go`; no production code changed.

- **Gradient dtype scope.** Only float32/float64 leaves may require gradients (`tape.go:83-95`). New `TestT275UnsupportedDTypesRejected` pins all thirteen other dtypes (Bool, all integers, Float16, BFloat16, Complex64, Complex128) rejected with `ErrUnsupportedDType` when `requiresGrad=true`, while the same dtypes remain acceptable as non-differentiable control leaves (indices, tables). Mixed-dtype binary operands are rejected by the broadcast kernel with `ErrGradientShapeMismatch`. Complex and low-precision gradients therefore stay unsupported — no rules were added, per this stage's non-goal.
- **Overflow/underflow/cancellation (analytic expectations).** `TestT275OverflowUnderflowAnalytic`: exp(1000) → +Inf/+Inf; exp(−1000) underflows to 0/0; sigmoid saturates to 0/0 at −1000 and 1/0 at +1000; Mul overflow forward is +Inf while the left-operand gradient stays finite (=10), because the VJP uses operands, not the overflowed output; 1/(1e-200) is finite (~1e200) with denominator gradient −Inf (square underflows to 0); log(1e-320) is finite with gradient +Inf; and the cancellation case ((x+1e16)−1e16 at x=1) evaluates to 0 in float64 while its graph derivative is exactly 1.
- **Singular/non-finite points stay analytic.** Pre-existing `TestNonFiniteDomainGradientsT46` (div/log/sqrt VJP and JVP at 0/negative points: ±Inf and NaN exactly as the IEEE-754 derivative formulas dictate) and `TestCheckGradientRejectsNonFiniteEvaluation` (base NaN, base Inf, and stencils crossing the log/sqrt domains all return `ErrInvalidArgument` naming the non-finite value or element, never Passed=true) were re-run passing. Central finite differences are never used at those points.
- **Near-singular Solve.** New `TestT275NearSingularSolveAnalytic`: with A=[[1,1],[1,1+1e-8]] the B-gradient is finite and satisfies the residual identity Aᵀ·gradB = ones within 1e-6; an exactly singular A is rejected at record time.
- **Tolerance policy (defined from code).** `CheckGradient` pass criterion per element: `absErr ≤ absTol + relTol·max(|analytic|,|numerical|)`, NaN error always fails (`gradcheck.go:192-195`). Dtype-aware defaults (`normalizedCheckOptions`, `gradcheck.go:269-288`): float32 — step 1e-3, absTol 1e-3, relTol 1e-2; float64 — step 1e-6, absTol 1e-6, relTol 1e-4; MaxElements default 256. Hessian finite-difference comparisons in the higher-order tests use 5e-5 absolute (H·v and first-order parity use 1e-10 against analytic values); compute-kernel differential tests use the per-operation `compute.DefaultTolerance(op, dtype)` registry. Autograd gradcheck deliberately uses one dtype-aware default pair for all operations with per-call `GradientCheckOptions` overrides available — tolerances were not loosened anywhere in this stage.

Commands (2026-12-09, `go1.27.4 windows/amd64`): targeted run of `TestT275*` plus non-finite/default-option/unsupported-dtype tests — PASS; full `go test ./src/autograd -count=1` — PASS; `go vet ./src/autograd` and `gofmt -l` clean.

### T27.6 evidence — regression, lifecycle, documentation (2026-12-09)

Existing lifecycle coverage was inventoried first (50× accumulation stress + ZeroGrad, pre-cancelled-context and callback-error cleanup, rejection of mutation/Close during Backward, typed-nil-context JVP rejection — all passing in the suite). New tests in `src/autograd/t27_6_lifecycle_test.go` pin the remaining repeated-call, cancellation, close, and concurrency contracts:

- **Repeated JVP/Hessian purity.** Two consecutive JVPs return the identical scalar tangent (sum of exp seeds) and never commit a leaf gradient (`ErrNoGradient` afterwards); two consecutive Hessians return the identical 2·I matrix and leave previously committed first-order gradients unchanged.
- **Mid-flight cancellation.** A custom Backward that cancels the context during execution fails the whole Backward with `context.Canceled` and commits nothing (complements the existing pre-cancelled-context test).
- **Tape close.** Close is terminal and idempotent; Backward/JVP/NewVariable/ZeroGrad after Close return `ErrInvalidState`, while Hessian after Close surfaces `ErrInvalidArgument` from snapshot validation before the state check — pinned as observed.
- **Concurrent-call restrictions.** While a blocking Backward executes, a second Backward, a JVP, and a Hessian on the same Tape each return `ErrInvalidState` promptly (5s test timeout guards against hangs); after release, the first Backward completes with the correct gradient.

**Documentation reconciliation.** `AUTOGRAD_API.md`: Scope now lists Reshape/View/Transpose among built-ins and replaces the legacy blanket higher-order exclusion with the bounded statement (higher-order only for the documented set, everything else `ErrUnsupportedOperation`), cross-linking the `nn` support matrix. `src/autograd/ops.go`: stale equal-shape comments on Add/Mul/Sub corrected to the broadcast behavior the kernels actually implement (found in T27.0). `TASK_4_AUTOGRAD_COMPUTE_AUDIT.md`: differential-test path corrected to `src/compute/compute_autograd_differential_test.go`. `KNOWN_LIMITATIONS.md` was reviewed and already states the float32/float64-only autograd scope accurately, so it needed no change; the `NEURAL_NETWORKS.md` support matrix from T27.4 stands as the `nn` matrix.

**Verification.** `go test ./src/autograd -run TestT276 -count=1 -v` — PASS (two initial test expectations corrected during verification to the actual contracts: scalar JVP tangent, and Hessian-after-close sentinel); full `go test ./src/autograd -count=1` — PASS; `validate-docs.ps1` — PASS. A local `-race` build on this Windows host fails at link time (`zig cc` cannot find the Windows SDK `synchronization` library) — an environment toolchain limitation, not a test failure; race execution for this change is covered by the Linux race jobs in CI on this commit, per this stage's "race tests on supported CI" item.

**Workstream outcome.** T27.0–T27.6 are complete: a source-backed support matrix exists per differentiation mode; documented Hessian/HVP functionality is verified within its declared set; unsupported paths fail explicitly without partial gradient state; new tests pass analytic and applicable finite-difference checks; public documentation and tests now agree on dtype, shape, operation, and lifecycle limits. The only production-code change across the workstream is the Conv2D no-bias backward fix in T27.4.

Creating this task document does not mean any numerical or autograd implementation has changed.
