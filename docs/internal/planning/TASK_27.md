# TASK 27 — Numerical Correctness & Autograd Conformance

> **Status:** Planned — documentation and acceptance specification only; no numerical remediation is claimed.
> **Priority:** P0
> **Target branch:** \`main\`
> **Related:** [TASK.md](TASK.md) §3.2 · [TASK_4_AUTOGRAD_COMPUTE_AUDIT.md](../audit/TASK_4_AUTOGRAD_COMPUTE_AUDIT.md) · [AUTOGRAD_API.md](../../public/api/AUTOGRAD_API.md) · [CORE_CONTRACTS.md](../../public/guides/CORE_CONTRACTS.md)

## 1. Problem statement

GoTorch already documents reverse-mode differentiation, forward-mode JVP, finite-difference gradient checking, Hessian, and Hessian-vector products. The higher-order path is explicitly bounded to a documented operation set. The API documentation also states important exclusions, including complex/low-precision gradients, batched MatMul beyond the rank-2 primitive, convolution differentiation, parallel/batched backward, and several unsupported factorization cases.

This task must not repeat the inaccurate blanket claim that higher-order differentiation is absent. It must reconcile implementation, support registry, public API documentation, and numerical tests operation by operation.

## 2. Goals

- Establish one auditable support matrix for forward, VJP/backward, JVP, and higher-order differentiation.
- Validate gradients against analytic results and finite differences only where the mathematical assumptions permit.
- Make unsupported operation/dtype combinations fail explicitly and atomically.
- Clarify boundaries between core \`autograd.Tape\`, compute operations, and \`nn\` layer execution.
- Prevent numerical optimizations from silently changing supported semantics.

## 3. Checklist

### T27.0 — Build the source-backed capability matrix

- [ ] Enumerate public tensor/compute/autograd operations and their shape, dtype, layout, and ownership constraints.
- [ ] Enumerate forward, reverse-mode VJP, forward-mode JVP, and higher-order support separately.
- [ ] Read the implementation and tests for every advertised operation; do not infer support from names or interfaces.
- [ ] Include the documented higher-order operation set and its explicit unsupported boundary.
- [ ] Record whether each result is implemented, experimental, unsupported, or not yet verified.

### T27.1 — Verify existing first- and higher-order differentiation

- [ ] Verify \`Tape.Backward\`, \`Tape.JVP\`, \`Tape.Hessian\`, and \`Tape.HessianVectorProduct\` against their documented contracts.
- [ ] Check gradient-graph replay and parity with ordinary first-order backward.
- [ ] Verify checkpoint recomputation and atomic gradient commit on failure.
- [ ] Verify \`SupportRegistry\` reports the actual per-operation support.
- [ ] Test custom operations with missing VJP/Forward rules return the documented unsupported error.

### T27.2 — Audit shape, broadcasting, and indexing gradients

- [ ] Verify broadcast-gradient reduction for all supported broadcast patterns.
- [ ] Verify reductions over scalar, empty, singleton, and multi-axis inputs.
- [ ] Verify gather duplicate-index accumulation and scatter last-write-wins gradient semantics.
- [ ] Verify reshape, view, transpose, and non-contiguous input behavior.
- [ ] Verify invalid shape/index inputs fail without partially committed gradients.

### T27.3 — MatMul and batched MatMul boundary

- [ ] Verify the rank-2 MatMul forward/VJP/JVP/higher-order contract.
- [ ] Keep batched MatMul explicitly unsupported in autograd until implementation and tests prove otherwise.
- [ ] If batched MatMul gradients are implemented, cover batch broadcasting, transposed operands, non-contiguous inputs, empty dimensions, and accumulation.
- [ ] Compare analytic gradients with finite differences for finite, smooth test points.
- [ ] Do not silently route an unsupported gradient through an incorrect rank-2 assumption.

### T27.4 — Neural-network operation boundary

- [ ] Audit each \`nn\` layer's forward path and the gradient path actually used by training.
- [ ] Determine whether Conv2D is connected to core Tape differentiation, a separate layer context, or forward-only execution.
- [ ] Do not advertise Conv2D backward/autograd support until an end-to-end gradient test proves it.
- [ ] Verify parameter gradients, optimizer consumption, zeroing, and repeated training-step lifecycle.
- [ ] Add a documented support entry for each implemented layer and dtype.

### T27.5 — Dtype and numerical stability

- [ ] Verify the documented float32/float64 gradient scope.
- [ ] Keep complex and low-precision gradients unsupported unless complete forward/backward rules and tests are added.
- [ ] Test overflow, underflow, cancellation, NaN/Inf propagation, and near-singular inputs with operation-specific expectations.
- [ ] Use analytic tests at singular/non-finite points; do not use central finite differences where the stencil is undefined.
- [ ] Define absolute and relative tolerances per operation and dtype.

### T27.6 — Regression, lifecycle, and documentation

- [ ] Test repeated backward/JVP/Hessian calls, cancellation, Tape close, and concurrent-call restrictions.
- [ ] Run package tests, race tests on supported CI, and relevant cross-platform native CI.
- [ ] Update [AUTOGRAD_API.md](../../public/api/AUTOGRAD_API.md), support matrices, and known limitations to match the tested scope.
- [ ] Run the documentation/API validator.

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

Creating this task document does not mean any numerical or autograd implementation has changed.
