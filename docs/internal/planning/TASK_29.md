# TASK 29 — Neural Network & Transformer Compiler Integration

> **Status:** Planned — documentation and acceptance specification only; no compiler integration is claimed.
> **Priority:** P1
> **Target branch:** \`main\`
> **Related:** [TASK.md](TASK.md) §3.2 · [ARCHITECTURE.md](../../public/guides/ARCHITECTURE.md) · [CORE_CONTRACTS.md](../../public/guides/CORE_CONTRACTS.md) · [TASK_7.md](TASK_7.md)

## 1. Problem statement

GoTorch has compiler graph/IR, validation, optimization, and execution-planning components. The remaining engineering question is how much of the existing \`nn\` and transformer execution path can be lowered into that compiler and run with semantics equivalent to the eager path.

This task is not a rewrite of the compiler and does not assume that all eager operations can be captured automatically. It must first define an explicit supported subset and preserve a clear fallback/error contract for unsupported nodes.

## 2. Goals

- Audit the actual compiler IR, execution engine, operator registry, and \`nn\` execution path.
- Define a typed lowering boundary from supported neural-network operations to compiler IR.
- Execute supported compiled graphs with eager/reference parity.
- Add transformer graph support incrementally, based on real model/operator coverage.
- Make unsupported operations, dynamic shapes, and fallback behavior explicit.

## 3. Checklist

### T29.0 — Compiler and model execution audit

- [ ] Inventory graph IR nodes, validators, passes, fusion rules, execution plan, and runtime executor.
- [ ] Inventory \`nn\` modules and transformer operations actually used by existing model implementations.
- [ ] Identify which operations are explicitly traced/captured and which remain eager-only.
- [ ] Record current shape, dtype, layout, mutation, aliasing, and autograd constraints.
- [ ] Identify duplicate operator definitions or semantic mismatches between eager and compiler paths.

### T29.1 — Lowering contract

- [ ] Define how each supported \`nn\` operation maps to typed compiler IR.
- [ ] Preserve shape/dtype inference, broadcasting, layout, and error semantics.
- [ ] Define parameter and constant ownership/lifetime across compilation and repeated execution.
- [ ] Define dynamic-shape specialization and invalidation policy before implementing it.
- [ ] Specify whether backward/training graphs are in scope; do not imply compiler-autograd integration unless verified.

### T29.2 — Neural-network lowering

- [ ] Implement lowering for a minimal, explicitly selected set of stable \`nn\` layers.
- [ ] Add parity tests against eager execution for outputs and parameter gradients where supported.
- [ ] Cover repeated runs, input mutation, parameter updates, cancellation, and executor close.
- [ ] Verify compiled execution does not retain stale tensors or mutable parameter snapshots.
- [ ] Expose the supported operation matrix in documentation.

### T29.3 — Transformer lowering

- [ ] Select a transformer block whose complete operator path is already supported by GoTorch.
- [ ] Lower attention, normalization, positional encoding, feed-forward, and residual operations only where their underlying kernels exist.
- [ ] Verify masks, causal semantics, shape variants, and dtype behavior.
- [ ] Do not claim full transformer/model compilation from a partial block or synthetic graph.
- [ ] Add an end-to-end compiled model fixture before broadening the support claim.

### T29.4 — Optimization and runtime

- [ ] Add or extend graph fusion only where semantics and numerical parity are preserved.
- [ ] Evaluate memory planning and buffer reuse with explicit lifetime/aliasing tests.
- [ ] Verify graph validation rejects unsupported or malformed nodes before execution.
- [ ] Ensure cancellation and runtime errors do not expose partially committed outputs.
- [ ] Keep eager/reference fallback explicit; never silently claim a graph ran compiled when it fell back.

### T29.5 — Benchmark and documentation

- [ ] Compare eager and compiled execution on identical inputs, shapes, dtype, and hardware.
- [ ] Separate compile/setup time from steady-state execution.
- [ ] Report allocations and memory in addition to latency.
- [ ] Document the exact compiled subset, unsupported nodes, and fallback behavior.
- [ ] Run compiler, NN, model, and documentation test suites.

## 4. Non-goals

- Replacing the existing compiler IR without an audit.
- Automatic capture of every eager Go function.
- Claiming full PyTorch \`torch.compile\` parity.
- Treating a graph that only validates or produces an execution plan as proof of compiled model execution.
- Enabling accelerator kernels; physical GPU/TPU/NPU execution is outside this task.

## 5. Exit criteria

- At least one explicitly supported \`nn\` execution path lowers and executes through the compiler.
- Eager/compiled output parity passes for the declared matrix.
- Parameter, tensor, and executor lifetimes are correct across repeated runs.
- Unsupported graph operations fail or use a documented, observable fallback.
- Documentation and benchmarks distinguish compilation, execution, and fallback.

## 6. Evidence record

Record lowered operators, source paths, graph fixtures, eager/compiled parity, shapes/dtypes, benchmark commands, compile time, steady-state metrics, and CI evidence.

Creating this task does not mean the compiler already executes the listed models.
