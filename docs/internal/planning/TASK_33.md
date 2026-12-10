# TASK 33 — Decoder Transformer Compiler & Runtime Integration

> **Status:** Planned — specification only; no implementation or qualification is claimed.
> **Target branch:** `main` (subject to the repository's current branch and review policy).
> **Stable baseline:** `v0.2.7`.
> **Proposed release target:** `v1.1.0` (provisional; not locked).
> **Versioning note:** The repository currently records `VERSION=1.0.1-dev`. This backlog does not change `VERSION`, `gotorch.Version`, `Makefile`, `BASE_REF`, tags, or release metadata. If `v1.1.0` is formally selected, perform that version-target transition under `docs/release/VERSIONING.md` as a separate reviewed change.

> **Priority:** P1
> **Dependencies:** TASK_29, TASK_30, TASK_32
> **Related:** [TASK.md](TASK.md) §3.2; [TASK_6.md](TASK_6.md); [TASK_29.md](TASK_29.md); [TASK_30.md](TASK_30.md); [COMPILER.md](../../public/guides/COMPILER.md); [CORE_CONTRACTS.md](../../public/guides/CORE_CONTRACTS.md)

## 1. Problem statement

TASK_29 established a bounded `src/nncompile` lowering path for selected neural-network layers and one selected encoder-block fixture. Its documented boundary still excludes decoder blocks, full decoder models, RoPE, GQA/MQA, token embedding, and exact erf GELU. The existence of graph IR, fusion passes, or a compiler API is not evidence that a decoder-only language model can execute through the compiler.

This task extends the existing compiler and runtime for one declared decoder architecture. It must reuse the eager implementation as the correctness reference and must not hide unsupported operations behind an unreported eager fallback.

### Repository baseline observed on 2026-12-10

`src/nncompile/transformer.go` currently lowers a bounded selected `EncoderBlock` path and explicitly rejects decoder blocks, full decoder models, RoPE, GQA/MQA, and token embedding. Separately, `src/transformer/` contains decoder model and KV-state execution components from TASK_30. TASK_33 integrates those existing eager/runtime pieces with the existing compiler; it must not create a parallel compiler or a new decoder implementation solely for lowering.

## 2. Goals

- Audit and preserve the lowering contract delivered by TASK_29.
- Select one decoder-only architecture, initially the same architecture selected by TASK_32 where feasible.
- Lower the complete minimum path needed for the selected decoder model, including embeddings, normalization, positional handling, attention, feed-forward layers, residuals, and output projection.
- Integrate the existing incremental/block KV-cache behavior from TASK_30 without claiming paged-attention kernels where none exist.
- Prove eager-versus-compiled numerical parity, runtime lifecycle correctness, and measurable benefit or document when compilation is not beneficial.

## 3. Checklist

### T33.0 — Compiler capability and dependency audit

- [ ] Inventory existing IR nodes, shape/dtype constraints, lowering rules, fusion passes, runtime executors, and fallback counters.
- [ ] Record the exact decoder operations not yet lowerable; distinguish unsupported, eager-fallback, and compiled execution.
- [ ] Verify the selected architecture's eager forward path before adding compiler rules.
- [ ] Reuse TASK_29's lowering and atomicity contracts; do not create a second compiler pipeline.

### T33.1 — Decoder lowering contract

- [ ] Define shape, dtype, layout, ownership, aliasing, and runtime-state constraints for decoder graph inputs and outputs.
- [ ] Define how token IDs, attention masks, position information, model parameters, and KV state enter the graph.
- [ ] Define compile-time constants versus invocation-time inputs.
- [ ] Define explicit behavior for dynamic sequence lengths and unsupported graph shapes.
- [ ] Ensure compilation failure is atomic and cannot publish a partial executable.

### T33.2 — Decoder operation lowering

- [ ] Lower token embedding and output projection for the selected model.
- [ ] Lower RMSNorm/LayerNorm variants required by that model.
- [ ] Lower RoPE or the exact positional mechanism used by that model.
- [ ] Lower the selected attention form (MHA, GQA, or MQA) with causal masking and the declared numerical policy.
- [ ] Lower the model's feed-forward path, including SwiGLU where used.
- [ ] Lower residual connections and the final normalization/output path.
- [ ] Reject unsupported activation, layout, dtype, and mask combinations explicitly.

### T33.3 — KV-cache and incremental execution integration

- [ ] Reuse the existing cache lifecycle and prefix-key validation from TASK_30.
- [ ] Define which cache operations are graph inputs/outputs and which remain runtime-managed state.
- [ ] Verify prefill-to-incremental-decode transitions and position continuity.
- [ ] Verify cache isolation across requests, model revisions, adapters, and cancellation.
- [ ] Do not describe contiguous K/V materialization as a paged-attention kernel.

### T33.4 — Optimization and runtime correctness

- [ ] Add only graph optimizations with an explicit semantic precondition and differential tests.
- [ ] Verify constant folding, common-subexpression elimination, fusion, and memory planning where the selected graph uses them.
- [ ] Preserve deterministic dispatch and explicit fallback reporting.
- [ ] Verify repeated `Run`, `Close`, cancellation, concurrent calls, and failed invocation cleanup.
- [ ] Ensure runtime state is not accidentally captured as a reusable compile-time constant.

### T33.5 — Parity, benchmarks, and support publication

- [ ] Compare eager and compiled intermediate tensors and final logits using operation-specific absolute/relative tolerances.
- [ ] Cover multiple batch and sequence shapes within the declared support boundary.
- [ ] Test non-contiguous inputs and unsupported layouts according to the compiler contract.
- [ ] Benchmark compile time, warm execution latency, memory, and fallback counts separately.
- [ ] Demonstrate a performance benefit on at least one declared workload, or explicitly classify the compiled path as functional but not faster.
- [ ] Run compiler tests, race tests where applicable, vet, and native CI.
- [ ] Update COMPILER, MODEL_INTEROP, KNOWN_LIMITATIONS, and the model support matrix.

## 4. Non-goals

- Full symbolic/dynamic-shape compilation unless separately specified and tested.
- Compiled backward/training graphs as an implied result of inference compilation.
- Universal support for every Transformer architecture.
- Claiming graph fusion or compiler maturity from IR node counts alone.
- Replacing the eager path before correctness and lifecycle parity are established.

## 5. Exit criteria

- One decoder-only model in the declared support matrix executes through the compiled path for the documented inputs.
- Eager and compiled outputs meet declared numerical tolerances.
- Unsupported operations and eager fallbacks are observable and documented.
- KV-cache state, cancellation, repeated execution, and close behavior pass lifecycle tests.
- Benchmark reports separate compilation overhead from steady-state execution and do not promise speedup without evidence.