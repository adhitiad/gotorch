# TASK 36 — GGUF K-Quant Extension & Direct CPU Qualification

> **Status:** Planned — specification only; no implementation or qualification is claimed.
> **Target branch:** `main` (subject to the repository's current branch and review policy).
> **Stable baseline:** `v0.2.7`.
> **Proposed release target:** `v1.1.0` (provisional; not locked).
> **Versioning note:** The repository currently records `VERSION=1.0.1-dev`. This backlog does not change `VERSION`, `gotorch.Version`, `Makefile`, `BASE_REF`, tags, or release metadata. If `v1.1.0` is formally selected, perform that version-target transition under `docs/release/VERSIONING.md` as a separate reviewed change.
> **Priority:** P1
> **Dependencies:** TASK_28, TASK_30
> **Related:** [TASK.md](TASK.md) §3.2; [TASK_14.md](TASK_14.md); [TASK_15.md](TASK_15.md); [TASK_28.md](TASK_28.md); [TASK_30.md](TASK_30.md); [CPU_COMPUTE.md](../../public/guides/CPU_COMPUTE.md); [PERFORMANCE_BASELINES.md](../../public/guides/PERFORMANCE_BASELINES.md)

## 1. Problem statement

GoTorch already has a direct packed-weight path for the declared GGML types Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, and Q8_1: `src/inference/gguf_packed.go` maps these types and `GGUFModelLoader.bindPackedWeights` binds packed projections/eligible embeddings. TASK_30 also records real Qwen2.5-0.5B Q4_0 packed-mode checkpoint qualification. Reimplementing Q4_0 or the existing packed Linear path would duplicate delivered work.

The documented remaining gap is that GGUF K-quant and IQ tensor families are not decoded by the current support matrix. TASK_36 audits the existing packed path, selects **one** next K-quant format based on an actual redistributable checkpoint and operator need (Q4_K is an initial candidate, not a pre-approved requirement), and only then implements and qualifies the selected format end to end. If the audit finds no justified format or safe path, record a no-go decision rather than creating an unused kernel.

## 2. Goals

- Verify the current Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q8_1 packed path and its TASK_30 real-checkpoint evidence without duplicating it.
- Select one additional GGUF K-quant type only when a real model, supported operator, fixture provenance, and expected benefit justify it.
- Implement parser/dequantization reference and direct packed CPU execution for the selected type.
- Separate model-load time, packed resident memory, any dequantized copy, temporary workspace, prefill, and decode measurements.
- Preserve a Pure Go dequantized/reference path for correctness and explicit fallback reporting.
- Publish a truthful quantized-format/operator/platform support matrix.

## 3. Checklist

### T36.0 — Existing packed-path audit and format selection

- [ ] Trace the existing six packed GGML types from `GGUFModelLoader.bindPackedWeights` through `nn.PackedLinear`/`PackedEmbedding` and `compute.PackedMatVec`.
- [ ] Reconcile TASK_28 and TASK_30 evidence; do not count existing Q4_0/Q8_0 implementation or tests as new TASK_36 work.
- [ ] Inventory currently rejected K-quant/IQ types in the parser, dequantizer, compatibility manifest, and runtime.
- [ ] Select exactly one first K-quant type using a real checkpoint, license/provenance, tensor prevalence, operator coverage, and expected memory/performance benefit.
- [ ] Record a GO/NO-GO design decision before implementation; if no supported real workload justifies it, defer implementation explicitly.

### T36.1 — K-quant format contract and reference decoder

- [ ] Specify block layout, quantization scales/minimums, sub-block metadata, alignment, tensor dimensions, and byte-size arithmetic for the selected type.
- [ ] Implement a bounded Pure Go reference decoder with malformed/truncated/overflow rejection.
- [ ] Add golden fixtures pinned to independent reference outputs and declare operation-specific tolerances.
- [ ] Extend the compatibility manifest only for the exact selected tensor type and shape/dtype constraints.

### T36.2 — Direct packed CPU kernel integration

- [ ] Extend the packed-weight representation and `PackedMatVec` (or the audited equivalent) for the selected type without changing existing packed-type semantics.
- [ ] Bind the selected checkpoint tensors directly to packed model projections/embeddings where supported.
- [ ] Ensure the hot execution path does not materialize a full float32 weight copy when claiming direct packed execution.
- [ ] Expose selected backend and fallback/dequantization reasons; preserve an explicit reference fallback.
- [ ] Verify cancellation, repeated execution, concurrent requests, close, and memory-budget ownership.

### T36.3 — Numerical, security, and memory conformance

- [ ] Compare packed kernel outputs with the Pure Go reference decoder for varied values, edge blocks, tails, dimensions, and special values.
- [ ] Set format- and operation-specific absolute/relative tolerances from independent evidence.
- [ ] Fuzz the selected format decoder and test malformed metadata, truncated blocks, integer overflow, and budget exhaustion.
- [ ] Measure packed resident bytes, any materialized reference copy, temporary workspace, peak RSS, and request-level allocation.

### T36.4 — End-to-end performance and portability evidence

- [ ] Benchmark the selected real model's prefill and decode, not only a standalone kernel.
- [ ] Report model loading time, peak RSS, TTFT, tokens/second, and per-token latency separately.
- [ ] Compare packed and dequantized reference paths on the same host, model revision, prompt, sequence length, and backend settings.
- [ ] Reuse TASK_12 benchmark collectors and TASK_28 baseline policy; do not create another benchmark harness.
- [ ] Run relevant Windows AMD64, Linux AMD64, and Linux ARM64 validation and state architecture-specific limits.
- [ ] Update performance baselines, model compatibility, and known limitations with raw commands and environment details.

## 4. Non-goals

- Reimplementing existing direct packed execution for Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q8_1.
- Implementing every GGUF K-quant/IQ family in one task.
- Claiming GPTQ/AWQ/EXL2, NF4/FP4, or QLoRA because isolated primitives exist.
- Calling a packed kernel “end-to-end supported” without evidence that the model runtime dispatches to it.
- Duplicating TASK_28 profiling or benchmark infrastructure.
- Claiming GPU/TPU/NPU acceleration.

## 5. Exit criteria

- The existing packed execution baseline is traced and documented without duplicating prior TASK_28/TASK_30 work.
- One selected K-quant type is decoded and consumed by an integrated model execution path, or a documented NO-GO decision keeps that format unsupported.
- Numerical conformance, parser fuzz/security, memory accounting, lifecycle, and fallback behavior pass tests for any newly supported type.
- Benchmarks report isolated-kernel and end-to-end model effects separately and include a dequantized reference comparison.
