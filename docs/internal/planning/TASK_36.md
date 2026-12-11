# TASK 36 — GGUF K-Quant Extension & Direct CPU Qualification

> **Status:** Complete — T36.0–T36.4 finished 2026-12-11. Exactly one K-quant type (Q6_K) was selected on a pinned redistributable checkpoint (T36.0), given a Pure Go reference decoder and manifest entry (T36.1), direct packed CPU execution behind opt-in `PackedWeights` (T36.2), numerical/security/memory conformance (T36.3), and end-to-end packed-vs-dequantized qualification on the real checkpoint with identical generated tokens and prefix-identical greedy parity vs a pinned Ollama/llama.cpp reference (T36.4). Evidence: `docs/internal/audit/TASK_36_AUDIT_T36.0.md`–`TASK_36_AUDIT_T36.4.md`. Performance numbers are labeled local dirty-tree measurements (not a clean TASK_28 baseline); Linux ARM64 evidence is cross-build only in this session, with native CI remaining the source of truth on push.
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

- [x] Trace the existing six packed GGML types from `GGUFModelLoader.bindPackedWeights` through `nn.PackedLinear`/`PackedEmbedding` and `compute.PackedMatVec`. (Evidence: `docs/internal/audit/TASK_36_AUDIT_T36.0.md` §2 — full chain traced file:line, including the separate tensor-source packed path and the 32-element block assumption T36.2 must resolve.)
- [x] Reconcile TASK_28 and TASK_30 evidence; do not count existing Q4_0/Q8_0 implementation or tests as new TASK_36 work. (Evidence: audit §3 — TASK_28 baseline/gate policy inherited unchanged; TASK_30 Q4_0 packed qualification recorded as prior work; its goldens are file-specific and not transferable to the Q6_K fixture.)
- [x] Inventory currently rejected K-quant/IQ types in the parser, dequantizer, compatibility manifest, and runtime. (Evidence: audit §4 — per-layer rejection table; a single K tensor currently fails the whole load in both dense and packed modes, and IQ-family types fail at parse.)
- [x] Select exactly one first K-quant type using a real checkpoint, license/provenance, tensor prevalence, operator coverage, and expected memory/performance benefit. (Evidence: audit §5–§6 — **Q6_K selected**; on `qwen2.5-0.5b-instruct-q6_k.gguf` @9217f5db… (Apache-2.0, SHA-256 pinned in audit §5.4) Q6_K×24 `ffn_down` tensors are the only undecodable type, so one decoder unlocks end-to-end execution; Q4_K was rejected because the `q4_k_m` file keeps 12 Q6_K tensors that would still fail load, and the local qwen3vl blob is unsupported-architecture/multimodal.)
- [x] Record a GO/NO-GO design decision before implementation; if no supported real workload justifies it, defer implementation explicitly. (Evidence: audit §6 — **GO for Q6_K** with pre-agreed no-go/stop triggers deferred to their owning stages; no implementation was written under T36.0.)

### T36.1 — K-quant format contract and reference decoder

- [x] Specify block layout, quantization scales/minimums, sub-block metadata, alignment, tensor dimensions, and byte-size arithmetic for the selected type. (Evidence: `docs/internal/audit/TASK_36_AUDIT_T36.1.md` §1 — Q6_K 210-byte block layout (ql/qh/scales[16]/d), per-element reconstruction formula, alignment and dimension constraints, pinned from upstream ggml `block_q6_K`/`dequantize_row_q6_K` retrieved 2026-12-11 and restated in `src/interop/ggml_q6k.go` comments.)
- [x] Implement a bounded Pure Go reference decoder with malformed/truncated/overflow rejection. (Evidence: audit §2 — `decodeQ6KBlock` in new `src/interop/ggml_q6k.go`, registry `decodable` + `GGMLTypes()` extended for Q6_K only; rejection cases tested in `TestQ6KRejections`.)
- [x] Add golden fixtures pinned to independent reference outputs and declare operation-specific tolerances. (Evidence: audit §3 — hand-derived dyadic golden blocks with exact expected values, bitwise randomized differential vs an independently formulated per-element formula, multi-block/dot checks; declared tolerances: bitwise for decode, `1e-6` relative-bound for dot; external-runtime parity tolerances remain T36.4.)
- [x] Extend the compatibility manifest only for the exact selected tensor type and shape/dtype constraints. (Evidence: audit §4 — `gguf/Q6_K/float32` entries now generated (executable via reference path, `parity_verified=false`), `Unsupported` updated to keep direct packed execution explicitly pending, batch-compatibility follows the registry; executable level backed by synthetic-fixture evidence `TestGGUFLoadQ6KReferenceForward`.)

### T36.2 — Direct packed CPU kernel integration

- [x] Extend the packed-weight representation and `PackedMatVec` (or the audited equivalent) for the selected type without changing existing packed-type semantics. (Evidence: `docs/internal/audit/TASK_36_AUDIT_T36.2.md` §1 — additive `PackedGGMLQ6_K` type, new `packed_q6k.go` decoder mirroring upstream loop structure, `PackedDot` block buffer widened 32→256; existing packed tests/benchmark allocations unchanged.)
- [x] Bind the selected checkpoint tensors directly to packed model projections/embeddings where supported. (Evidence: audit §2/§4 — `packedGGMLTypeOf` += Q6_K behind a 256-row eligibility guard; env-gated smoke on the pinned real checkpoint binds 24/24 Q6_K `ffn_down` tensors as `PackedLinear` and generates.)
- [x] Ensure the hot execution path does not materialize a full float32 weight copy when claiming direct packed execution. (Evidence: audit §2 — bound projector holds only packed bytes, asserted byte-equal to the source blocks; per-block decode into a stack buffer in `PackedMatVec`; tensor-source path reports `usedPacked=true`.)
- [x] Expose selected backend and fallback/dequantization reasons; preserve an explicit reference fallback. (Evidence: audit §3 — concrete projector type + `PackedType()` inspection, row-ineligible tensors fall back dense by test, opt-in `PackedWeights` default stays dense, manifest `Unsupported` note corrected.)
- [x] Verify cancellation, repeated execution, concurrent requests, close, and memory-budget ownership. (Evidence: audit §4 — repeated/concurrent generation equality, pre-canceled context error, `-race` passes for inference Q6_K and compute packed tests, budget admission/release and clean `Close` accounting tests.)

### T36.3 — Numerical, security, and memory conformance

- [x] Compare packed kernel outputs with the Pure Go reference decoder for varied values, edge blocks, tails, dimensions, and special values. (Evidence: `docs/internal/audit/TASK_36_AUDIT_T36.3.md` §1 — special super-scales (Inf/NaN/−0/subnormal/max-finite), extreme code/scale edge blocks, 256/768/4864-element rows, varied MatVec shapes, and extreme inputs, compared against the independent formula and the interop decoder.)
- [x] Set format- and operation-specific absolute/relative tolerances from independent evidence. (Evidence: audit §2 — bitwise for decode/dot/matvec by identical arithmetic order, NaN-class equality for specials, declared `1e-9`/`1e-6` bounds where conversion machinery differs; external-runtime token tolerances remain T36.4.)
- [x] Fuzz the selected format decoder and test malformed metadata, truncated blocks, integer overflow, and budget exhaustion. (Evidence: audit §3 — 60s/30s/30s fuzz runs over three targets with clean results, malformed-metadata/truncation rejections, overflow arithmetic tests, and two-phase budget exhaustion including a clean zero-residual assertion.)
- [x] Measure packed resident bytes, any materialized reference copy, temporary workspace, peak RSS, and request-level allocation. (Evidence: audit §4 — deterministic synthetic accounting (840 B packed vs 4096 B F32) and real-checkpoint measurement (354.859.008 B packed resident over 168 projectors vs 1.431.306.240 B F32 equivalent; heap/sys and request allocation recorded with method caveats; RSS unavailable on Windows via the repo helper stub and recorded as such).

### T36.4 — End-to-end performance and portability evidence

- [x] Benchmark the selected real model's prefill and decode, not only a standalone kernel. (Evidence: `docs/internal/audit/TASK_36_AUDIT_T36.4.md` §2 — env-gated `TestGGUFRealQ6KPerfEvidence` following the TASK_30 perf pattern measures parse/load/prefill/decode on the pinned real Q6_K checkpoint; isolated-kernel medians reported separately in §3.)
- [x] Report model loading time, peak RSS, TTFT, tokens/second, and per-token latency separately. (Evidence: audit §2 table — load/bind, TTFT, prefill, decode inter-token mean and tok/s, total request, and 50 ms-sampled peak RSS reported per phase for both modes, with single-run and sampling caveats.)
- [x] Compare packed and dequantized reference paths on the same host, model revision, prompt, sequence length, and backend settings. (Evidence: audit §2 — separate packed/dense process invocations on the identical file/prompt/8 tokens; generated token IDs identical between modes, and greedy packed outputs prefix-identical to a pinned Ollama/llama.cpp raw reference on 4/4 quality prompts.)
- [x] Reuse TASK_12 benchmark collectors and TASK_28 baseline policy; do not create another benchmark harness. (Evidence: audit §1/§3 — existing `BenchmarkPackedMatVec*` functions run under TASK_28 collector settings (`GOAMD64=v1`, `CGO_ENABLED=0`, 200 ms × 5) and the TASK_30 stage/tracer/stream measurement pattern reused; the local dirty-tree caveat is recorded instead of advancing any clean baseline.)
- [x] Run relevant Windows AMD64, Linux AMD64, and Linux ARM64 validation and state architecture-specific limits. (Evidence: audit §4 — native Windows AMD64 tests/perf, functional Linux AMD64 execution of cross-compiled test binaries under WSL2, Linux ARM64 cross-build only with native execution explicitly deferred to the CI matrix on push; limits stated per platform.)
- [x] Update performance baselines, model compatibility, and known limitations with raw commands and environment details. (Evidence: audit §5–§6 — new TASK_36 section in `PERFORMANCE_BASELINES.md` with raw commands/environment/caveats, measured summary in `MODEL_INTEROP.md`, and the two stale packed-wiring statements corrected in `KNOWN_LIMITATIONS.md` and `MEMORY_MODEL.md`.)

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
