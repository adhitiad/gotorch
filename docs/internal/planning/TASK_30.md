# TASK 30 — Incremental LLM Inference & Real Checkpoint Qualification

> **Status:** Planned — documentation and acceptance specification only; no inference improvement is claimed.
> **Priority:** P1
> **Target branch:** \`main\`
> **Related:** [TASK.md](TASK.md) §3.2 · [TASK_14.md](TASK_14.md) · [TASK_18.md](TASK_18.md) · [TASK_20.md](TASK_20.md) · [TASK_22.md](TASK_22.md)

## 1. Problem statement

GoTorch already contains bounded GGUF/ONNX loading and inference functionality, generation paths, and inference-scheduling components such as KV block allocation and cache metadata. These pieces must not be conflated with a fully integrated incremental/paged transformer inference engine.

TASK_25 records the real quantized GGUF checkpoint-quality gate P22-006 as open. TASK_20 also records an open comparable benchmark gate P24-008; this task may produce model/runtime measurements but does not close the broader cross-platform benchmark gate by itself.

## 2. Goals

- Establish the exact supported model architecture, tensor, quantization, and checkpoint matrix.
- Implement and verify incremental token generation where the current path recomputes prior work.
- Integrate actual KV tensor storage with cache/block lifecycle and memory budgets.
- Connect batching and chunked prefill to real model execution rather than scheduler-only metadata.
- Qualify real quantized GGUF checkpoints for correctness and output quality.

## 3. Checklist

### T30.0 — Model and inference capability audit

- [ ] Inventory GGUF and ONNX readers, tensor mappings, tokenizer support, model assembly, and generation APIs.
- [ ] List supported model architectures and operators with source/test evidence.
- [ ] Distinguish parser/dequantizer coverage from end-to-end checkpoint execution.
- [ ] Inventory KV block allocator, cache metadata, prefix cache, scheduler, batching, and chunked-prefill components.
- [ ] Record known unsupported formats, tensor types, model families, and runtime behaviors.

### T30.1 — Incremental generation

- [ ] Define the model-facing prefill and decode contract.
- [ ] Implement decode steps that consume only the new token and required cached state.
- [ ] Verify generated logits/tokens against the existing reference path on deterministic fixtures.
- [ ] Cover EOS, maximum-token limits, sampling state, cancellation, and errors.
- [ ] Prove that cache state is not reused across incompatible model revisions or requests.

### T30.2 — KV tensor and block lifecycle integration

- [ ] Connect key/value tensor blocks to the existing allocator and cache metadata.
- [ ] Define block ownership, refcounts/leases, eviction, reuse, and close semantics.
- [ ] Enforce memory budgets before allocating or retaining cache blocks.
- [ ] Test cache correctness across repeated decode, request cancellation, and concurrent requests.
- [ ] Test prefix-cache reuse only when token prefix, model revision, adapter, and relevant inference settings match.
- [ ] Ensure a failed request cannot leak or corrupt another request's cache.

### T30.3 — Batching and prefill integration

- [ ] Connect continuous-batching admission and scheduling to real model execution.
- [ ] Connect chunked prefill to the actual prefill/decode path.
- [ ] Verify sequence padding/masking, request isolation, fairness, and bounded queue behavior.
- [ ] Measure whether any sequential fallback remains and document it explicitly.
- [ ] Test streaming output, backpressure, cancellation, and client disconnect.

### T30.4 — Real checkpoint and quantization qualification

- [ ] Select redistributable, checksum-pinned real GGUF fixtures with documented provenance/license.
- [ ] Test model load, tokenizer, tensor mapping, prefill, incremental decode, and close end-to-end.
- [ ] Compare logits or deterministic token outputs with a pinned reference runtime using declared tolerances.
- [ ] Measure output-quality behavior on a defined evaluation set; do not use a successful parser test as a quality result.
- [ ] Record quantization formats and tensor types actually executed.
- [ ] Keep GPTQ/AWQ/EXL2 and other formats out of the supported matrix until complete checkpoint execution is verified.

### T30.5 — Runtime reliability and performance

- [ ] Measure prefill latency, decode tokens/second, time-to-first-token, inter-token latency, memory/VRAM where applicable, and cache hit/eviction behavior.
- [ ] Separate model loading, prefill, decode, queue wait, and serialization time.
- [ ] Test malformed checkpoints, oversized tensors, invalid offsets, and memory-budget exhaustion.
- [ ] Test repeated create/run/cancel/close lifecycle and concurrent requests.
- [ ] Publish exact hardware, OS, Go version, model revision, quantization, and command.

### T30.6 — Documentation and open-gate reconciliation

- [ ] Update model interoperability, inference, quantization, and known-limitations documents.
- [ ] Close P22-006 only after real quantized GGUF quality evidence is reviewed.
- [ ] Keep P24-008 open until its full comparable cross-platform benchmark criteria are met.
- [ ] Run inference, interop, runtime, security/fuzz, and relevant CI tests.

## 4. Non-goals

- Claiming all GGUF or ONNX architectures are supported.
- Claiming GPTQ/AWQ/EXL2 end-to-end execution from isolated quantization primitives.
- Treating KV allocator metadata as proof of paged KV tensor execution.
- Treating scheduler-only continuous batching as batched model execution.
- Claiming a benchmark on one host closes cross-platform benchmark qualification.

## 5. Exit criteria

- Incremental prefill/decode works for a documented model subset.
- Actual KV tensors are connected to bounded block allocation and lifecycle.
- Batching/chunked prefill behavior is verified against real execution or explicitly marked unsupported.
- At least one real, checksum-pinned quantized GGUF checkpoint passes end-to-end correctness and quality qualification.
- P22-006 evidence is recorded; P24-008 is not closed by implication.
- Public model/quantization claims match tested reality.

## 6. Evidence record

Record checkpoint URL/license/revision/hash, architecture, tokenizer, quantization/tensor types, reference runtime, parity tolerance, evaluation set, hardware, commands, latency/memory metrics, and CI runs.

This planning document does not assert that paged KV execution or new quantization support already exists.
