# TASK 14 — Go-Native Model Runtime & Quantized Artifact Loading

> **Status:** Planned
> **Target branch:** main
> **Target implementation phase:** P18
> **Dependencies:** TASK_4 tensor/numerical contracts; TASK_5 compiler and execution contracts; TASK_6 model architecture and Transformer workflows; TASK_8 tokenizer/data infrastructure; TASK_9 inference lifecycle; TASK_11 model-format compatibility; TASK_13 security and API governance.

## 1. Objective

Build a first-party Go model runtime that can inspect, load, assemble and execute explicitly supported GGUF and quantized ONNX models. The runtime must make model compatibility a verified matrix rather than a format-name claim.

This workstream extends GoTorch's existing full deep-learning framework. It does not replace training, autograd, tensor, compiler or distributed-learning capabilities with an inference-only product.

## 2. Main-branch baseline and known gaps

The current tree already contains tensor, transformer, generation, inference, quantization and compiler packages. The ONNX implementation parses and validates a restricted graph/operator subset, but the published interoperability guide states that import/export does not execute arbitrary ONNX graphs. Hugging Face config and Safetensors support are bounded metadata/weight workflows; they do not by themselves assemble and execute a pretrained model. No GGUF reader is currently present.

Treat the following as separate capabilities:

1. Container parsing and integrity validation.
2. Quantized tensor/block decoding.
3. Architecture and tokenizer compatibility.
4. Parameter binding and model construction.
5. Operator/kernel execution.
6. Generation or task-specific inference.
7. Numerical parity and model-quality evidence.

A successful parser test is not a model-runtime acceptance test.

## 3. Design constraints

- The first-party model loader, parser, architecture assembly, operators, sampling and execution path must be Go-native.
- No mandatory Python interpreter, CGo, Rust, C/C++ inference runtime, llama.cpp process, ONNX Runtime process or external converter may be used by the supported runtime path.
- Existing optional optimized CPU backends remain isolated behind their current adapter/build-tag policy. Pure Go CPU kernels remain the mandatory correctness reference.
- A format is not an architecture. GGUF metadata does not imply that every architecture or quantized tensor type is executable.
- Quantized payloads must retain their exact format semantics. GGML block quantization must not be reinterpreted as generic INT4; ONNX scale, zero-point, axis, signedness and saturation rules must be preserved.
- Every model claim must identify format/version, architecture, tokenizer, tensor types, quantization types, operator set, context limits, inference task, platform and parity evidence.
- Model files and all nested metadata are untrusted. Apply file, tensor, string, rank, count, offset, alignment, graph-depth and total-allocation limits before allocation.
- Unsupported versions, architectures, operators, attributes and quantization forms fail explicitly; no silent fallback that changes semantics.

## 4. Work breakdown

### T14.0 — Runtime and model capability audit

- [ ] Inventory the existing inference/session, generation/KV cache, transformer, tokenizer, quantization, compiler, runtime, storage and interop contracts.
- [ ] Separate implemented primitives from complete model loading, parameter binding, generation and serving workflows.
- [ ] Create a model support matrix with format, architecture, tokenizer, quantization, dtype, operators, context, platform and parity columns.
- [ ] Select a small initial reference corpus based on existing GoTorch operators and architecture mappings; do not select architectures only because their file is available.

**Acceptance:** baseline report lists existing reusable code, missing capabilities and the exact first model fixtures.

### T14.1 — Unified model runtime contract

- [ ] Define ModelArtifact, ModelDescriptor, ModelManifest, LoadedModel, ModelSession and ModelRuntime lifecycle contracts.
- [ ] Define Load(ctx, reader, options), validation, initialization, warm-up, inference, cancellation and deterministic close behavior.
- [ ] Define explicit model inputs/outputs, named tensor binding, tokenizer binding, generation metadata and supported task types.
- [ ] Define backend/operator capability negotiation without equating a registered backend with an executable backend.
- [ ] Define error classes for malformed artifacts, unsupported formats, unsupported architecture, missing weights, incompatible tokenizer, unsupported quantization and resource exhaustion.

**Acceptance:** the contract can represent a complete supported model and a deliberately rejected model without ambiguous status.

### T14.2 — Bounded GGUF reader

- [ ] Implement a Go-native GGUF reader for an explicitly declared initial file-version range.
- [ ] Parse magic, version, metadata key/value types, tensor descriptors, dimensions, offsets and alignment with overflow-safe arithmetic.
- [ ] Validate duplicate names, metadata types, tensor rank, tensor byte ranges, alignment, file length, split/shard metadata and unsupported endianness/version cases.
- [ ] Expose tensor data through bounded io.ReaderAt/storage views; do not copy every weight into Go heap memory by default.
- [ ] Reject unsupported metadata or tensor types unless an explicit compatibility rule exists.
- [ ] Add malformed, truncated, duplicate, oversized, fuzz and golden-fixture tests.

**Acceptance:** the reader safely enumerates metadata and tensor regions for the declared GGUF subset, including adversarial files, without claiming model execution.

### T14.3 — GGML quantized block registry and CPU decoding

- [ ] Define a versioned GGUF/GGML tensor-type registry separate from the framework's generic quantization schemes.
- [ ] Implement exact block layout, scale/minimum decoding, packing, alignment and dequantization for the first approved tensor types.
- [ ] Start with a reference subset selected from F32/F16 and common Q4/Q5/Q8 block families; add K-quants and importance-matrix variants only with dedicated fixtures and kernels.
- [ ] Implement Pure Go reference dot-product/matmul paths that consume packed weights without requiring permanent full-model dequantization.
- [ ] Add quantized-vs-dequantized differential tests, edge-value fixtures, rounding tests and per-type benchmarks.
- [ ] Keep unsupported quantization identifiers rejected with an actionable error.

**Acceptance:** every registered type has a specification reference, byte-level fixtures, decoder tests and numerical comparison; unregistered types cannot enter execution.

### T14.4 — Architecture assembly and tokenizer binding

- [ ] Implement a registry that maps supported model metadata to a GoTorch architecture builder.
- [ ] Bind named weight tensors to module parameters through explicit mapping tables with missing/unexpected/duplicate diagnostics.
- [ ] Bind tokenizer vocabulary, merges/model assets, special tokens and generation configuration to the same model revision.
- [ ] Validate dimensions, heads, KV heads, RoPE parameters, normalization, vocabulary size, tied weights and context limits before session creation.
- [ ] Add at least one end-to-end reference architecture at a time; architecture promotion requires all declared layers and tensor mappings to execute.
- [ ] Keep architecture adapters independent of file-format parsing.

**Acceptance:** one declared architecture can be loaded from its approved artifact, tokenized, executed and decoded with deterministic tests.

### T14.5 — Quantized ONNX graph execution

- [ ] Separate the existing ONNX parser/validator from the new executable graph loader and runtime.
- [ ] Define a closed operator support registry by domain, opset, attributes, input/output dtype, shape rules and executable kernel.
- [ ] Implement the initial ONNX QDQ path with explicit QuantizeLinear/DequantizeLinear semantics and scale, zero-point, axis, signedness, rounding and saturation validation.
- [ ] Add selected QOperator kernels only after QDQ behavior and parity are established; document each operator independently.
- [ ] Support only explicitly tested int8/uint8 and selected int4/uint4 cases. Do not infer support from the presence of a dtype enum.
- [ ] Define constant/external-data loading limits and safe path resolution before supporting external tensor data.
- [ ] Reject control flow, custom domains, dynamic shapes or unsupported operators unless their runtime semantics are implemented and tested.

**Acceptance:** the selected ONNX quantized graph subset executes end-to-end with golden outputs and reference-framework parity within a declared tolerance.

### T14.6 — Generation and inference integration

- [ ] Connect loaded models to the existing inference session and generation/KV-cache contracts.
- [ ] Implement prefill/decode separation, bounded context, stop conditions, streaming token events and context cancellation.
- [ ] Define batching compatibility by model, dtype, quantization, sequence length and cache layout.
- [ ] Ensure session close releases model references, mapped storage and KV-cache allocations deterministically.
- [ ] Add offline command examples for inspect, validate, load, generate and benchmark.

**Acceptance:** supported text models execute a deterministic prompt/generation test through the public Go API and CLI.

### T14.7 — Compatibility, security and parity evidence

- [ ] Add a signed-off compatibility manifest for each supported model/quantization combination.
- [ ] Add parser fuzzing, resource-limit tests, malformed-weight fixtures and model-revision integrity checks.
- [ ] Compare logits and task outputs with a pinned external reference in an isolated test harness; external runtimes are test oracles only, never runtime dependencies.
- [ ] Report absolute/relative error, task metric, tokens/sec, load time, peak heap and mapped bytes separately.
- [ ] Test Windows AMD64, Linux AMD64 and Linux ARM64; explicitly mark unsupported platform/architecture combinations.
- [ ] Update MODEL_INTEROP.md, KNOWN_LIMITATIONS.md, examples and the public compatibility matrix only for verified capabilities.

**Acceptance:** each model claim is reproducible from pinned artifacts, fixtures, versions, commands and test evidence.

## 5. Dependencies and downstream mapping

P18 maps to TASK_14. It consumes the tensor, compiler, transformer, tokenizer, quantization, inference and model-interoperability foundations. TASK_15 optimizes model residency and storage lifecycle after the loader's bounded reader contract is stable. TASK_16 and TASK_17 consume the resulting ModelRuntime and ModelSession contracts.

This task does not require physical GPU/TPU/NPU execution. CPU-first Go inference remains independently buildable and testable.

## 6. Definition of Done

- [ ] A bounded GGUF reader and a separately tested quantized ONNX execution subset exist.
- [ ] At least one GGUF model and one quantized ONNX model are assembled and executed from supported artifacts.
- [ ] Architecture, tokenizer, quantization and operator support are reported independently.
- [ ] Pure Go CPU reference execution and parity evidence exist for every promoted operation.
- [ ] Model resources close deterministically and untrusted inputs cannot cause unbounded allocation.
- [ ] Documentation, examples, compatibility manifests and tests match implementation.

## 7. References

- GGUF format specification: [GGUF Format Specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)
- GGUF tensor/type definitions: [GGUF Tensor/Type Definitions](https://github.com/ggml-org/llama.cpp/blob/master/ggml/include/gguf.h)
- ONNX Runtime quantization representations (reference documentation only): [ONNX Runtime Quantization](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)

**Guardrail:** “GGUF supported” or “ONNX supported” is not an acceptable feature statement without an architecture, tensor type, quantization, operator and platform matrix.
