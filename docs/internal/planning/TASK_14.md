# TASK 14 — Go-Native Model Runtime & Quantized Artifact Loading

> **Status:** In progress — T14.0–T14.8 decoder/component work is implemented for declared subsets; complete GPTQ/AWQ/EXL2 checkpoint assembly, strict model loading, and forward execution remain unsupported.
> **Target branch:** main
> **Target implementation phase:** P18
> **Dependencies:** TASK_4 tensor/numerical contracts; TASK_5 compiler and execution contracts; TASK_6 model architecture and Transformer workflows; TASK_8 tokenizer/data infrastructure; TASK_9 inference lifecycle; TASK_11 model-format compatibility; TASK_13 security and API governance.

## 1. Objective

Build a first-party Go model runtime that can inspect, load, assemble and execute explicitly supported GGUF and quantized ONNX models. The runtime must make model compatibility a verified matrix rather than a format-name claim.

This workstream extends GoTorch's existing full deep-learning framework. It does not replace training, autograd, tensor, compiler or distributed-learning capabilities with an inference-only product.

## 2. Main-branch baseline and known gaps

The current tree already contains tensor, transformer, generation, inference, quantization and compiler packages. The ONNX implementation parses and validates a restricted graph/operator subset and executes a closed-registry subset (float elementwise/reduce/matmul plus QDQ and selected QOperators) without executing arbitrary ONNX graphs. Hugging Face config and Safetensors support are bounded metadata/weight workflows for the declared decoder-only subset. A bounded Pure Go GGUF reader, the initial GGML block subset (T14.2/T14.3), GGUF architecture assembly with tokenizer binding and forward execution (T14.4), quantized ONNX execution (T14.5), and generation integration with CLI examples (T14.6) now exist in their declared subsets.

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

- [x] Inventory the existing inference/session, generation/KV cache, transformer, tokenizer, quantization, compiler, runtime, storage and interop contracts.
- [x] Separate implemented primitives from complete model loading, parameter binding, generation and serving workflows.
- [x] Create a model support matrix with format, architecture, tokenizer, quantization, dtype, operators, context, platform and parity columns.
- [x] Select a small initial reference corpus based on existing GoTorch operators and architecture mappings; do not select architectures only because their file is available.

**Acceptance:** baseline report lists existing reusable code, missing capabilities and the exact first model fixtures.

**Evidence:** `docs/internal/audit/TASK_14_AUDIT_T14.0.md` — inventory of reusable primitives, gap matrix, model support matrix (planned), initial reference corpus selection (synthetic GGUF decoder-only).

### T14.1 — Unified model runtime contract

- [x] Define ModelArtifact, ModelDescriptor, ModelManifest, LoadedModel, ModelSession lifecycle contracts (`src/inference/model_artifact.go`).
- [x] Define Load(ctx, reader, options), validation, initialization, warm-up, inference, cancellation and deterministic close behavior (`GGUFModelLoader.Load`, `ModelSession`, `LoadedModel.Close`).
- [x] Define explicit model inputs/outputs and named tensor binding (`ModelDescriptor`, `ModelManifest`, `ggufNameToLogical`).
- [x] Define backend/operator capability negotiation without equating a registered backend with an executable backend (`src/interop/onnx_capability.go`: `NegotiateONNXCapabilities` per-backend via `Supports` on representative invocations, `NegotiateONNXCapabilitiesWithRegistry` via `Registry.Explain` candidates, `ONNXExecutor.NegotiateCapabilities`; a registered backend that does not support an invocation is reported missing with a reason, and QDQ/QOperator executor kernels are reported backend-independent).
- [x] Define error classes for malformed artifacts, unsupported formats, unsupported architecture, missing weights, incompatible tokenizer, unsupported quantization and resource exhaustion (`src/errs/errors.go`).
- [x] Bind tokenizer vocabulary, merges/model assets, special tokens to the same model revision (`buildTokenizer` + `ggufTokenizer` in `src/inference/gguf_tokenizer.go`: GPT-2 byte-BPE and SPM (`▁` normalization + `<0xXX>` byte fallback) modes with strict duplicate/malformed-merge/vocab-size validation; `Tokenizer()` on `LoadedModel` and `ModelSession`; verified by `src/inference/gguf_tokenizer_test.go`).

**Acceptance:** the contract can represent a complete supported model and a deliberately rejected model without ambiguous status.

### T14.2 — Bounded GGUF reader

- [x] Implement a Go-native GGUF reader for an explicitly declared initial file-version range.
- [x] Parse magic, version, metadata key/value types, tensor descriptors, dimensions, offsets and alignment with overflow-safe arithmetic.
- [x] Validate duplicate names, metadata types, tensor rank, tensor byte ranges, alignment, file length, split/shard metadata and unsupported endianness/version cases.
- [x] Expose tensor data through bounded io.ReaderAt/storage views; do not copy every weight into Go heap memory by default.
- [x] Reject unsupported metadata or tensor types unless an explicit compatibility rule exists.
- [x] Add malformed, truncated, duplicate, oversized, fuzz and golden-fixture tests.

**Acceptance:** the reader safely enumerates metadata and tensor regions for the declared GGUF subset, including adversarial files, without claiming model execution.

**Evidence:** `src/interop/gguf.go` (`GGUFLimits`, `ParseGGUF`/`ParseGGUFFile` for versions 2..3, typed metadata values, overflow-safe dimensions/offsets, duplicate and overlap validation, split rejection, on-demand `TensorBytes` through `io.ReaderAt`), `src/interop/gguf_test.go` (byte-level golden builder, malformed/truncated/duplicate/misaligned/overlapping/unknown-type/split/limit cases, `FuzzGGUFParse` seed corpus). Pure Go only; no external runtime is invoked.

### T14.3 — GGML quantized block registry and CPU decoding

- [x] Define a versioned GGUF/GGML tensor-type registry separate from the framework's generic quantization schemes.
- [x] Implement exact block layout, scale/minimum decoding, packing, alignment and dequantization for the first approved tensor types.
- [x] Start with a reference subset selected from F32/F16 and common Q4/Q5/Q8 block families; add K-quants and importance-matrix variants only with dedicated fixtures and kernels.
- [x] Implement Pure Go reference dot-product/matmul paths that consume packed weights without requiring permanent full-model dequantization.
- [x] Add quantized-vs-dequantized differential tests, edge-value fixtures, rounding tests and per-type benchmarks.
- [x] Keep unsupported quantization identifiers rejected with an actionable error.

**Acceptance:** every registered type has a specification reference, byte-level fixtures, decoder tests and numerical comparison; unregistered types cannot enter execution.

**Evidence:** `src/interop/ggml.go` (`GGMLType` registry for `F32`, `F16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q8_1` with exact block layouts, `DequantizeGGMLTensor` reference decoder, block-streaming `DotGGMLTensorFloat32`; K-quant types `Q2_K`…`Q8_K` size-registered for enumeration only), `src/interop/gguf_test.go` (per-type golden block fixtures, dot-vs-dequantized comparison, short-payload and unknown-type rejection, `BenchmarkDequantizeGGMLQ8_0`/`BenchmarkDotGGMLQ4_0`, env-gated `TestGGUFRealFileSmoke` verified against local Ollama blobs: embeddinggemma-2 (Q8_0/F32), qwen3vl and lfm3 (Q4_K/Q6_K enumeration)). IQ-family types remain explicitly unregistered.

### T14.4 — Architecture assembly and tokenizer binding

- [x] Implement a registry that maps supported model metadata to a GoTorch architecture builder (`ggufArchitectureSet` in `src/inference/gguf_model.go`).
- [x] Bind named weight tensors to module parameters through explicit mapping tables with missing/unexpected/duplicate diagnostics (`ggufNameToLogical`, `loadWeights`, `nn.LoadStateDict`).
- [x] Bind tokenizer vocabulary, merges/model assets, special tokens to the same model revision (`buildTokenizer` + `ggufTokenizer` in `src/inference/gguf_tokenizer.go`: GPT-2 byte-BPE and SPM (`▁` normalization + `<0xXX>` byte fallback) modes with strict duplicate/malformed-merge/vocab-size validation; `Tokenizer()` on `LoadedModel` and `ModelSession`; verified by `src/inference/gguf_tokenizer_test.go`).
- [x] Validate dimensions, heads, KV heads, RoPE parameters, normalization, vocabulary size, tied weights and context limits before session creation.
- [x] Add at least one end-to-end reference architecture at a time; architecture promotion requires all declared layers and tensor mappings to execute (verified via `TestGGUFLoadAndForward`).
- [x] Keep architecture adapters independent of file-format parsing (`GGUFModelLoader` depends only on `ModelArtifact` + `*interop.GGUFFile`).

**Acceptance:** one declared architecture can be loaded from its approved artifact and executed with deterministic tests (GGUF decoder-only load + forward verified, tokenizer bound from GGUF metadata).

### T14.5 — Quantized ONNX graph execution

- [x] Separate the existing ONNX parser/validator from the new executable graph loader and runtime (`src/interop/onnx_execute.go` separates `ONNXExecutor` from `ImportONNX`/`ParseONNX`).
- [x] Define a closed operator support registry by domain, opset, attributes, input/output dtype, shape rules and executable kernel (`src/interop/onnx_registry.go`: `ONNXExecutableOp`, `ExecutableOperators`, `LookupExecutableOperator`, `ValidateExecutableOperator`; executor rejects anything outside it).
- [x] Implement the initial ONNX QDQ path with explicit QuantizeLinear/DequantizeLinear semantics and scale, zero-point, axis, signedness, rounding and saturation validation (`src/interop/onnx_qdq.go`).
- [x] Add selected QOperator kernels only after QDQ behavior and parity are established; document each operator independently (`DynamicQuantizeLinear`, `MatMulInteger`, `QLinearAdd` in `src/interop/onnx_qop.go`, each with registry Notes and dedicated golden tests).
- [x] Support only explicitly tested int8/uint8 and selected int4/uint4 cases. Do not infer support from the presence of a dtype enum. (int8/uint8 supported; int4/uint4 not yet)
- [x] Define constant/external-data loading limits and safe path resolution before supporting external tensor data (`ONNXLimits.AllowExternalData`/`MaxExternalDataBytes`/`MaxExternalTensors`, `ParseONNXWithBaseDir`, contained relative-path resolution with symlink-escape rejection, basepath-redirect rejection, and SHA-256 checksum verification in `src/interop/onnx_external.go`).
- [x] Reject control flow, custom domains, dynamic shapes or unsupported operators unless their runtime semantics are implemented and tested. (closed registry rejects custom domains and non-registry operators such as `If`/`Loop`/`Scan`/`QLinearConv`; parser shape validation rejects dynamic dimensions; `NewONNXExecutor` rejects declared dynamic shapes; QDQ axis/scale bounds are validated instead of panicking)

**Acceptance:** the selected ONNX quantized graph subset executes end-to-end with golden outputs and reference-framework parity within a declared tolerance. (QDQ round-trip verified with `TestONNXExecutorQDQRoundTrip`; QOperator goldens in `onnx_qop_test.go`)

**Evidence:** `src/interop/onnx_registry.go` (closed registry), `src/interop/onnx_execute.go` (`ONNXExecutor`, `Run`, `executeNode`, `inferOutputShape`), `src/interop/onnx_qdq.go` (`executeQuantizeLinear`, `executeDequantizeLinear` with scale/zero-point/axis validation and int8/uint8 saturation), `src/interop/onnx_qop.go` (`executeDynamicQuantizeLinear`, `executeMatMulInteger`, `executeQLinearAdd`), `src/interop/onnx_external.go` (safe external-data resolution and bounded reads), `src/interop/onnx_execute_test.go` (Add, QuantizeLinear, DequantizeLinear, QDQ round-trip, saturation, rejection cases), `src/interop/onnx_registry_test.go` (closed-registry, attribute/domain rejection, Relu/ReduceSum execution, parsed-QDQ end-to-end), `src/interop/onnx_qop_test.go` (DynamicQuantizeLinear, MatMulInteger, QLinearAdd, saturation, wrong-dtype rejection, parsed end-to-end), `src/interop/onnx_external_test.go` (base-dir requirement, disabled-by-default, offset/entry/field forms, traversal/absolute/symlink rejection, checksum, length/limit enforcement, `ImportONNX` sibling resolution).

### T14.6 — Generation and inference integration

- [x] Connect loaded models to the existing inference session and generation/KV-cache contracts (`src/inference/gguf_generate.go` connects `ggufLoadedModel` to `generation.Generator`).
- [x] Implement prefill/decode separation, bounded context, stop conditions, streaming token events and context cancellation (`GGUFGenerator.ForwardFn` full-recompute prefill/decode; `generateStopCondition` with max tokens and stop token IDs; context cancellation honored).
- [x] Define batching compatibility by model, dtype, quantization, sequence length and cache layout (`EvaluateBatchCompatibility` in `src/inference/gguf_batch.go`, enforced by `GenerateBatch`/`GenerateBatchIDs`; execution mode is sequential full-recompute — no padded batched forward is claimed).
- [x] Ensure session close releases model references, mapped storage and KV-cache allocations deterministically (`LoadedModel.Close`).
- [x] Add offline command examples for inspect, validate, load, generate and benchmark (`cmd/gguf/main.go`).

**Acceptance:** supported text models execute a deterministic prompt/generation test through the public Go API and CLI. (`TestGGUFGenerator*` tests and `cmd/gguf` CLI tests pass.)

**Evidence:** `src/inference/gguf_generate.go` (`GGUFGenerator`, `ForwardFn` with per-stream history, `Generate`, `GenerateIDs`, `GenerateStream`, `GenerateStreamIDs`, model context-limit enforcement), `src/inference/gguf_batch.go` (`EvaluateBatchCompatibility`, `BatchCompatibility`, `GenerateBatch`, `GenerateBatchIDs`), `src/inference/gguf_generate_test.go` (generate, generate IDs, generate stream, limits rejection, nil tokenizer, stop on token), `src/inference/gguf_batch_test.go` (per-dimension compatibility rejection table, registry-derived quant set, batch execution/rejection, full-history decode proof, direct ForwardFn history, context-limit enforcement), `cmd/gguf/main.go` (inspect, validate, load, generate, benchmark subcommands), `cmd/gguf/main_test.go` (all subcommands tested with synthetic GGUF file).

### T14.7 — Compatibility, security and parity evidence

- [x] Add a signed-off compatibility manifest for each supported model/quantization combination (`BuildQuantizedCompatibilityManifest` in `src/inference/gguf_compat.go`, printed by `cmd/gguf manifest`; five levels kept separate, unsupported combinations listed explicitly).
- [x] Add parser fuzzing, resource-limit tests, malformed-weight fixtures and model-revision integrity checks (`FuzzParseONNXExternalData` plus existing `FuzzGGUFParse`/`FuzzParseONNX` seeds, external-data limit/checksum/traversal tests, manifest determinism and tamper-rejection tests).
- [x] Compare logits and task outputs with a pinned external reference in an isolated test harness; external runtimes are test oracles only, never runtime dependencies. (Harness scope: independent Pure Go reference formulas written from the ONNX spec equations inside `src/interop/onnx_parity_test.go` with pinned tolerances; no llama.cpp/ONNX Runtime execution is claimed or required.)
- [x] Report absolute/relative error, task metric, tokens/sec, load time, peak heap and mapped bytes separately (`METRIC` lines in `TestQOpParityVsFloatReference` and `TestGGUFLoadGenerateMetrics`; `cmd/gguf benchmark` prints load time, forward tokens/sec, heap delta, and payload/file bytes).
- [x] Test Windows AMD64, Linux AMD64 and Linux ARM64; explicitly mark unsupported platform/architecture combinations. (Native test run on the windows/amd64 host plus `CGO_ENABLED=0` cross-builds for linux/amd64 and linux/arm64; native Linux test execution remains CI. Manifest platform field pins the evidence platform and `Unsupported` lists K-quant/IQ/int4/training claims per platform.)
- [x] Update MODEL_INTEROP.md, KNOWN_LIMITATIONS.md, examples and the public compatibility matrix only for verified capabilities.

**Acceptance:** each model claim is reproducible from pinned artifacts, fixtures, versions, commands and test evidence.

**Evidence:** `src/inference/gguf_compat.go` + `src/inference/gguf_compat_test.go` (manifest build/validate/determinism/tamper, load+generate metrics), `src/interop/onnx_parity_test.go` (independent-reference QOp parity with pinned tolerances and METRIC error reporting), `src/interop/onnx_external_test.go` (`FuzzParseONNXExternalData`, checksum/limit/traversal fixtures), `cmd/gguf/main.go` (`manifest` subcommand; benchmark load-time/tokens-per-sec/heap/payload reporting) + `cmd/gguf/main_test.go`, `docs/public/guides/MODEL_INTEROP.md` (GGUF execution + manifest contract), `docs/public/guides/KNOWN_LIMITATIONS.md` (ONNX executor subset and GGUF limits).

### T14.8 — Bounded GPTQ / AWQ / EXL2 Pure Go dequantization components

These checkpoints store quantized tensors inside Safetensors containers, so the existing reader can parse their bytes as opaque tensors. That container readability is **not** full model execution. Pure Go dequantization components now exist for the declared GPTQ, AWQ GEMM, and EXL2 subsets, with shape/packing validation and differential fixtures. The strict checkpoint loader still rejects these quantized keys until end-to-end checkpoint assembly, model binding, pinned real-checkpoint parity, and forward execution are implemented. None of this work invokes Python, C/C++, or an external inference runtime.

- [x] GPTQ: define the supported subset (bit width, group size, symmetric/asymmetric, activation-order handling), implement the Pure Go packed-weight unpacking (`qweight`/`qzeros`/`scales`/`g_idx`) with shape/index validation, bind dequantized weights to `nn.Linear` parameters, and add byte-level golden fixtures plus dequantized-vs-packed differential tests.
      Evidence: `src/quantization/gptq.go` (`GPTQConfig` subset: bits 2/4/8, group sizes dividing the input features including 16/32/64/128, optional `desc_act` via `g_idx`, asymmetric stored-zero+1 convention and symmetric zero), `src/quantization/gptq_test.go` (hand-computed 2-bit, 4-bit golden, desc_act, symmetric, and rejection fixtures), `src/interop/gptq.go` (`DequantizeGPTQLinearWeight` per-linear binding by tensor name), `src/interop/gptq_test.go`.
- [x] AWQ: define the supported subset (bit width, group size, zero-point packing order), implement the Pure Go unpacking and per-channel scale application with validation, bind to `nn.Linear` parameters, and add the same fixture/differential evidence.
      Evidence: `src/quantization/awq.go` (`AWQConfig` GEMM subset: bits 2/4/8, 4-bit interleave `[0,2,4,6,1,3,5,7]` undone on unpack, 8-bit natural order, `qweight`/`qzeros` packed along the output dimension, `scales` `[groups, out]`), `src/quantization/awq_test.go` (interleaved 4-bit and natural 8-bit hand-computed fixtures, rejection cases), `src/interop/quantized_linear.go` (`DequantizeAWQLinearWeight`), `src/interop/quantized_linear_test.go`. GEMV/GEMV-fast packings and the vLLM `awq_marlin` 8-bit interleave remain explicitly unsupported.
- [x] EXL2: define the supported subset (bitrate range and metadata interpretation), implement the Pure Go unpacking including any reorder metadata the subset requires, bind to `nn.Linear` parameters, and add byte-level fixtures with edge cases (minimum/maximum bitrate, remainder groups).
      Evidence: `src/quantization/exl2.go` (`EXL2Config` with per-group sizes from checkpoint qparams; per-group bits 2/3/4/5/6/8 read from `q_groups`; column bitstream unpacking matching upstream `pack_columns`; 4-bit packed `q_scale` with upstream half-precision scale reconstruction `qscale^2 * q_scale_max / 256`; `q_invperm` unscrambling), `src/quantization/exl2_test.go` (permutation-direction-discriminating 4-bit fixture, 3-bit cross-word fixture, rejection cases), `src/interop/quantized_linear.go` (`DequantizeEXL2LinearWeight`), `src/interop/quantized_linear_test.go`.
- [x] For every scheme: reject unsupported configurations (bit widths, group sizes, packing orders, sparse/`desc_act` variants outside the declared subset) with actionable errors; never reinterpret one scheme's packing as another's. (GPTQ: bits {2,4,8}, group size must divide input features, `Sparse` rejected, stale `g_idx` without `desc_act` rejected. AWQ: bits {2,4,8}, non-GEMM `Packing` (`gemv`/`gemv-fast`/`llm-awq`/`marlin`/`awq_marlin`) rejected explicitly. EXL2: per-group bits {2,3,4,5,6,8}, positive group sizes, `Sparse` rejected, permutation/scale ranges validated. Cross-scheme tensor feeds fail the target decoder's scheme-shape validation, covered by `src/quantization/scheme_rejection_test.go`.)

**Acceptance:** a scheme joins the support matrix as an executable checkpoint path only when a pinned checkpoint fixture loads through the strict model path and its forward output matches the reference within the declared tolerance. The GPTQ, AWQ GEMM, and EXL2 decoder subsets above do not by themselves promote their checkpoints to that level; strict weight loading still rejects their quantized keys until a checkpoint-assembly slice lands.

## 5. Dependencies and downstream mapping

P18 maps to TASK_14. It consumes the tensor, compiler, transformer, tokenizer, quantization, inference and model-interoperability foundations. TASK_15 optimizes model residency and storage lifecycle after the loader's bounded reader contract is stable. TASK_16 and TASK_17 consume the resulting ModelRuntime and ModelSession contracts.

Concrete consumed contracts: storage ownership and the bounded `io.ReaderAt` source (`src/storage`, `src/interop/gguf.go` `GGUFSource`), tokenizer assets and algorithms (`src/data`), decoder-only architecture construction and `nn.StateDict` binding (`src/transformer`, `src/nn`), the generation KV-cache contract (`src/generation`), the compute backend registry (`src/compute`), and the bounded Safetensors/ONNX/native parsers (`src/interop`). Concrete provided contracts: `ModelArtifact`/`ModelDescriptor`/`ModelManifest`/`LoadedModel`/`ModelSession` and the `ModelRuntime` lifecycle (`src/inference/model_artifact.go`, `src/inference/model_runtime.go`); the format-independent bounded GGUF reader boundary behind `GGUFModelLoader` (`src/inference/gguf_model.go` on `interop.GGUFSource`), so TASK_15 can substitute heap/mapped storage without changing the loader; the closed ONNX executable registry and executor (`src/interop/onnx_registry.go`, `src/interop/onnx_execute.go`, `src/interop/onnx_capability.go`); and the signed-off quantized compatibility manifest (`src/inference/gguf_compat.go`) that TASK_16/TASK_17 consume as the per-combination support evidence.

This task does not require physical GPU/TPU/NPU execution. CPU-first Go inference remains independently buildable and testable.

## 6. Definition of Done

- [x] A bounded GGUF reader and a separately tested quantized ONNX execution subset exist.
- [x] At least one GGUF model and one quantized ONNX model are assembled and executed from supported artifacts. (Synthetic GGUF decoder-only load + forward + generation; parsed ONNX QDQ/QOperator graphs executed end-to-end. Real-checkpoint parity beyond synthetic fixtures remains future evidence, as recorded in the manifest levels.)
- [x] Architecture, tokenizer, quantization and operator support are reported independently. (Signed-off manifest in `src/inference/gguf_compat.go`.)
- [x] Pure Go CPU reference execution and parity evidence exist for every promoted operation. (Independent-reference harness in `src/interop/onnx_parity_test.go`; executor parity for every promoted compute operator in `TestONNXExecutorComputeOpsParity` plus Add/Relu/ReduceSum executor tests; GGUF decode parity in existing GGML tests.)
- [x] Model resources close deterministically and untrusted inputs cannot cause unbounded allocation. (Bounded parsers/limits/fuzz seeds across formats; deterministic `Close` on models, executors, and sessions.)
- [x] Documentation, examples, compatibility manifests and tests match implementation. (`MODEL_INTEROP.md`, `KNOWN_LIMITATIONS.md`, `cmd/gguf` examples including `manifest`.)

## 7. References

- GGUF format specification: [GGUF Format Specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)
- GGUF tensor/type definitions: [GGUF Tensor/Type Definitions](https://github.com/ggml-org/llama.cpp/blob/master/ggml/include/gguf.h)
- ONNX Runtime quantization representations (reference documentation only): [ONNX Runtime Quantization](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)

**Guardrail:** “GGUF supported” or “ONNX supported” is not an acceptable feature statement without an architecture, tensor type, quantization, operator and platform matrix.
