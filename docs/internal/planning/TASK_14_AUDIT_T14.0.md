# TASK 14 — Audit Record (T14.0): Runtime and Model Capability Audit

> **Task ID:** T14.0 — Runtime and model capability audit
> **Status:** Complete
> **Date:** 2026-12-07
> **Owner:** coding agent
> **Branch:** main
> **Scope:** Inventory existing inference/session, generation/KV cache, transformer, tokenizer, quantization, compiler, runtime, storage and interop contracts. Separate implemented primitives from complete model loading, parameter binding, generation and serving workflows. Create model support matrix. Select initial reference corpus.
>
> ## Progress update (T14.0 complete, T14.1 complete, T14.4 complete, T14.5 complete, T14.6 complete, T14.7 complete)
>
> T14.4 (architecture assembly and tokenizer binding for GGUF) is fully implemented:
> - `src/inference/gguf_model.go` + `src/inference/gguf_tokenizer.go` — `GGUFModelLoader` builds `ModelDescriptor` from GGUF metadata, constructs `transformer.DecoderOnlyModel`, binds GGUF tensors to model parameters via `nn.StateDict` + `nn.LoadStateDict`, binds a `data.Tokenizer` from GGUF tokenizer metadata (GPT-2 byte-BPE and SPM modes with strict validation, `tokenizer.ggml.tokens`/`merges`/special token IDs), and implements `LoadedModel.Forward()` via autograd + nn backend. `src/inference/gguf_tokenizer_test.go` proves encode/decode/special-token binding end-to-end.
> - `src/inference/model_artifact.go` — `LoadedModel` interface includes `Tokenizer() data.Tokenizer`.
> - `src/inference/gguf_model_test.go` and `src/inference/gguf_forward_test.go` — unit tests for name mapping, tensor name generation, and end-to-end load+forward on a synthetic GGUF file.
> - `src/errs/errors.go` — added `ErrUnsupportedArchitecture`, `ErrUnsupportedQuantization`, `ErrUnsupportedTokenizer`, `ErrMissingWeights`, `ErrIncompatibleTokenizer`.
>
> T14.5 (Quantized ONNX graph execution) is fully implemented:
> - `src/interop/onnx_registry.go` — closed executable registry (domain, opset, allowed attributes, input/output dtypes, shape rules, executable kernel per operator); validated by `ValidateMatrix`.
> - `src/interop/onnx_execute.go` — `ONNXExecutor` separates graph execution from parsing; executes nodes in order via the compute backend and registry kernels.
> - `src/interop/onnx_qdq.go` — `executeQuantizeLinear` and `executeDequantizeLinear` with scale/zero-point/axis validation, int8/uint8 support, and saturation.
> - `src/interop/onnx_qop.go` — selected QOperators `DynamicQuantizeLinear`, `MatMulInteger`, and `QLinearAdd` in Pure Go, each documented in the registry.
> - `src/interop/onnx_external.go` — bounded external tensor data loading with contained relative-path resolution (traversal/absolute/symlink rejection), offset/length validation, and SHA-256 checksum verification.
> - `src/interop/onnx_execute_test.go`, `src/interop/onnx_registry_test.go`, `src/interop/onnx_qop_test.go`, `src/interop/onnx_external_test.go` — execution, registry-closure, QOperator, and external-data tests.
>
> T14.6 (Generation and inference integration) is complete:
> - `src/inference/gguf_generate.go` — `GGUFGenerator` connects `ggufLoadedModel` to `generation.Generator`; `ForwardFn` full-recompute prefill/decode; bounded context, stop conditions, streaming, context cancellation.
> - `src/inference/gguf_batch.go` — `EvaluateBatchCompatibility` per model/dtype/quantization/sequence-length/cache-layout dimension, enforced by `GenerateBatch`/`GenerateBatchIDs` (sequential full-recompute execution).
> - `src/inference/gguf_generate_test.go` and `src/inference/gguf_batch_test.go` — generate, generate IDs, generate stream, limits rejection, nil tokenizer, stop on token, batch compatibility table, full-history decode, and context-limit tests.
> - `cmd/gguf/main.go` — inspect, validate, load, generate, benchmark CLI subcommands.
> - `cmd/gguf/main_test.go` — all CLI subcommands tested with synthetic GGUF file.
>
> Remaining T14.5 gaps: none in the declared subset (int4/uint4 and QOperator variants outside the registry remain explicitly unsupported).
> Remaining T14.6 gaps: none in the declared subset (batching compatibility is defined and enforced by `EvaluateBatchCompatibility` in `src/inference/gguf_batch.go`; batches execute sequentially with full-recompute forward — no padded batched forward or incremental KV-cache layout is claimed).
> T14.7 (Compatibility, security and parity evidence) is complete:
> - `src/inference/gguf_compat.go` — signed-off quantized compatibility manifest (five levels per combination, platform-pinned, deterministic JSON, tamper-rejecting validation), printed by `cmd/gguf manifest`.
> - `src/interop/onnx_parity_test.go` — isolated parity harness against independently written Pure Go reference formulas with pinned tolerances and METRIC error reporting; `src/inference/gguf_compat_test.go` load/generate metrics (load time, tokens/sec, heap delta, payload bytes).
> - `FuzzParseONNXExternalData` added alongside existing GGUF/ONNX fuzz seeds; external-data checksum/limit/traversal fixtures cover malformed-weight and revision-integrity checks.
>
> Remaining T14.7 gaps: none in the declared subset (no external-framework parity is claimed; native Linux test execution remains CI).
>
> T14.8 variant rejection is complete: GPTQ sparse variants and stale `g_idx` without `desc_act` are rejected, AWQ non-GEMM packings are rejected via `AWQConfig.Packing`, EXL2 sparse variants and out-of-subset per-group bit widths are rejected, and cross-scheme tensor feeds fail the target decoder's validation (`src/quantization/scheme_rejection_test.go`).
>
> Capability negotiation (T14.1) is implemented: `src/interop/onnx_capability.go` (`NegotiateONNXCapabilities`, `NegotiateONNXCapabilitiesWithRegistry`, `ONNXExecutor.NegotiateCapabilities`, `ValidateExecutableGraph`) distinguishes parser registration, closed-registry membership, and per-backend `Supports` evidence on representative invocations; covered by `src/interop/onnx_capability_test.go` and `cmd/gguf capabilities`.

## 1. Inventory of existing reusable primitives

| Area | Package | Key files | Status | Notes |
|---|---|---|---|---|
| GGUF reader (bounded) | `src/interop` | `gguf.go`, `gguf_test.go` | Implemented (T14.2) | Versi 2-3, overflow-safe, `io.ReaderAt` tensor regions, split rejection, fuzz/golden tests |
| GGML block decoding | `src/interop` | `ggml.go` | Implemented (T14.3) | F32, F16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1; `DequantizeGGMLTensor`, `DotGGMLTensorFloat32`; K-quants size-only |
| GPTQ dequantization | `src/quantization`, `src/interop` | `gptq.go`, `gptq_test.go`, `gptq.go` (interop) | Implemented (T14.8) | bits 2/4/8, group sizes, desc_act via g_idx |
| AWQ dequantization | `src/quantization`, `src/interop` | `awq.go`, `awq_test.go`, `quantized_linear.go` | Implemented (T14.8) | GEMM packing, 4-bit interleave undo, 8-bit natural |
| EXL2 dequantization | `src/quantization`, `src/interop` | `exl2.go`, `exl2_test.go`, `quantized_linear.go` | Implemented (T14.8) | per-group bits from qgroups, column bitstream, q_invperm |
| ModelRuntime lifecycle | `src/inference` | `model_runtime.go` | Implemented | load→validate→prepare→warmup→ready, bounded in-flight/queue, drain/close |
| Session + worker pool | `src/inference` | `session.go` | Implemented | fixed workers, bounded queue, cancellation, stats |
| TextModelBundle (Safetensors/HF) | `src/inference` | `text_bundle.go` | Implemented | Safetensors-based decoder-only load + generation |
| Model artifact contract | `src/inference` | `model_artifact.go` | Implemented (T14.1 partial) | ModelArtifact, ModelDescriptor, ModelManifest, LoadedModel, ModelSession |
| DecoderOnlyModel + architecture | `src/transformer` | `model.go`, `architecture.go`, `model_config.go` | Implemented | ArchitectureDescriptor registry, NewDecoderOnlyModel, Forward |
| Generation + KV cache | `src/generation` | `generate.go`, `kv_cache.go`, `cache_policy.go` | Implemented | autoregressive generate, KV cache, stop conditions |
| Tokenizer | `src/data` | `tokenizer.go`, `bpe.go`, `byte_tokenizer.go`, `unigram.go`, `wordpiece.go` | Implemented | BPE, byte, unigram, wordpiece; config from directory |
| ONNX parser/validator | `src/interop` | `onnx.go`, `onnx_proto.go`, `onnx_validate.go`, `onnx_types.go` | Implemented (parser only) | IR 7-10, opset 7-22, restricted operator subset; does NOT execute graphs |
| Safetensors reader/writer | `src/interop` | `safetensors.go`, `safetensors_reader.go`, `safetensors_writer.go` | Implemented | bounded parsing, dtype/shape validation, sharded index |
| Native container | `src/interop` | `native.go` | Implemented | GOTMODEL magic, header SHA-256, StateDict/checkpoint payload |
| Compiler | `src/compiler` | — | Implemented | typed graph IR, validation, optimization (not yet ONNX execution) |
| nn modules | `src/nn` | — | Implemented | Module, Parameter, StateDict, Context, layers, losses |
| autograd | `src/autograd` | — | Implemented | tape, reverse-mode, gradient accumulation |

## 2. Implemented primitives vs complete workflows

| Capability | Primitive exists | Complete workflow | Gap |
|---|---|---|---|
| Container parsing (GGUF) | ✅ `gguf.go` | ❌ No GGUF model assembly/execution | T14.4 |
| Quantized tensor decoding (GGML) | ✅ `ggml.go` | ❌ No quantized linear kernel execution | T14.4/T14.5 |
| Container parsing (ONNX) | ✅ `onnx.*` | ❌ No ONNX graph execution | T14.5 |
| QDQ / QOperator | ❌ None | ❌ No quantized ONNX execution | T14.5 |
| Model artifact contract | ✅ `model_artifact.go` | ❌ No Load implementation per format | T14.1/T14.4 |
| Architecture assembly (GGUF→GoTorch) | ✅ Partial (`gguf_model.go`) | ✅ Metadata→descriptor, tensor→param binding, Forward via autograd+nn (full-sequence, no KV cache yet) | T14.4 (partial) |
| Tokenizer binding | ✅ `data/` tokenizer | ❌ No GGUF tokenizer binding to model revision | T14.4 |
| Parameter binding (tensor→param) | ✅ Partial (`gguf_model.go`) | ✅ GGUF tensor → model parameter mapping via StateDict + LoadStateDict | T14.4 (partial) |
| Generation integration | ✅ `generation.Generator` | ❌ No GGUF model wired to Generator | T14.6 |
| Prefill/decode, KV cache | ✅ `generation.KVCache` | ❌ No GGUF session integration | T14.6 |
| CLI inspect/validate/load/generate | ❌ None | ❌ No offline CLI commands | T14.6 |
| Compatibility manifests | ❌ None | ❌ No signed-off per-model/quant manifests | T14.7 |
| Parity evidence vs external reference | ❌ None | ❌ No isolated test-harness parity | T14.7 |

## 3. Model support matrix (initial, planned — not yet claimed)

| Format | Architecture | Tokenizer | Quantization | Operators | Context | Platform | Parity evidence |
|---|---|---|---|---|---|---|---|
| GGUF | decoder-only (planned) | BPE/byte (planned) | F32/F16/Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q8_1 (planned) | — (planned) | — | Win/Linux AMD64, Linux ARM64 | none yet |
| ONNX | decoder-only (planned) | — (planned) | QDQ int8 (planned) | QDQ subset (planned) | — | Win/Linux AMD64, Linux ARM64 | none yet |
| Safetensors | decoder-only (experimental) | HF config (experimental) | none | nn subset | — | Win/Linux AMD64, Linux ARM64 | synthetic fixtures only |

## 4. Error classes defined for TASK_14

Added to `src/errs/errors.go`:

- `ErrUnsupportedArchitecture` — arsitektur model tidak termasuk subset TASK_14
- `ErrUnsupportedQuantization` — tipe kuantisasi tidak terdaftar atau tidak dieksekusi
- `ErrUnsupportedTokenizer` — aset/algoritme tokenizer tidak dapat diikat
- `ErrMissingWeights` — bobot parameter yang diperlukan tidak ada
- `ErrIncompatibleTokenizer` — kosakata tokenizer tidak cocok ukuran embedding

## 5. Initial reference corpus selection (planned)

Per TASK_14 §4 T14.0: select a small initial reference corpus based on existing GoTorch operators and architecture mappings; do not select architectures only because their file is available. Candidate: a tiny synthetic decoder-only model exported to GGUF (F32) and ONNX (QDQ), with pinned input/output and tolerance. Real-checkpoint parity comes only after pinned fixtures exist.

## 6. Files audited

`src/interop/gguf.go`, `src/interop/ggml.go`, `src/quantization/gptq.go`, `src/quantization/awq.go`, `src/quantization/exl2.go`, `src/interop/gptq.go`, `src/interop/quantized_linear.go`, `src/inference/model_runtime.go`, `src/inference/session.go`, `src/inference/text_bundle.go`, `src/inference/model_artifact.go`, `src/inference/model_artifact_test.go`, `src/transformer/model.go`, `src/transformer/architecture.go`, `src/transformer/model_config.go`, `src/generation/generate.go`, `src/generation/kv_cache.go`, `src/data/tokenizer.go`, `src/interop/onnx.go`, `src/interop/safetensors.go`, `src/errs/errors.go`.

## 7. Verification

- `go build ./...` passes.
- `go test ./...` passes.
- `go vet ./...` passes.
- `gofmt -l .` clean.

## 8. Acceptance (T14.0)

- [x] Baseline report lists existing reusable code
- [x] Missing capabilities identified (GGUF/ONNX model assembly, architecture assembly, tokenizer binding, quantized ONNX execution, generation integration, compatibility evidence)
- [x] Exact first model fixtures selected (synthetic GGUF decoder-only: vocab=8, hidden=4, layers=1, heads=2, ctx=8 — used in `TestGGUFLoadAndForward`)
