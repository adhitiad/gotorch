# TASK 6 — Transformer, LLM & Multimodal Engine

> **Status:** Planned
> **Target branch:** `main`
> **Related published contracts:** `docs/public/api/NEURAL_NETWORKS.md`, `MODEL_INTEROP.md`, `AI_ECOSYSTEM.md`, `CORE_CONTRACTS.md`
> **Dependencies:** TASK_4 tensor/numerical semantics; TASK_5 compiler/kernel execution; TASK_8 data/tokenizer infrastructure.

## 1. Objective

Deliver complete, testable model workflows for Transformer, LLM, vision, audio, and multimodal workloads using GoTorch's Go-native packages.

The current main branch already contains neural-network and transformer primitives such as Linear, embeddings, normalization, RoPE, attention including MHA/GQA/MQA, convolution/pooling, losses, optimizers, and selected architecture metadata mappings. Current Hugging Face config mappings for Llama, Mistral, and Qwen2 are experimental metadata mappings: parsing configuration does not by itself construct a complete pretrained model, load all weights, or provide full generation compatibility. TASK_6 closes that gap incrementally.

Do not claim support for every Transformers architecture from one decoder block or a successful config parse.

## 2. Design constraints

- Framework implementation, model construction, tokenization adapters, and runtime integration owned by GoTorch remain Go-native.
- Do not add Python, C++, Rust, or vendor runtimes as mandatory core dependencies.
- External Go ecosystem libraries may be evaluated as optional adapters; their functionality must not be attributed to GoTorch unless integrated, tested, and documented.
- Every architecture is supported through an explicit compatibility manifest.
- Weight loading is bounded and treats all external artifacts as untrusted.
- Inference, generation, and training support are separate claims and require separate tests.

## 3. Work breakdown

### T6.0 — Model and operator capability audit

- [ ] Audit `src/transformer`, `src/nn`, `src/peft`, `src/interop`, `src/tokenizer` or actual tokenizer package, `src/generation`, `src/inference`, and examples.
- [ ] Inventory implemented primitives versus complete architectures, weight loaders, tokenizers, generation loops, and multimodal paths.
- [ ] Build architecture matrix covering config, tokenizer, weight layout, dtype, attention variant, model construction, forward parity, generation, and training.
- [ ] Identify missing operations and feed tensor/compiler gaps back to TASK_4/TASK_5 rather than creating duplicate kernels.

**Acceptance:** every model support statement is linked to runnable fixture and parity evidence.

### T6.1 — Transformer architecture registry

- [ ] Define versioned architecture descriptors and model configuration schemas.
- [ ] Map embedding, positional encoding, normalization, attention, MLP/FFN, residual, masking, and output head components.
- [ ] Build complete encoder, decoder-only, and encoder-decoder stack abstractions where justified.
- [ ] Add parameter-name mapping and tied-weight semantics.
- [ ] Validate model dimensions, head divisibility, KV head ratios, intermediate dimensions, and context limits before allocation.
- [ ] Keep custom model layers behind extension contracts without bypassing tensor/autograd validation.

**Acceptance:** declared architecture can be instantiated from a validated config and pass deterministic forward tests.

### T6.2 — LLM inference primitives

- [ ] Complete causal/padding masks, stable softmax, positional encoding/RoPE, MHA/GQA/MQA, residual and normalization coverage.
- [ ] Implement KV cache interface with bounded memory, ownership, append/slice, reset, and batch semantics.
- [ ] Evaluate paged KV cache and block allocator after simple cache correctness is established.
- [ ] Add greedy, temperature, top-k, top-p, repetition penalty, stop token, and max-token generation policies.
- [ ] Add streaming token output and cancellation.
- [ ] Define deterministic generation mode and seed behavior.
- [ ] Add long-context, batch, and cache/no-cache parity tests.

**Acceptance:** generation output matches reference semantics for supported models; cache-enabled and cache-disabled paths pass declared parity tolerance.

### T6.3 — Tokenizer and text pipeline

- [ ] Define tokenizer interface for encode, decode, special tokens, offsets where available, and vocabulary identity.
- [ ] Support explicitly selected tokenizer formats/algorithms such as BPE, WordPiece, or SentencePiece as separate capabilities.
- [ ] Implement bounded vocabulary/merge loading and malformed-tokenizer rejection.
- [ ] Add Unicode, normalization, byte fallback, special-token, truncation, and padding tests.
- [ ] Link tokenizer identity/version to model compatibility manifests.
- [ ] Add streaming prompt and chat-template handling with explicit template versions.

**Acceptance:** tokenizer fixtures reproduce expected token IDs and round-trip behavior for each declared tokenizer/model pair.

### T6.4 — Pretrained model loading and compatibility

- [ ] Extend bounded config and generation metadata parsing only when the corresponding architecture path is executable.
- [ ] Load sharded Safetensors into validated state dictionaries with deterministic key mapping.
- [ ] Implement model construction and parameter binding for a small, explicit model set before expanding.
- [ ] Validate missing/unexpected keys, tensor shapes, tied weights, dtype conversion, and shard coverage.
- [ ] Add model manifest with architecture, revision, tokenizer, weight shards, dtype, and supported inference modes.
- [ ] Add end-to-end loading tests that do not require Python export.
- [ ] Keep unsupported `.pt`, pickle, or arbitrary serialized objects rejected unless a separately reviewed safe conversion path exists.

**Acceptance:** each architecture is marked supported/experimental/planned based on complete load-and-run tests, not config recognition.

### T6.5 — Quantization and efficient LLM execution

- [ ] Integrate declared INT8/INT4/NF4/FP4 tensor semantics from TASK_4.
- [ ] Add weight-only quantization for supported linear layers.
- [ ] Add quantized matmul kernels only where numerical and performance evidence exists.
- [ ] Define activation/compute precision, accumulation precision, scales, group size, and conversion costs.
- [ ] Measure memory reduction and model-output quality.
- [ ] Keep QLoRA training workflow with TASK_7.

**Acceptance:** every quantized architecture has model-level output/quality checks and memory measurements.

### T6.6 — Vision, audio, and multimodal engine

- [ ] Define modality-specific tensor, preprocessing, sequence, timestamp, mask, and sampling contracts.
- [ ] Add image decode/preprocessing and patch/vision encoder primitives.
- [ ] Add audio waveform, resampling, framing, spectrogram/mel, and supported encoder/decoder primitives.
- [ ] Define video frame sampling, timestamps, spatial metadata, and bounded decode.
- [ ] Define modality projection and cross-attention/fusion blocks.
- [ ] Add text-image, text-audio, and video-text workflows only as their components become testable.
- [ ] Treat codecs and media parsers as untrusted inputs with file/resource limits.

**Acceptance:** each modality has end-to-end input-to-output fixture and bounded resource tests; no generic multimodal support claim from one modality demo.

### T6.7 — Fine-tuning adapters and model export

- [ ] Integrate LoRA adapter injection, trainable parameter selection, save/load, merge/unmerge, and rank/alpha configuration.
- [ ] Test base model preservation and adapter parity.
- [ ] Add IA3/prompt/prefix tuning only after LoRA lifecycle is stable.
- [ ] Export model configuration, state dictionary, tokenizer metadata, and compatibility manifest.
- [ ] Define artifact versioning and safe round-trip tests.

**Acceptance:** adapter and base-weight files can be loaded, validated, applied, and round-tripped in a clean Go-only workflow.

### T6.8 — Verification and model support publication

- [ ] Maintain public model/architecture/tokenizer/dtype/backend matrix.
- [ ] Add deterministic golden forward and generation fixtures.
- [ ] Add memory/latency benchmarks for prefill, decode, KV cache, quantization, and batch sizes.
- [ ] Add cancellation, malformed config, corrupt shard, missing key, OOM budget, and long-context tests.
- [ ] Keep documentation consistent with exact tested models and revisions.

**Acceptance:** no unsupported architecture or modality is described as usable; every supported row links to executable verification.

## 4. Dependencies and downstream mapping

TASK_6 depends on TASK_4 operations/autograd and TASK_5 compiled execution. It feeds TASK_7 training, TASK_8 multimodal data, TASK_9 serving, TASK_10 model hub, TASK_11 compatibility, and TASK_12 workload benchmarks.

## 5. Definition of Done

- [ ] At least one declared model family has a full config-to-weights-to-tokenize-to-inference/generation path.
- [ ] Additional architectures each have their own compatibility and parity fixtures.
- [ ] Tokenizer/weights/model config versions are recorded.
- [ ] Memory/resource and security limits are tested.
- [ ] Optional quantization and adapter paths have separate support claims.
- [ ] Clean Go-only build/load/infer flow works for the supported path.

## 6. Progress

| Area                   | Main baseline                                     | Required gap closure                      |
| ---------------------- | ------------------------------------------------- | ----------------------------------------- |
| Transformer primitives | Existing NN/transformer API                       | Complete architecture stacks and parity   |
| HF metadata            | Experimental Llama/Mistral/Qwen2 metadata mapping | Build, bind weights, and run model        |
| Tokenizer              | Ecosystem/tooling coverage varies                 | Native supported tokenizer matrix         |
| LLM generation         | Partial primitives                                | Complete decode loop and KV cache         |
| Quantized LLM          | Quantization foundations                          | Model-level quality/performance evidence  |
| Vision/audio/video     | Not a broad complete workflow                     | Modality pipeline and end-to-end fixtures |
| LoRA/PEFT              | Adapter/NN foundations                            | Full model lifecycle and parity           |

**Guardrail:** a transformer block, a model config parser, or a weight reader is not a complete LLM engine.
