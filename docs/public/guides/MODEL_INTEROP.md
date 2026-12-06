# Model Interoperability Compatibility Matrix

## Scope

This document records the executable compatibility matrix. The source of truth is `src/interop`: `Operators`, `DTypes`, `LookupOperator`, `LookupDType`, `ValidateOperator`, `ValidateDType` and `ValidateMatrix`. A bounded Safetensors reader and writer is available. A versioned native container with integrity metadata is available. A bounded ONNX `ModelProto` importer produces a validated graph representation; A matching exporter is available. Neither executes models. Bounded Hugging Face `config.json` and `generation_config.json` parsers map metadata to registered GoTorch architecture primitives. For the shared llama/mistral/qwen2 decoder-only layout, `BuildAndLoadDecoderOnlyModel` additionally constructs the model and strict-loads sharded Safetensors weights into it (see the model support matrix below); other families remain metadata mappings only and claim no weight loading. `ExportDecoderOnlyModel`/`LoadModelBundle` round-trip a model bundle (config, weights, tokenizer assets, optional LoRA adapter, manifest). Versioned compatibility manifests and parity fixtures cover config, tokenizer, weights, dtype and declared inference operations. A manifest records support per architecture and artifact layout; it does not execute a model.

`CompatibilityMatrixVersion` is currently `2`. Any change to an opset range, dtype token, architecture mapping, status or GoTorch operation mapping must be reviewed as a compatibility change and reflected in this document in the same commit. The Hugging Face metadata contract has its own explicit `HuggingFaceMetadataVersion = 1`; the sharded index subset has `SafetensorsIndexVersion = 1`; the manifest subset has `ManifestVersion = 2`.

## Status semantics

| Status | Meaning |
|---|---|
| `planned` | Declared target mapping. No format reader/writer is implemented yet. |
| `experimental` | An implementation exists but is not covered by full parity tests. |
| `supported` | An implementation exists and its acceptance tests pass. |
| `unsupported` | Deliberately rejected. Loading must fail with an actionable error. |

Hugging Face dtype tokens and the `llama`, `mistral` and `qwen2` config mappings are `experimental`; `bert` and `gpt2` stay `planned`. Implemented ONNX, Safetensors and native dtypes stay `experimental`: compatibility manifests and parity fixtures do not promote registry entries. Byte-level golden fixtures cover cross-format round trips, malformed-file cases and limit checks. The GoTorch operations they refer to already exist in `src/compute` and `src/nn`; the status describes the format mapping, not those local operations.

## Hugging Face config and generation metadata

`ParseHuggingFaceConfig`, `ParseHuggingFaceGeneration`, their `Read...File` variants, `HuggingFaceArchitectures`, `LookupHuggingFaceArchitecture`, `ValidateHuggingFaceArchitecture` and `ResolveHuggingFacePlan` are implemented in `src/interop`. The supported subset is a closed list; unknown `model_type`, class, field, dtype or value fails explicitly. This contract is versioned by `HuggingFaceMetadataVersion = 1`; it is not a claim that arbitrary `transformers` checkpoints are loadable.

| `model_type` | Accepted classes | GoTorch target | Status | Required shape |
|---|---|---|---|---|
| `llama` | `LlamaModel`, `LlamaForCausalLM` | `transformer.decoder_block` | `experimental` | RMSNorm, SwiGLU, RoPE |
| `mistral` | `MistralModel`, `MistralForCausalLM` | `transformer.decoder_block` | `experimental` | RMSNorm, SwiGLU, RoPE |
| `qwen2` | `Qwen2Model`, `Qwen2ForCausalLM` | `transformer.decoder_block` | `experimental` | RMSNorm, SwiGLU, RoPE |
| `bert` | `BertModel` | `transformer.encoder_stack` | `planned` | LayerNorm, GELU exact (`hidden_act: gelu`), learned positions |
| `gpt2` | `GPT2Model`, `GPT2LMHeadModel` | `transformer.decoder_block` | `planned` | LayerNorm, GELU tanh (`hidden_act: gelu_new`), learned positions |

Only `experimental` entries pass `ValidateHuggingFaceArchitecture`; `planned` entries are present for diagnosis and fail with `errs.ErrUnsupportedOperation` when parsed. The GoTorch target names identify existing primitive constructors in `src/transformer`. The decoder-only layout (llama/mistral/qwen2 rows) is assembled into a complete model with LM head by `BuildAndLoadDecoderOnlyModel` and strict-loaded from sharded Safetensors; the `bert`/`gpt2` rows remain planned with no model construction or weight binding. `hidden_size` must be divisible by `num_attention_heads`, `num_key_value_heads` must divide `num_attention_heads`, and `hidden_act` must match the declared feed-forward family: `gelu` maps to exact erf GELU, `gelu_new`/`gelu_pytorch_tanh` maps to the tanh approximation, and `silu`/`swiglu` maps to SwiGLU. The exact and tanh forms are not interchangeable, so a checkpoint declaring one is rejected for an architecture that requires the other.

Accepted `config.json` fields are `_name_or_path`, `architectures`, `bos_token_id`, `eos_token_id`, `hidden_act`, `hidden_size`, `intermediate_size`, `layer_norm_eps`, `max_position_embeddings`, `model_type`, `num_attention_heads`, `num_hidden_layers`, `num_key_value_heads`, `pad_token_id`, `rms_norm_eps`, `rope_theta`, `tie_word_embeddings`, `torch_dtype`, `torchscript`, `transformers_version`, `use_cache` and `vocab_size`. Required fields are `model_type`, `architectures`, `torch_dtype`, `hidden_act`, `vocab_size`, `hidden_size`, `intermediate_size`, `num_hidden_layers`, `num_attention_heads` and `max_position_embeddings`. Accepted `generation_config.json` fields are `_from_model_config`, `bos_token_id`, `do_sample`, `eos_token_id`, `max_length`, `max_new_tokens`, `num_return_sequences`, `pad_token_id`, `repetition_penalty`, `temperature`, `top_k`, `top_p` and `transformers_version`.

`ResolveHuggingFacePlan` maps validated config and optional generation metadata to `HuggingFacePlan`: dimensions are checked before conversion to `int`, `hidden_size / num_attention_heads` becomes `HeadDim`, and `num_key_value_heads` defaults to `num_attention_heads`. Generation metadata maps numeric fields to `generation.SamplingConfig`; `do_sample` is recorded but not silently converted into a greedy path. `StopCondition` uses EOS tokens and `max_new_tokens`; `max_length` is recorded but not used as a stop limit because prompt length is not part of the plan. `num_return_sequences > 1` is rejected.

Both parsers reject duplicate keys, unknown fields, trailing JSON, non-finite numbers, invalid UTF-8, control characters in strings and values over `HuggingFaceLimits`. `torch_dtype: "auto"` remains unsupported. No dtype is inferred from file names or weight tensor names. A parsed config or generation file does not imply weight, tokenizer or inference support.

## Model bundle export and load

`ExportDecoderOnlyModel(plan, model, dir, ExportOptions)` writes a reloadable bundle into `dir` (created if needed): `config.json` regenerated from the plan, `generation_config.json` with only valid sampling fields, `model.safetensors` with base weights under Hugging Face keys (deterministic RoPE cosine/sine buffers are skipped because the constructor rebuilds them), requested tokenizer assets copied under known basenames only (32 MiB per file), `adapter.state` when `ExportOptions.Adapter` is set, and `model-manifest.json` (`ModelLoadManifest`, including optional `Adapter` info with file, root name, rank and alpha, plus the optional vocabulary digest). Mixed parameter dtypes and quantized projectors are rejected because the bundle stores dense weights. `LoadModelBundle(ctx, dir, injectOpts)` validates the manifest, re-parses config and generation metadata, rebuilds the shard index from the manifest shard list by reading shard headers only (tensor payloads are then read once by the strict loader), loads weights strictly through `BuildAndLoadDecoderOnlyModel`, and when the bundle contains an adapter applies `peft.InjectLoRAIntoDecoderOnly` with the caller-supplied options before loading adapter state; a bundle with an adapter but nil injection options fails explicitly. Round-trip parity (including merged-adapter parity) is covered by tests using synthetic checkpoints written by GoTorch's own writer; no downloaded checkpoint or Python step is involved, and the Hugging Face rows stay `experimental`.

## Model support matrix

Every row below links to executable tests in `src/interop`, `src/transformer`, `src/generation`, `src/data`, `src/peft`, `src/vision`, `src/audio` and `src/multimodal`. `experimental` means an implementation exists but is not covered by parity tests against real external checkpoints; native-construction rows are covered by the listed tests. No row claims support beyond its evidence.

| Surface | Claim | Status | Test evidence |
|---|---|---|---|
| HF `llama`/`mistral`/`qwen2` config + generation metadata | Bounded closed-subset parsing and plan resolution | `experimental` | `TestModelSupportMatrixConsistency`, config/generation parser tests |
| HF `bert`/`gpt2` | Declared target mappings only; parsing validation rejects them | `planned` | `TestModelSupportMatrixConsistency` |
| Decoder-only build + strict sharded Safetensors load (llama/mistral/qwen2 layout, tied/untied, f16/bf16 source conversion) | Constructs via descriptor/config path and binds weights with missing/unexpected/shape checks | `experimental` (synthetic-checkpoint parity only; no real checkpoint parity) | `TestBuildAndLoadDecoderOnly*` |
| Model bundle export/load (+ LoRA adapter re-injection) | Versioned bundle round-trip; corrupt/truncated/traversal shards and cancelled context fail explicitly | `experimental` | `TestExportLoadBundleRoundTripWithAdapter`, `TestLoadBundleRobustness` |
| Native encoder / decoder-only / encoder-decoder construction and forward | Descriptor-configured stacks on the autograd tape (eager; no nn-to-compiler lowering) | tested | `architecture_test.go`, `model_test.go`, `TestGoldenDecoderOnlyForward` |
| Generation (greedy/temperature/top-k/top-p/repetition penalty, bounded KV cache, streaming) | Contract-fake-LM cache/no-cache parity plus real-model golden generation with full-recompute forward (constructed models have no incremental KV forward) | tested with the full-recompute caveat | `generation_t62_test.go`, `TestGoldenGenerationBuiltModel`, `TestGoldenEndToEndTokenizeGenerateDecode` |
| Tokenizers (BPE, byte-BPE, WordPiece, Unigram, byte), vocabulary digest, pad/truncate, versioned chat templates | Explicit-algorithm factory with bounded asset loading; Unigram runs a documented uniform prior (no SentencePiece `.model` loader) | tested | `tokenizer_t63_test.go` |
| Weight-only quantization (int8/int4/nf4/fp4) | Smaller storage; fused dequantize+matmul kernel with fused transpose backward (regime benchmarks recorded in NEURAL_NETWORKS.md; pure Go, no SIMD int8 kernel yet) | `experimental` | `quantized_test.go`, `quantized_fused_test.go`, `fused_linear_test.go`, linear benchmarks |
| LoRA injection into constructed models, adapter state, merge/unmerge | Frozen base, adapter-only trainable A/B, versioned state round-trip | tested | `peft/inject_test.go` |
| IA3 / prompt tuning / prefix tuning | Prototypes with documented limits (see NEURAL_NETWORKS.md PEFT contracts) | `experimental` | `src/peft` prototype tests |
| Vision/audio preprocessing and encoders; modality projection/fusion; text-image, text-audio, video-text scorers | Bounded decode/preprocess and end-to-end synthetic fixtures; no pretrained-encoder quality claim | `experimental` | `vision_test.go`, `audio_test.go`, `multimodal_test.go` |
| Video container decoding (MP4 etc.) | Not provided; `SampleVideoFrames` operates on already-decoded tensors | `unsupported` | `TestSampleVideoFramesAndBounds` |
| ONNX / Safetensors / native container formats | Bounded import/export, byte-level golden and malformed/limit suites | `experimental` | `parity_golden_test.go`, `parity_limits_test.go` |
| Dtypes on the model path | float32/float64 executable; float16/bfloat16 accepted as load sources and converted explicitly; quantization codes are storage-only | tested | `TestBuildAndLoadDecoderOnlyF16Conversion`, quantization tests |
| Backends | Models run eager on the autograd tape; the compiler `Session` does not execute nn models (no lowering exists) | tested (eager) | compiler corpus tests cover traced graphs only |

Deterministic golden fixtures pin current behavior: `TestGoldenDecoderOnlyForward` (logits for a seeded tiny decoder-only model), `TestGoldenGenerationBuiltModel` and `TestGoldenEndToEndTokenizeGenerateDecode` (tokenize → generate → decode). Golden values are regression pins generated from this implementation on the recorded development host, not parity against an external reference model.

## ONNX operator coverage

`MinOpset` is inclusive. `MaxOpset = 0` (`OpsetOpen`) means there is no upper bound in the matrix. `ValidateOperator` rejects an unknown name, an opset outside the declared range, an explicitly unsupported mapping, or a dtype not listed for that operator.

| ONNX operator | Opset | GoTorch operation | Dtypes | Notes |
|---|---:|---|---|---|
| Add | 7+ | `add` | float32, float64 | Multidirectional broadcasting is the assumed baseline. |
| Sub | 7+ | `sub` | float32, float64 | |
| Mul | 7+ | `mul` | float32, float64 | |
| Div | 7+ | `div` | float32, float64 | |
| Neg | 6+ | `neg` | float32, float64 | |
| Exp | 6+ | `exp` | float32, float64 | |
| Log | 6+ | `log` | float32, float64 | |
| Relu | 6+ | `nn.relu` | float32, float64 | |
| Sigmoid | 6+ | `nn.sigmoid` | float32, float64 | |
| Tanh | 6+ | `nn.tanh` | float32, float64 | |
| ReduceSum | 11+ | `sum` | float32, float64 | `axes` must be a constant input. |
| ReduceMean | 11+ | `mean` | float32, float64 | `axes` must be a constant input. |
| MatMul | 9+ | `matmul` | float32, float64 | Rank-2 inputs only. Batched matmul is not declared. |
| Gemm | 11+ | `nn.linear` | float32, float64 | Rank-2 inputs only; `transA` must be false. `transB` and bias require explicit validation. |
| Reshape | 13+ | `nn.reshape` | float32, float64 | `allowzero=true` is unsupported. |
| Transpose | 13+ | `nn.transpose` | float32, float64 | |
| Softmax | 11+ | `nn.softmax` | float32, float64 | |
| LogSoftmax | 11+ | `nn.logsoftmax` | float32, float64 | |
| Concat | 11+ | `nn.concat_time` | float32, float64 | Time axis only; arbitrary axes are not declared. |
| Conv | 11+ | `nn.conv2d` | float32, float64 | 2D spatial inputs only. |
| MaxPool | 11+ | `nn.max_pool2d` | float32, float64 | 2D spatial inputs only. |
| AveragePool | 11+ | `nn.avgpool2d` | float32, float64 | 2D spatial inputs only; `count_include_pad` is unsupported. |
| LayerNorm | 17+ | `nn.layer_norm` | float32, float64 | |
| Gelu | 20+ | `nn.gelu` | float32, float64 | `approximate=none` only (exact erf). The tanh variant `nn.gelu_tanh` has no ONNX mapping in this matrix. |

Operators not in this table are unsupported by declaration. This includes control-flow operators, dynamic loops, non-2D convolution/pooling, arbitrary-axis concatenation, string operators, quantization operators and custom ops. The importer and exporter must not expand this list without updating the matrix, tests and this document.

### ONNX importer contract

`ImportONNX(path, limits)` and `ParseONNX(data, limits)` decode a protobuf `ModelProto` without external dependencies. Accepted IR versions are `7..10`; the default-domain opset must be within `7..22`. Every node must use the default domain and an operator from the table above at the declared opset. `ONNXModel.NodesCopy` exposes each node's mapped `GoTorchOp` and `experimental` status. The importer validates graph value references, duplicate outputs, graph outputs, declared shapes, `MatMul`/`Gemm` rank 2, convolution/pooling rank 4, constant `axes` inputs for reductions, and rejects `Reshape allowzero`, `Gemm transA`, `AveragePool count_include_pad` and non-`none` `Gelu approximate`. Initializers are decoded from `raw_data` or packed/unpacked typed repeated fields; float16 and bfloat16 require `raw_data`.

`DefaultONNXLimits` bounds file bytes, nested message bytes, nodes, tensors, attributes, dimensions, elements, strings, depth, inputs and outputs. A breach returns `*interop.ResourceLimitError` (`interop.IsResourceLimit`). Malformed protobuf, unknown fields in the bounded header paths, duplicate fields and length mismatches return `errs.ErrInvalidSerialization`; unknown versions return `errs.ErrUnsupportedSerializationVersion`; unsupported operators/domains/constraints return `errs.ErrUnsupportedOperation`; unsupported dtypes return `errs.ErrUnsupportedDType`. `ONNXModel.Initializer`, `InputsCopy`, `OutputsCopy`, `NodesCopy`, `ValueShape` and `ValueDType` return defensive copies. `ONNXModel.Close` releases owned initializer tensors.

### ONNX exporter contract

`NewONNXModel(irVersion, opset, name)` builds an empty graph with an explicit IR version and default-domain opset. `AddInput`, `AddOutput`, `AddValueInfo`, `SetInitializer` and `AddNode` copy their arguments, validate dtype/shape against `DefaultONNXLimits` and the operator matrix, and reject duplicate value names. `AddNode` fills `GoTorchOp` from the matrix and labels the node `experimental`; a differing `GoTorchOp` is an `errs.ErrInvalidArgument`, and an operator or domain outside the matrix is `errs.ErrUnsupportedOperation`.

`MarshalONNX(model)` validates the graph and emits a `ModelProto` with sorted opset imports, nodes, initializers, intermediate `value_info`, inputs and outputs. Initializers use little-endian `raw_data` so float16 and bfloat16 bit patterns are preserved. `ExportONNX(path, model)` marshals and writes the file atomically. Both enforce `ONNXLimits` on emitted messages and total file bytes; breached limits return `*interop.ResourceLimitError`. A graph without outputs returns `errs.ErrInvalidSerialization`. Imported models can be marshalled and re-imported without changing declared values or initializer contents. Exported mappings remain `experimental`; the compatibility parity fixtures verify format mapping and do not promote them to `supported`.

## Dtype coverage

### ONNX TensorProto

| Token | GoTorch dtype | Status | Conversion |
|---|---|---|---|
| `FLOAT` | `float32` | experimental | direct |
| `DOUBLE` | `float64` | experimental | direct |
| `FLOAT16` | `float16` | experimental | raw bits preserved; reference CPU compute decodes to float64 and rounds back |
| `BFLOAT16` | `bfloat16` | experimental | raw bits preserved; reference CPU compute decodes to float64 and rounds back |
| `BOOL` | `bool` | experimental | direct |
| `INT8`, `UINT8`, `INT16`, `UINT16`, `INT32`, `UINT32`, `INT64`, `UINT64` | matching integer dtype | experimental | direct |
| `COMPLEX64`, `COMPLEX128` | complex dtypes | unsupported | no compute path |
| `STRING` | none | unsupported | no tensor dtype |
| `FLOAT8E4M3FN`, `FLOAT8E5M2` | none | unsupported | no GoTorch dtype |

### Safetensors

| Token | GoTorch dtype | Status | Conversion |
|---|---|---|---|
| `BOOL` | `bool` | experimental | direct |
| `U8`, `I8`, `I16`, `U16`, `I32`, `U32`, `I64`, `U64` | matching integer dtype | experimental | direct |
| `F16` | `float16` | experimental | raw bits preserved; reference CPU compute only (SIMD/BLAS/autograd unsupported) |
| `BF16` | `bfloat16` | experimental | raw bits preserved; reference CPU compute only (SIMD/BLAS/autograd unsupported) |
| `F32` | `float32` | experimental | direct |
| `F64` | `float64` | experimental | direct |
| `F8_E4M3`, `F8_E5M2` | none | unsupported | no GoTorch dtype |

The Safetensors reader and writer provides `ReadSafetensorsFile`, `ParseSafetensors`, `MarshalSafetensors` and `WriteSafetensorsFile` in `src/interop`. The reader checks the 8-byte header length, rejects duplicate/unknown header fields, validates every dtype, shape, offset and payload length, requires offsets to cover the payload exactly without gaps or overlaps, and copies data out of the input buffer. The writer emits deterministic sorted headers and writes through a temporary file plus rename. `DefaultSafetensorsLimits` bounds file bytes, header bytes, tensor count, shape rank, element count and string length; callers may pass stricter limits. A breach returns `*interop.ResourceLimitError`, detectable with `interop.IsResourceLimit`.

#### Sharded index and weight loading

`ParseSafetensorsIndex` and `ReadSafetensorsIndexFile` parse the accepted `safetensors.index.json` subset with contract version `SafetensorsIndexVersion = 1` (`SafetensorsIndexFileName` names the file). The accepted top-level fields are `metadata` and `weight_map`; `metadata` accepts only an optional non-negative integer `total_size`. `weight_map` maps a weight name to a shard file basename. Both objects reject duplicate keys, unknown fields, trailing JSON, invalid UTF-8, control characters and values over `SafetensorsIndexLimits` (file bytes, object fields, entries, string bytes, depth, shard files). A shard name must end in `.safetensors` and contain only ASCII letters, digits, `-`, `_` and `.`; absolute paths, `..`, separators and other characters are rejected as `errs.ErrInvalidArgument`. Weight names follow the same naming rule as `nn.StateDict` keys: no surrounding whitespace, leading/trailing dot or `..`. `WeightNames`, `ShardFiles` and `ShardFor` expose deterministic sorted access to a defensive copy.

`LoadSafetensorsWeights(ctx, dir, index, options, limits)` materializes selected weights into a new `*nn.StateDict`. Source names are taken from `options.Expected` or, when nil, from the sorted index names. `options.Mapper` optionally translates a source name to a state name; nil means identity and the mapper must be pure and deterministic. `options.Strict` converts non-empty diagnostics into `*interop.WeightKeyError` (wrapping `errs.ErrInvalidArgument`). `options.ExpectedDType`, when set, rejects a tensor whose dtype differs with `errs.ErrUnsupportedDType`. `*interop.WeightKeyDiagnostics` reports sorted, deduplicated `Missing`, `Unexpected`, `Unmapped`, `Duplicates` and `DuplicateTargets` lists instead of silently dropping keys.

Shards are processed one at a time in sorted filename order and tensors within a shard in sorted source-name order; the mapper is called once per source name. `SafetensorsLoadLimits` bounds per-shard file bytes, header bytes, cumulative shard bytes (`MaxTotalBytes`), tensor count, per-tensor elements, shape rank and string bytes. The index `total_size` is checked against `MaxTotalBytes` before any shard is opened, and every shard is checked with `os.Stat` before it is read. `context.Context` is checked between shards and tensors. Partial state is closed on every error path. The loader returns a bounded, named tensor set; it does not build a model stack, bind parameters, load a tokenizer or execute generation.

#### Decoder-only model build and weight binding

`BuildAndLoadDecoderOnlyModel(ctx, plan, dir, index, opts)` builds a `transformer.DecoderOnlyModel` from a validated `HuggingFacePlan` whose architecture target is the decoder block (llama/mistral/qwen2 layouts) and binds sharded Safetensors weights into it. The descriptor components (norm, feed-forward, position) must match the plan's architecture mapping. Construction uses a fixed internal RNG because every parameter is overwritten by validated loading; any missing, unexpected, unmapped, or shape-mismatched tensor fails the whole build and no model is returned.

Key mapping is deterministic and shared by the three decoder-only families: `model.embed_tokens.weight` → `embedding.weight`, `model.layers.{i}.self_attn.{q,k,v,o}_proj.weight` → `layers.{i}.attention.{query,key,value,output}.weight`, `input_layernorm`/`post_attention_layernorm` → `norm1`/`norm2`, `mlp.{gate,up,down}_proj` → `feed_forward.{gate,up,down}`, `model.norm.weight` → `final_norm.weight`, `lm_head.weight` → `lm_head.weight` (see `MapDecoderOnlyKey`/`HFKeyForLogical`). Tied weights resolve by explicit option, then config `tie_word_embeddings`, then checkpoint presence: a checkpoint without `lm_head.weight` binds tied; an explicit tied request with `lm_head.weight` present is rejected as inconsistent instead of silently dropping the tensor.

Source dtypes float16/bfloat16/float32/float64 are converted explicitly to the model dtype (float32/float64; anything else is rejected), and conversions are counted in `ModelLoadReport`. `ModelManifestFor` emits a load manifest recording architecture, descriptor and version, revision, tokenizer assets, weight shards, source and load dtypes, tied mode, inference modes actually supported by this path (`forward`), and loaded key count; validate it with `ModelLoadManifest.Validate`.

Limits of this claim: status stays `experimental`. Load-and-run evidence uses synthetic checkpoints written by GoTorch's own Safetensors writer, not a downloaded pretrained checkpoint. Checkpoints carrying tensors outside the shared layout (for example attention bias tensors in some Qwen2 exports) fail strict key validation rather than loading partially, and Mistral sliding-window semantics are not modeled. Weight sources other than Safetensors (`.pt`, `.pth`, `.bin`, pickle files) are rejected by `CheckWeightSourceSupported` and by shard-name validation; there is no pickle or arbitrary-object loading path.

### Native model format

Native dtype names follow `dtype.DType.String`. `bool`, integer dtypes, `float16`, `bfloat16`, `float32` and `float64` are implemented as `experimental`. `complex64` and `complex128` are explicitly unsupported for model interchange.

The native container defines a versioned container around the existing binary payloads. Its layout is: magic `GOTMODEL` (8 bytes), container version `uint32` little-endian (currently `1`), header length `uint32` little-endian, header SHA-256 digest (32 bytes), canonical JSON header, then the payload. The header declares `kind`, `payload_version`, `payload_bytes`, `payload_sha256` and bounded `metadata`. `ParseNative` verifies the magic, rejects unknown container versions with `errs.ErrUnsupportedSerializationVersion`, rejects duplicate/unknown header fields, checks every declared limit before copying, and verifies both digests. A digest mismatch returns `interop.ErrIntegrityMismatch`. The digest detects corruption; it is not authentication or a signature.

`nn.StateDict` payloads use `NativeKindState` (`nn.StateDict`) and `NativeStatePayloadVersion = 1`. `training.Checkpoint` payloads use `NativeKindCheckpoint` (`training.Checkpoint`) and declare the checkpoint's own version (currently `2`) in the wrapper header. `MarshalNativeState`, `WriteNativeStateFile`, `MarshalNativeCheckpoint`, `WriteNativeCheckpointFile`, `ReadNativeFile`, `NativeFile.StateDict`, `NativeFile.Checkpoint`, `NativeFile.Verify` and `DefaultNativeLimits` expose this contract. Existing `nn.StateDict.MarshalBinary` and `training.Checkpoint.MarshalBinary` are unchanged; the wrapper adds versioning and integrity without invalidating earlier files.

### Hugging Face config metadata

`float16`, `bfloat16`, `float32` and `float64` are implemented config dtype tokens mapped through `LookupDType(FormatHuggingFace, name)`. Their status is `experimental`. `auto` is unsupported as a dtype value because it must be resolved from weight metadata first.

## Unsupported scope

Support is a closed list: `Operators`, `DTypes` and `HuggingFaceArchitectures` are the source of truth. A capability is not supported merely because a format mentions it or because a related GoTorch operation exists locally.

### ONNX

Everything outside the operator table is deliberately unsupported. Operators, domains, constrained attributes and disallowed operator dtypes fail with `errs.ErrUnsupportedOperation` or `errs.ErrUnsupportedDType`; version and opset-range failures use `errs.ErrUnsupportedSerializationVersion`. This includes:

- non-default domains, custom operators, and control-flow/loop operators such as `If`, `Loop` and `Scan`;
- string, quantization/dequantization, random, dynamic-shape and indexing operators not present in the table;
- an opset outside `7..22`, an IR version outside `7..10`, or an operator below its declared `MinOpset`;
- graph shapes and attributes beyond the declared subset: batched `MatMul`, non-2D `Conv`/`MaxPool`/`AveragePool`, arbitrary-axis `Concat`, `Gemm transA=true`, `Reshape allowzero=true`, `AveragePool count_include_pad=true`, non-`none` `Gelu approximate`, and `ReduceSum`/`ReduceMean` without a constant `axes` input;
- operator dtypes other than `float32` and `float64`, even when that dtype is accepted for a serialized initializer.

The importer and exporter reject these cases instead of rewriting the graph. Exported mappings stay `experimental`; Compatibility manifests must declare only operators present in the registry.

### Dtype and metadata tokens

- ONNX: `COMPLEX64`, `COMPLEX128`, `STRING`, `FLOAT8E4M3FN`, `FLOAT8E5M2`.
- Safetensors: `F8_E4M3`, `F8_E5M2`. The sharded index also rejects metadata fields other than `total_size` and shard names that are not safe basenames.
- Native: `complex64`, `complex128`.
- Hugging Face config: `auto` is unsupported until resolved from weight metadata. Unknown `model_type`, class, generation field and architecture with `planned` status are also rejected.

Unknown tokens fail as well. Callers must not infer a dtype from a file name, tensor name or nearby metadata.

## Conversion rules

- There is no implicit dtype promotion, requantization, scaling or layout rewrite. A mismatch fails with `errs.ErrUnsupportedDType`, `errs.ErrUnsupportedOperation` or `errs.ErrInvalidArgument` depending on where it is detected.
- Direct mapping preserves the declared GoTorch dtype and value. Integer data is range-checked; file endianness is handled by the format codec, not exposed as a conversion option.
- Float16 and bfloat16 are stored as raw GoTorch bit patterns. ONNX requires `raw_data` and the exporter always emits `raw_data`; native stores the bits directly; Safetensors preserves the bits in storage and expands to float32 only at the compute boundary through `src/quantization`. No silent precision claim is made.
- ONNX import produces a validated graph description and ONNX export serializes one. Neither executes the graph, performs constant folding, or maps an arbitrary external graph to a GoTorch architecture.
- A Safetensors or native weight file is weights/checkpoint data only. It does not imply support for the source architecture, tokenizer, generation configuration or inference path; that support is reported per artifact by the compatibility manifests manifest. Sharded weight loading by itself materializes named tensors; the decoder-only builder described above additionally translates the declared llama/mistral/qwen2 layout keys and binds them to a constructed model under strict validation. Arbitrary parameter names outside that declared layout are rejected, not translated ad hoc.

## Model compatibility manifest

`ParseModelCompatibilityManifest` and `ReadModelCompatibilityManifestFile` in `src/interop` parse the accepted manifest subset with contract version `ManifestVersion = 2` (version 2 adds the optional tokenizer `vocabulary_digest`; version-1 manifests are rejected). The top-level fields are `manifest_version`, `matrix_version`, `architecture`, `status`, `config`, `tokenizer`, `weights`, `dtypes`, `operations`, `parity` and `fixtures`; all are required. Nested objects use closed field lists as well: config `format`/`version`, tokenizer `format`/`assets` plus optional `vocabulary_digest` (`sha256:<64 lowercase hex>` matching `data.ComputeVocabularyDigest`), weights `format`/`layout`/`index_version`, dtype `format`/`name`, operation `name`/`opset`, parity booleans for all five dimensions, and fixture `dimension`/`path`/`digest`. Duplicate or unknown fields, trailing JSON, invalid UTF-8, control characters, non-integer numbers and values over `ManifestLimits` are rejected.

Validation is against the existing registries, not free-form strings: `architecture` must be a known Hugging Face model type, `config.version` must equal `HuggingFaceMetadataVersion`, `weights.format`/`layout` must be `safetensors`/`sharded` or a single-file format with no index version, `dtypes` must resolve through `LookupDType`, and `operations` must resolve through `LookupOperator` at the declared opset. Arrays must be sorted and unique; every declared operator must have a declared ONNX dtype. A manifest cannot declare a status above the registry status of its architecture, dtype or operator entries. `supported` additionally requires parity evidence for all five dimensions; `planned` forbids parity claims. Because the current registries are `experimental`, no manifest can claim `supported` yet. Promotion requires updating the registries, manifest fixtures and this document in the same commit.

`VerifyManifestFixtures(manifest, dir, limits)` checks that each `true` parity dimension has at least one fixture and each fixture belongs to a `true` dimension. Fixture paths are safe ASCII basenames; files are read under `ManifestLimits.MaxFixtureBytes` and compared to their declared lowercase SHA-256 digest with a constant-time comparison. A mismatch returns `interop.ErrIntegrityMismatch`; an unreadable fixture preserves the `os` error. `ManifestLimits` also bounds manifest bytes, object fields, array items, strings, nesting, dtype/operation counts, tokenizer assets and fixture count. `Clone`, `OperationNames` and `FixturePaths` return copies.

The parity test fixtures in `src/interop/parity_manifest_test.go` cover all five dimensions: a parsed Hugging Face config, tokenizer assets loaded through `src/data.TokenizerConfig`, a sharded Safetensors index plus shard loaded into `nn.StateDict`, a dtype mapping resolved through `LookupDType`, and an ONNX graph whose node operators are all declared in the manifest. These fixtures prove format-level parity for the declared subset. They do not prove model execution, parameter binding, tokenizer/model agreement or numerical equality with an external framework.

## Compatibility and versioning

- `CompatibilityMatrixVersion` is currently `2`. Changing an operator name, opset range, dtype token, architecture mapping, status or GoTorch operation mapping is a compatibility change: bump the version and update this document, `docs/public/guides/CORE_CONTRACTS.md`, tests and the checklist in the same commit. `HuggingFaceMetadataVersion` is currently `1`; changing the accepted field set, generation mapping or architecture table bumps that version. `SafetensorsIndexVersion` is currently `1`; changing the accepted index fields, shard-name rule, mapping or loader diagnostics bumps that version. `ManifestVersion` is currently `2`; changing the accepted manifest fields, parity dimensions, fixture rule or validation rules bumps that version.
- Format versions are explicit. ONNX accepts IR `7..10` and default-domain opset `7..22`; the native container is version `1` with `nn.StateDict` payload version `1` and `training.Checkpoint` payload version `2`. Safetensors uses an 8-byte header length plus a bounded JSON header and explicit offsets, with no separate version field. The supported Hugging Face metadata subset has contract version `1`; the sharded index subset has contract version `1`; the manifest subset has contract version `1`. None of those upstream JSON formats carries a version field.
- Readers reject unknown versions and malformed headers; writers emit the current versions. Existing `nn.StateDict` and `training.Checkpoint` binary payloads remain valid inside container version `1`; future versions need explicit reader support.
- `planned` means no reader/writer exists. `experimental` means an implementation exists but per-operator parity is not proven. `supported` requires passing acceptance and promoting the registry entry together with its manifest and parity fixtures. `unsupported` is a deliberate rejection with an actionable error. A passing byte-level or manifest fixture does not by itself promote a mapping to `supported`.
- Errors preserve context and are matched with `errors.Is`/`errors.As`: `errs.ErrUnsupportedOperation` for unsupported operators, domains, opsets and attributes; `errs.ErrUnsupportedDType` for unsupported or disallowed dtypes; `errs.ErrUnsupportedSerializationVersion` for version/opset range failures; `errs.ErrInvalidSerialization` for malformed, duplicate, truncated or inconsistent input; `interop.ResourceLimitError`/`interop.IsResourceLimit` for limit breaches; `interop.WeightKeyError` for strict key diagnostics (wrapping `errs.ErrInvalidArgument`); and `interop.ErrIntegrityMismatch` for native or manifest fixture digest mismatches. Invalid builder input returns `errs.ErrInvalidArgument` instead of panicking.
- `LookupOperator` and `LookupDType` return copies; callers cannot mutate the global matrix. `ValidateMatrix` rejects duplicate keys, inverted opset ranges, unknown GoTorch operation names and mappings without a valid dtype. `SafetensorsIndex.Clone` and its accessors likewise return copies instead of internal maps, as do `ModelCompatibilityManifest.Clone`, `OperationNames` and `FixturePaths`.
- All external files are untrusted. Size, count, shape, offset, string and nesting checks happen before allocation or copying. Native digests detect corruption but are not authentication or signatures. No blanket compatibility claim is allowed: support is reported per architecture/config, tokenizer, weight format, dtype, inference path and tested platform.

## Direct Go workflow

The Go-native path is documented in [Direct Go model loading and conversion workflows](GO_MODEL_WORKFLOWS.md): validate the manifest and fixtures, parse config and optional generation metadata, resolve the plan, load tokenizer assets, read the sharded index and materialize declared dtypes into `nn.StateDict`, then exchange tensors through Safetensors, native containers or an ONNX graph description. No Python export script, external converter or CGo binding is required for these subsets.

The workflow stops at validated artifacts. It does not construct a full model, bind arbitrary parameter names to modules, execute an ONNX graph or generation loop, or prove equality with an external framework. `bert`, `gpt2`, architectures outside the registry, and operators or attribute combinations outside the matrix remain explicitly unsupported. Loading a weight file alone never upgrades an architecture to `supported`.
