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
| Generation (greedy/temperature/top-k/top-p/repetition penalty, bounded KV cache, streaming) | Contract-fake-LM cache/no-cache parity plus real-model golden generation; constructed/bundle models now run an incremental KV-state forward with verified parity against the full-history reference, and custom `LoadedModel` implementations without KV state use an explicit full-recompute fallback (identical tokens, cost grows with sequence length) | tested | `generation_t62_test.go`, `TestGoldenGenerationBuiltModel`, `TestGoldenEndToEndTokenizeGenerateDecode`, `TestKVForwardPrefillThenDecodeMatchesFullForward`, `TestGGUFIncrementalMatchesFullRecomputeGreedy` |
| Tokenizers (BPE, byte-BPE, WordPiece, Unigram, byte), vocabulary digest, pad/truncate, versioned chat templates | Explicit-algorithm factory with bounded asset loading; Unigram runs a documented uniform prior (no SentencePiece `.model` loader) | tested | `tokenizer_t63_test.go` |
| Weight-only quantization (int8/int4/nf4/fp4) | Smaller storage; fused dequantize+matmul kernel with fused transpose backward (regime benchmarks recorded in NEURAL_NETWORKS.md; pure Go, no SIMD int8 kernel yet) | `experimental` | `quantized_test.go`, `quantized_fused_test.go`, `fused_linear_test.go`, linear benchmarks |
| LoRA injection into constructed models, adapter state, merge/unmerge | Frozen base, adapter-only trainable A/B, versioned state round-trip | tested | `peft/inject_test.go` |
| IA3 / prompt tuning / prefix tuning | Prototypes with documented limits (see NEURAL_NETWORKS.md PEFT contracts) | `experimental` | `src/peft` prototype tests |
| Vision/audio preprocessing and encoders; modality projection/fusion; text-image, text-audio, video-text scorers | Bounded decode/preprocess and end-to-end synthetic fixtures; no pretrained-encoder quality claim | `experimental` | `vision_test.go`, `audio_test.go`, `multimodal_test.go` |
| Video container decoding (MP4 etc.) | Not provided; `SampleVideoFrames` operates on already-decoded tensors | `unsupported` | `TestSampleVideoFramesAndBounds` |
| ONNX / Safetensors / native container formats | Bounded import/export, byte-level golden and malformed/limit suites; ONNX closed-registry execution subset (see ONNX execution contract) | `experimental` | `parity_golden_test.go`, `parity_limits_test.go`, `onnx_execute_test.go`, `onnx_registry_test.go`, `onnx_qop_test.go`, `onnx_external_test.go` |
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
| MatMul | 9+ | `matmul` | float32, float64 | Inputs rank>=2 with broadcast batch dimensions. |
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
| QuantizeLinear | 13+ | `onnx.quantize_linear` | float32 in, int8/uint8 out | QDQ quantization; scalar or per-channel scale/zero-point along `axis`, saturated to the output dtype. Accepted by the importer via the executable registry below, not the float matrix above. |
| DequantizeLinear | 13+ | `onnx.dequantize_linear` | int8/uint8 in, float32 out | QDQ dequantization; scalar or per-channel scale/zero-point along `axis`. Accepted via the executable registry. |
| DynamicQuantizeLinear | 10+ | `onnx.dynamic_quantize_linear` | float32 in, uint8/float32/uint8 out | Per-tensor dynamic uint8 quantization; outputs are the quantized tensor, a scalar float32 scale, and a scalar uint8 zero-point. Accepted via the executable registry. |
| MatMulInteger | 10+ | `onnx.matmul_integer` | int8 in, int32 out | Rank-2 integer matmul with optional scalar zero-points; int64 accumulation checked against the int32 output range. Accepted via the executable registry. |
| QLinearAdd | 10+ | `onnx.qlinear_add` | int8/uint8 in and out | Quantized addition: dequantize both inputs, add in float32, requantize with saturation. Default output scale is `a_scale + b_scale`. Accepted via the executable registry. |

Operators not in this table are unsupported by declaration. This includes control-flow operators, dynamic loops, non-2D convolution/pooling, arbitrary-axis concatenation, string operators, quantization operators outside the executable registry (for example `QLinearConv`) and custom ops. The importer and exporter must not expand this list without updating the matrix, tests and this document.

### ONNX importer contract

`ImportONNX(path, limits)` and `ParseONNX(data, limits)` decode a protobuf `ModelProto` without external dependencies. Accepted IR versions are `7..10`; the default-domain opset must be within `7..22`. Every node must use the default domain and an operator from the table above at the declared opset. `ONNXModel.NodesCopy` exposes each node's mapped `GoTorchOp` and `experimental` status. The importer validates graph value references, duplicate outputs, graph outputs, declared shapes, `Gemm` rank 2 and `MatMul` rank>=2 compatibility, convolution/pooling rank 4, constant `axes` inputs for reductions, and rejects `Reshape allowzero`, `Gemm transA`, `AveragePool count_include_pad` and non-`none` `Gelu approximate`. Initializers are decoded from `raw_data` or packed/unpacked typed repeated fields; float16 and bfloat16 require `raw_data`.

`DefaultONNXLimits` bounds file bytes, nested message bytes, nodes, tensors, attributes, dimensions, elements, strings, depth, inputs and outputs. A breach returns `*interop.ResourceLimitError` (`interop.IsResourceLimit`). Malformed protobuf, unknown fields in the bounded header paths, duplicate fields and length mismatches return `errs.ErrInvalidSerialization`; unknown versions return `errs.ErrUnsupportedSerializationVersion`; unsupported operators/domains/constraints return `errs.ErrUnsupportedOperation`; unsupported dtypes return `errs.ErrUnsupportedDType`. `ONNXModel.Initializer`, `InputsCopy`, `OutputsCopy`, `NodesCopy`, `ValueShape` and `ValueDType` return defensive copies. `ONNXModel.Close` releases owned initializer tensors.

### ONNX execution contract (closed registry)

`ONNXExecutor` (`NewONNXExecutor(model, backend)` + `Run(ctx, inputs)`) executes a parsed graph node-by-node in Pure Go. Execution is governed by the closed executable registry (`ExecutableOperators`, `LookupExecutableOperator`, `ValidateExecutableOperator` in `src/interop/onnx_registry.go`), which declares, per operator: the default domain only, the accepted opset range, the closed set of allowed attributes, input/output dtypes, a shape rule, and the kernel that runs it. An operator, domain, opset, attribute, or dtype outside the registry is rejected with `errs.ErrUnsupportedOperation` or `errs.ErrUnsupportedDType`; there is no silent fallback.

Executable float operators dispatch to the compute backend (`Add`, `Sub`, `Mul`, `Div`, `Neg`, `Exp`, `Log`, `Relu`, `Sigmoid`, `Tanh`, `MatMul` (rank>=2, batch broadcast), and `ReduceSum`/`ReduceMean` with axes from a constant int64 input or the `axes` attribute). Backend capability is negotiated, not assumed from registration: `NegotiateONNXCapabilities` (per explicit `compute.Backend` list) and `NegotiateONNXCapabilitiesWithRegistry` (per `compute.Registry`, via `Explain`) report, per backend, which graph operators are executable — a compute-kernel operator counts only when the backend's `Supports` accepts a representative invocation built from the graph's declared shapes/dtypes — plus per-operator missing reasons and the first fully capable backend as the recommendation. QDQ/QOperator kernels run inside the executor and are reported backend-independent. `cmd/gguf capabilities --path model.onnx` prints this negotiation as JSON. Parsed-but-not-executable operators (`Gemm`, `Reshape`, `Transpose`, `Softmax`, `LogSoftmax`, `Concat`, `Conv`, `MaxPool`, `AveragePool`, `LayerNorm`, `Gelu`) remain import/export-only until they join the registry with executed parity tests. Quantized execution covers the QDQ pair (`QuantizeLinear`, `DequantizeLinear`) and the selected QOperators `DynamicQuantizeLinear`, `MatMulInteger`, and `QLinearAdd`, each documented independently in the registry and covered by golden tests in `onnx_qop_test.go`. Int4/uint4 quantization is not supported; support is never inferred from a dtype enum alone.

### ONNX external tensor data

Initializers declared with `data_location` EXTERNAL (or an `external_data` entry list) load their payload from a sibling file only when all of the following hold: `ONNXLimits.AllowExternalData` is true, the per-model caps `MaxExternalDataBytes` and `MaxExternalTensors` are positive and not exceeded, and a base directory is configured (`ImportONNX` uses the model file's directory; in-memory callers use `ParseONNXWithBaseDir`). Locations must be relative paths contained in the base directory: absolute paths, `..` traversal on either separator, and symlink escapes are rejected before any payload allocation. Declared `offset`/`length` must be decimal, non-negative, and consistent with the tensor's expected byte size; an optional `sha256:` checksum (or bare SHA-256 hex) is verified in constant time. A non-empty `basepath` entry that would redirect resolution away from the model directory is rejected rather than ignored. External tensors must not be mixed with inline `raw_data` or typed data. The default limits keep external data disabled.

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

### GGUF (bounded reader subset)

A Pure Go GGUF reader is available for an explicitly declared initial subset; it is implemented in Go with no Python, C/C++, llama.cpp, or other-language runtime dependency. `ParseGGUF` / `ParseGGUFFile` accept GGUF versions `2..3` only, validate magic, metadata key/value types, duplicate metadata and tensor names, tensor rank, overflow-safe element counts, alignment (`general.alignment`, default 32), tensor byte ranges, and non-overlapping regions under `GGUFLimits`. Split artifacts (`general.split.count` other than 1) and tensor types outside the registry are rejected explicitly. Tensor payloads are read on demand through the caller's `io.ReaderAt` source (`TensorBytes`, `TensorFloat32`); parsing does not copy whole weights into memory by default.

The separate GGML registry (`GGMLTypes`) covers exactly `F32`, `F16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, and `Q8_1` as decodable types, with exact block layouts preserved — they are never reinterpreted as generic INT4/INT8 schemes. `DequantizeGGMLTensor` is the Pure Go reference decoder and `DotGGMLTensorFloat32` consumes packed blocks without materializing a full dequantized tensor. The K-quant types (`Q2_K`…`Q8_K`) are registered for block-size purposes only, so real files containing them enumerate and validate, but they have no decoder yet; IQ-family types and importance matrices are likewise not supported. Architecture assembly, tokenizer binding, forward execution, and generation exist only for the declared decoder-only subset described next — a readable GGUF file is not by itself an executable GoTorch model. (Verified against local Ollama GGUF blobs with an env-gated smoke test: `embeddinggemma-2` Q8_0/F32, `qwen3vl`, and `lfm3` Q4_K/Q6_K files all parse and enumerate; only their F32/F16/Q8_0 tensors decode.)

For the declared `llama`/`mistral`/`qwen2` decoder-only subset, `GGUFModelLoader` maps GGUF metadata to a validated descriptor, constructs the GoTorch decoder-only model, binds named tensors through a `StateDict`, binds the tokenizer from `tokenizer.ggml.*` metadata (GPT-2 byte-level BPE with the standard byte-to-unicode mapping, and an SPM mode with `▁` normalization and `<0xXX>` byte fallback for `llama` tokenizers; duplicate tokens, malformed merges, and token counts exceeding the embedding vocabulary are rejected), and executes forward passes in Pure Go. `GGUFGenerator` connects the loaded model to autoregressive generation with incremental KV-state prefill/decode (TASK_30 T30.1): each decode step consumes only the new token against per-layer transformer KV state, the `generation.KVCache` is mirrored from that state (including reconstruction from prefix-seeded caches), and the evict-oldest policy is rejected because absolute positions cannot shift. Custom `LoadedModel` implementations that do not offer KV state use an explicit full-recompute fallback with identical outputs. Bounded prompt/total tokens, the model's own context limit, stop conditions, and streaming are enforced. Batching compatibility is decided explicitly by `EvaluateBatchCompatibility` per dimension — model kind, compute dtype (float32/float64), quantization type (decodable GGML registry types only, so K-quants are incompatible), maximum sequence length against the model context and cache capacity, and cache layout (`kv-cache` incremental and the `full-recompute` reference layout are accepted; evict-oldest is rejected). Compatible batches execute as independent single sequences — there is no padded batched forward kernel; the request scheduler can execute a compatible batch sequentially (default) or concurrently across streams (`ContinuousBatchConfig.ExecuteConcurrent` via the `InferFunc` adapters, TASK_30 T30.3), and chunked prefill is available through the generators' `PrefillChunkSize` options with identical outputs — and `cmd/gguf` provides `inspect`, `validate`, `load`, `generate`, `benchmark`, and `manifest` examples. Optionally, KV storage can run in block mode (TASK_30 T30.2: `GGUFGeneratorOptions.BlockAllocator` / `TextBundleOptions.BlockAllocator`): mirrored KV lives in lease-backed tensor blocks from a shared `KVBlockAllocator` bounded by `MaxBlocks` and memory budget, mirror writes are delta appends, prefix snapshots share block leases, and semantic prefix keys (`PrefixCacheKey`) gate reuse; without an allocator the contiguous mirror above is used. Real-checkpoint qualification (TASK_30 T30.4): the redistributable Qwen2.5-0.5B-Instruct GGUF in Q4_0 (Apache-2.0, HuggingFace commit-pinned, SHA-256 pinned in `TestGGUFRealCheckpointQualification`) loads, tokenizes, prefills, incrementally decodes, and closes end-to-end in Pure Go (291 tensors: Q4_0×169, F32×121 including Qwen2 attention biases, Q8_0×1 LM head; vocabulary/hidden/layers/RoPE-frequency/intermediate dimensions resolved from the file's own `qwen2.*` metadata), and greedy token outputs match the pinned Ollama/llama.cpp reference on the recorded evaluation prompts. Eager F32 load/bind for this 0.5B checkpoint measured ~106–140s and decode ~9s/token on the recorded Windows host (see the TASK_30 audit addenda) — correctness is qualified, performance at this scale is not. The signed-off compatibility manifest (`BuildQuantizedCompatibilityManifest`, printed by `cmd/gguf manifest`) records each format/architecture/quantization/platform combination with the five compatibility levels kept separate; `parity_verified` is claimed only where golden tests compare executor output against independently written reference formulas within pinned tolerances (see `onnx_parity_test.go`), never as a blanket parity claim against llama.cpp, ONNX Runtime, or another external framework.

GPTQ has a Pure Go dequantizer for a declared 4-bit-family subset (`quantization.DequantizeGPTQWeight`, bound per linear by `interop.DequantizeGPTQLinearWeight`): bits 2, 4, and 8 with packing along the input dimension, group sizes that divide the input features (including the common 16/32/64/128), optional `desc_act` group indices, and asymmetric or symmetric zero points. This converts one quantized linear weight to dense `[out, in]` form; full GPTQ checkpoint assembly into a model is not yet claimed, and unsupported bit widths or shapes are rejected explicitly. Sparse GPTQ variants are rejected when declared (`GPTQConfig.Sparse`), and a `g_idx` tensor supplied without `desc_act` is rejected rather than silently applied. AWQ has a Pure Go dequantizer for the declared GEMM subset (`quantization.DequantizeAWQWeight`, bound per linear by `interop.DequantizeAWQLinearWeight`): bits 2, 4, and 8 packed along the output dimension, with the 4-bit `[0,2,4,6,1,3,5,7]` interleave undone and 8-bit in natural order; the incompatible GEMV and GEMV-fast/llm-awq packings, and the vLLM `awq_marlin` 8-bit interleave, are not supported and are rejected explicitly when declared via `AWQConfig.Packing` (only `""`/`gemm` is accepted). EXL2 likewise has a Pure Go decoder for its declared subset (`quantization.DequantizeEXL2Weight`, bound per linear by `interop.DequantizeEXL2LinearWeight`): per-group bit widths 2/3/4/5/6/8 read from `q_groups`, column bitstream packing, 4-bit packed scales with upstream half-precision scale reconstruction, and `q_invperm` unscrambling. As with GPTQ, these convert one quantized linear weight to dense form; full checkpoint assembly into an executable model is not yet claimed for any of the three schemes, and unsupported widths, shapes, or packing variants are rejected explicitly. Sparse variants of GPTQ and EXL2 are rejected when declared, per-group EXL2 bit widths outside {2,3,4,5,6,8} are rejected, and tensors produced for one scheme are never reinterpreted through another scheme's decoder (each decoder accepts only its own typed config and packed layouts, and cross-scheme tensor feeds fail scheme-shape validation). GoTorch's native blockwise INT8/NF4/FP4 schemes are separate formats and do not imply GPTQ/AWQ/EXL2 compatibility.

### Hugging Face config metadata

`float16`, `bfloat16`, `float32` and `float64` are implemented config dtype tokens mapped through `LookupDType(FormatHuggingFace, name)`. Their status is `experimental`. `auto` is unsupported as a dtype value because it must be resolved from weight metadata first.

## Unsupported scope

Support is a closed list: `Operators`, `DTypes` and `HuggingFaceArchitectures` are the source of truth. A capability is not supported merely because a format mentions it or because a related GoTorch operation exists locally.

### ONNX

Everything outside the operator table is deliberately unsupported. Operators, domains, constrained attributes and disallowed operator dtypes fail with `errs.ErrUnsupportedOperation` or `errs.ErrUnsupportedDType`; version and opset-range failures use `errs.ErrUnsupportedSerializationVersion`. This includes:

- non-default domains, custom operators, and control-flow/loop operators such as `If`, `Loop` and `Scan`;
- string, quantization/dequantization, random, dynamic-shape and indexing operators not present in the table;
- an opset outside `7..22`, an IR version outside `7..10`, or an operator below its declared `MinOpset`;
- graph shapes and attributes beyond the declared subset: non-2D `Conv`/`MaxPool`/`AveragePool`, arbitrary-axis `Concat`, `Gemm transA=true`, `Reshape allowzero=true`, `AveragePool count_include_pad=true`, non-`none` `Gelu approximate`, and `ReduceSum`/`ReduceMean` without a constant `axes` input;
- operator dtypes other than `float32` and `float64`, even when that dtype is accepted for a serialized initializer.

The importer and exporter reject these cases instead of rewriting the graph. Exported mappings stay `experimental`; Compatibility manifests must declare only operators present in the registry.

### Dtype and metadata tokens

- ONNX: `COMPLEX64`, `COMPLEX128`, `STRING`, `FLOAT8E4M3FN`, `FLOAT8E5M2`.
- Safetensors: `F8_E4M3`, `F8_E5M2`. The sharded index also rejects metadata fields other than `total_size` and shard names that are not safe basenames.
- Native: `complex64`, `complex128`.
- Hugging Face config: `auto` is unsupported until resolved from weight metadata. Unknown `model_type`, class, generation field and architecture with `planned` status are also rejected.

Unknown tokens fail as well. Callers must not infer a dtype from a file name, tensor name or nearby metadata.

### Architectures

- Experimental mappings: `llama`, `mistral`, and `qwen2` (bounded config/generation metadata, plus the decoder-only build-and-load subset described above).
- Planned mappings, declared for diagnosis and rejected by validation today: `bert` and `gpt2`.
- Unsupported: every other Hugging Face `model_type`, and any class outside the accepted class list for a declared `model_type`. Loading weights alone never promotes an architecture out of this list.

## Conversion rules

- There is no implicit dtype promotion, requantization, scaling or layout rewrite. A mismatch fails with `errs.ErrUnsupportedDType`, `errs.ErrUnsupportedOperation` or `errs.ErrInvalidArgument` depending on where it is detected.
- Direct mapping preserves the declared GoTorch dtype and value. Integer data is range-checked; file endianness is handled by the format codec, not exposed as a conversion option.
- Float16 and bfloat16 are stored as raw GoTorch bit patterns. ONNX requires `raw_data` and the exporter always emits `raw_data`; native stores the bits directly; Safetensors preserves the bits in storage and expands to float32 only at the compute boundary through `src/quantization`. No silent precision claim is made.
- ONNX import produces a validated graph description and ONNX export serializes one. The closed-registry executor above runs only the declared executable subset in Pure Go; it does not perform constant folding, map an arbitrary external graph to a GoTorch architecture, or execute operators outside the registry.
- A Safetensors or native weight file is weights/checkpoint data only. It does not imply support for the source architecture, tokenizer, generation configuration or inference path; that support is reported per artifact by the compatibility manifests manifest. Sharded weight loading by itself materializes named tensors; the decoder-only builder described above additionally translates the declared llama/mistral/qwen2 layout keys and binds them to a constructed model under strict validation. Arbitrary parameter names outside that declared layout are rejected, not translated ad hoc.

## Migrating PyTorch operations: differences and workarounds

The table below is the operation-level migration guide for code that must be rewritten, not a compatibility shim. When a row says "reject", the correct migration is to fail conversion with that limitation recorded — not to approximate the PyTorch behaviour silently. Optimizer and scheduler variants have their own supported-subset rules in [Training and optimizer migration](#training-and-optimizer-migration); this table covers tensor/operator translation.

| PyTorch pattern | Behavioural difference | Migration in GoTorch |
|---|---|---|
| Mixed-dtype arithmetic (`int + float`, dtype promotion tables) | PyTorch promotes operand dtypes automatically. GoTorch has no implicit promotion: a dtype mismatch fails with `errs.ErrUnsupportedDType`. | Convert operands explicitly to one declared dtype before the operation (usually float32/float64) and record the conversion; never rely on promotion. |
| In-place updates (`add_`, `mul_`, `copy_`, `index_put_`, `relu_`) | GoTorch tensors are owned values; the public `Tensor` API has no in-place mutation surface, and autograd graphs treat variables as immutable snapshots. | Rewrite functionally: bind the result to a new variable/tensor and update the caller's reference. Code that aliases a tensor across an in-place update must be restructured so every consumer reads the new value. |
| Advanced indexing, negative indices, negative strides | GoTorch indexing is bounds-checked with non-negative strides only; negative-stride views are unsupported. | Resolve negative indices during translation, express advanced indexing as explicit slice/select/gather steps over materialized tensors, and reject negative-stride views. |
| `channels_last` layout | PyTorch may store NCHW activations in channels-last order. GoTorch convolution/pooling is documented for 2D spatial (NCHW) logical order. | Convert to contiguous NCHW order before import (the external converter materializes logical order); do not reinterpret raw bytes as if layout were preserved. |
| Batched or broadcast matmul (`@` on rank > 2, `bmm` with broadcasting) | GoTorch matmul accepts rank-2 operands only. | Slice/loop over the batch dimension with rank-2 matmuls, or reshape away batching where the math allows; broadcast operands must be materialized explicitly. |
| `linear` with transposed weight storage | PyTorch linear weight is `[out, in]` and may be a transposed view in memory. | Materialize the weight in logical `[out, in]` order for `nn.Linear`; bias is a separate explicit parameter. |
| Conv/pool padding modes, NHWC, 1D/3D kernels | GoTorch maps only 2D spatial convolution/pooling with explicit padding. | Normalize to NCHW 2D form, make padding an explicit parameter, and reject non-2D kernels instead of padding them into shape. |
| `avg_pool2d(count_include_pad=True)` | GoTorch average pooling does not support `count_include_pad=true`. | Reject the conversion, or pre-divide by the padded count outside the pool only when the surrounding graph is rewritten and re-verified; never silently drop the flag. |
| `softmax(dim)` / `log_softmax(dim)` on an arbitrary axis | GoTorch `nn.Softmax`/`nn.LogSoftmax` operate on the **last** axis only. | Transpose the target axis to last, apply softmax, then transpose back (inverse permutation). |
| `cat` on an arbitrary axis | GoTorch `nn.ConcatTime` concatenates only along the sequence/time position of its documented layouts. | Transpose the concatenation axis into the time position, concat, then transpose back — or restructure the tensor layout so time is already the concat axis. Prefer restructuring; transposes are easy to mislabel. |
| `reshape(-1, ...)` / `view` on non-contiguous tensors | `nn.Reshape` takes explicit target dimensions (no `-1` inference), and tensor-level `Reshape` is a view that requires contiguous input. | Compute the inferred dimension from the element count in Go code, and materialize a contiguous copy before any view-style reshape. |
| `permute` / `transpose` | Both map to an explicit axis permutation in GoTorch (`nn.Transpose` with a full permutation), not a lazily reinterpreted storage view. | Pass the full permutation explicitly; verify the inverse permutation used for gradients is the mathematical inverse of the forward one. |
| `gelu(approximate='tanh')` (`gelu_new`) | Exact erf GELU and the tanh approximation are different numerics and are never interchangeable. | Use `nn.GELUTanh` for the tanh form and exact `nn.GELU` otherwise. ONNX import accepts only `approximate=none`; a tanh checkpoint must be renamed/re-exported, not silently mapped to exact GELU. |
| Reductions `sum(dim, keepdim=True)` | GoTorch full reductions (`Sum`/`Mean`) collapse to a scalar; axis reductions are separate operations. | Use `SumAxes`/`MeanAxes` with explicit axes and `keepDims`. Compare results with the published tolerances — reduction order may differ between backends, so bitwise equality is not promised. |
| `embedding(..., padding_idx=...)`, sparse gradients | GoTorch embedding is a dense row lookup; there is no `padding_idx` suppression or sparse-gradient path. | Handle padding externally (mask/zero the pad row's gradient in your own loss wiring) and densify sparse updates before the optimizer step, or reject the source. |
| Dropout and random ops (`randn`, `multinomial`, ...) | Randomness is not portable: PyTorch generator sequences do not continue in GoTorch. | Inject an explicit GoTorch RNG (seeded and recorded), set module train/eval mode deliberately, and treat output sequences as Go-native draws, not PyTorch continuations. |
| Dynamic shapes, control flow, custom ops, `torch.compile` graphs | GoTorch import accepts only the declared static ONNX subset; there is no graph-capture or tracing compatibility. | Export a static subgraph containing only listed operators, or rewrite the model in GoTorch APIs. Reject custom ops and data-dependent shapes at conversion with the limitation recorded. |
| `checkpoint`/activation-checkpointing and hooks | GoTorch training supports its own checkpointing policies and callbacks; PyTorch hooks and checkpoint segments have no direct equivalent. | Re-express the boundary as explicit GoTorch checkpointing/callbacks around the same tensor operations; do not translate hook side effects implicitly. |

## PyTorch checkpoint conversion strategy

GoTorch core does not deserialize pickle or arbitrary Python objects. Files ending in `.pt`, `.pth`, `.bin`, `.pkl`, `.pickle`, or `.ckpt` are rejected by `CheckWeightSourceSupported` and by direct conversion-plan validation. This includes custom-object checkpoint payloads: they are not inspected, repaired, or executed by the core. `PyTorchConversionContractVersion = 1` records the rules below; `PyTorchConversionPathways`, `PyTorchConversionPlan.Validate`, and `ValidateConvertedPyTorchArtifact` expose them in `src/interop`.

| Pathway | Source handled by core | Output validated by core | Boundary |
|---|---|---|---|
| `state_dict_safetensors` | Safetensors only | Safetensors | A state dict already exported as Safetensors is parsed with bounded dtype, shape, offset, and payload checks. |
| `supported_onnx` | ONNX only | ONNX | Only the declared IR, opset, domain, dtype, and operator subset is imported and validated. |
| `audited_external_converter` | Not opened by core | Safetensors | A separate converter process produces tensors; GoTorch validates only the resulting bounded artifact. |

For a GoTorch-native state dict that is already in memory, `MarshalStateDictSafetensors` and `WriteStateDictSafetensorsFile` use the same bounded Safetensors writer and atomic file replacement as other Safetensors output. This does not read a PyTorch checkpoint; it publishes GoTorch tensors in a safe interchange format.

An external converter is a trusted conversion environment, not a runtime dependency. If it loads a pickle-based `.pt` file, that loading step can execute code from the checkpoint, so it must run only on checkpoints from a trusted source in an isolated environment. The conversion plan must record the converter name, converter version, and PyTorch version as pinned values (floating references such as `latest` are rejected), identify the converter runtime, and acknowledge trusted execution. `RequiresPythonAtRuntime` must remain false: Python is never required to build, load, or run the converted GoTorch model. Those plan fields are provenance for operators; they are not executed or trusted as proof by GoTorch.

`ValidateConvertedPyTorchArtifact` validates the plan and then opens only `OutputArtifact`. For Safetensors/external-converter output it reports tensor names and dtype counts after full header, offset, shape, and payload validation. For ONNX output it reports initializer count and node count after graph validation. A passing report proves that the output satisfies the bounded format contract. It does not prove converter provenance, authenticity, model quality, tokenizer agreement, or numerical equivalence with PyTorch.

### Training and optimizer migration

Model weights and training state are converted separately. Do not copy a PyTorch optimizer, scheduler, sampler, or RNG pickle object into GoTorch state fields. A trusted external converter first extracts a bounded, sanitized representation; GoTorch then validates that representation and emits its versioned native state. The sanitized representation is keyed by fully-qualified GoTorch parameter names, flattens each tensor in logical row-major order, and carries one hyperparameter set for the parameters it covers. `PyTorchTrainingContractVersion = 1` records this contract.

Supported optimizer subset (`PyTorchOptimizerSupportMatrix`, `NewSGDFromPyTorchState`, `NewAdamFromPyTorchState`):

- **SGD:** dense float32/float64 parameters, non-Nesterov, `dampening = 0`, `maximize = false`, momentum in `[0,1)`, and PyTorch's coupled L2 weight decay. With momentum, every parameter must have a velocity; with zero momentum, velocity state must be absent. PyTorch Nesterov is rejected because its lookahead expression differs from the GoTorch Nesterov formula.
- **Adam:** dense float32/float64 parameters, `amsgrad = false`, `maximize = false`, explicit beta1/beta2/epsilon/weight-decay values, a non-negative completed-step count per parameter, and raw (uncorrected) `exp_avg` / `exp_avg_sq` moments. The migrated step count is preserved so the next step applies bias correction with `step+1`, exactly as the reference update. Adam uses coupled decay before the moments; AdamW uses the same moments with decoupled decay added to the update.
- Every supplied parameter must have state of exactly the parameter's element count, and all state values must be finite. `exp_avg_sq` must additionally be non-negative. Missing, unknown, duplicated, or incorrectly sized entries fail before a GoTorch optimizer is returned.

Supported scheduler subset (`NewSchedulerFromPyTorchState`): `constant`, `exponential`, `step_lr`, `linear`, `cosine` (without restarts), and `warmup`. The sanitized state carries the schedule definition, completed step, base learning rate, and current learning rate. Conversion recomputes the current learning rate from the schedule formula at that step and rejects a mismatch, then restores the native `optim.SchedulerState` (step, base learning rate, current learning rate). Reconstructing only a step count is not enough when the schedule definition differs.

`NewTrainingCheckpointFromPyTorchStates` assembles the migrated model state, exactly one converted optimizer, optional scheduler state, progress, explicit RNG seed/draw count, and metadata into a current-version `training.Checkpoint`. It validates that the checkpoint learning rate matches a migrated scheduler when one is present, and marshals the result before returning it.

Explicitly unsupported variants fail with `errs.ErrUnsupportedOperation` or a precise validation error instead of being approximated silently:

- SGD dampening, PyTorch Nesterov, and `maximize = true`;
- Adam/AdamW AMSGrad and `maximize = true`;
- sparse-gradient optimizer state that has not first been densified and validated by the external converter;
- heterogeneous parameter groups with different hyperparameters in one sanitized state;
- custom optimizers, optimizer hooks, and distributed or sharded optimizer state (including ZeRO-style partitions);
- custom/callable schedulers and schedulers outside the supported list, such as metric-dependent plateau scheduling, one-cycle schedules, warm-restart cosine schedules, and chained/sequential scheduler wrappers.

Fallback when a state is outside the supported subset: construct the corresponding GoTorch optimizer/scheduler with the intended hyperparameters and start with fresh momentum/moments and a rebuilt schedule step. Record that the resumed trajectory will differ from an exact PyTorch continuation. GoTorch optimizer bytes remain a versioned native format accepted through the optimizer's own `UnmarshalState`; a PyTorch state dict is never accepted directly in that field.

RNG and sampler state are not transferred as opaque PyTorch objects. Pin an explicit GoTorch RNG seed and record it with training progress; when resuming from a GoTorch checkpoint, `training.Checkpoint.RNGSeed` and `RNGDrawCount` (or sampler state where recorded) define the reproducible Go-side continuation. This produces deterministic GoTorch behaviour, not the same random sequence as PyTorch.

## Python API and runtime boundary

“PyTorch compatibility” is not one claim. GoTorch distinguishes three separate categories, recorded as a closed matrix by `PyTorchCompatibilityBoundaries` (`PyTorchBoundaryContractVersion = 1`). Success in one category does not imply success in either of the others.

| Category | Meaning | GoTorch stance |
|---|---|---|
| Artifact migration | A file produced outside the core is parsed and validated as bounded data. | Supported only for the declared Safetensors, restricted ONNX, and sanitized optimizer/scheduler subsets above. Pickle checkpoints are rejected by the core. |
| API translation | A PyTorch workflow is rewritten using equivalent GoTorch concepts. | Manual translation with Go examples; explicitly **not** source-level compatibility. |
| Runtime binding | GoTorch embeds, links, or invokes a Python/PyTorch runtime as part of model execution. | Not adopted in core. The only accepted Python-adjacent role is a separate trusted converter process that produces artifacts for GoTorch to validate. |

The following source-level compatibilities are explicitly **not** promised, even where a functional Go analogue exists:

- `torch.Tensor` is not `tensor.Tensor`: GoTorch tensors are owned values with explicit copy/close and no implicit dtype promotion, while differentiable leaves are `autograd.Variable` values on a caller-provided tape.
- `torch.nn.Module` is not a drop-in base class: models are composed from `nn.Module`/`ModuleBase` parts, registered parameters and buffers, and an explicit `nn.Context`. See `ExamplePyTorchCompatibilityBoundaries_moduleLinear`.
- `torch.autograd` is not emulated: gradients are recorded on an explicit `autograd.Tape`, accumulated through caller-driven `Backward`, and read from variables. See `ExamplePyTorchCompatibilityBoundaries_tensorAutograd`.
- `torch.compile` has no decorator, graph-capture, or source compatibility. Compiled execution, where used, is through explicitly built and validated GoTorch compiler graph/`Session` APIs and their declared operator subset.
- `torch.distributed` has no API compatibility. Distributed execution uses GoTorch's own run/rank/world identity, membership, transport, and collective contracts.

Minimal Python interoperability was evaluated against a concrete-benefit bar. The benefit that survives that bar is **trusted external conversion**: a pinned converter outside the core can turn a trusted PyTorch checkpoint into bounded Safetensors/ONNX artifacts or the sanitized training-state representation above, after which GoTorch validates the output independently. Embedding a Python interpreter, linking LibTorch, or making core execution call a Python subprocess/RPC bridge was not adopted: it would couple core builds to a foreign runtime, import a large untrusted-code execution surface into the trusted parsing boundary, and add failure modes without providing a migration capability beyond validated artifacts plus Go-native execution. That decision can be revisited only for a named missing capability with an isolated process boundary, pinned versions, a bounded versioned protocol, conformance tests, and proof that core builds and failure isolation are unchanged. Until then, `RequiresPythonAtRuntime` must remain false.

Failure isolation follows from the boundary rather than from a fallback path inside a bridge: the core never invokes a Python converter, so a converter crash, hang, or malicious output cannot execute inside GoTorch. Mismatched or unbounded output is rejected by the same bounded parsers used for every artifact, and a failed conversion leaves any already-validated GoTorch state untouched. Applications that choose to orchestrate an external converter own that process boundary themselves; GoTorch supplies only the plan validation and artifact validation contracts.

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
- The compatibility regression suite in `src/interop/regression_suite_test.go` pins the contract versions above, the PyTorch 2.4.0 reference-fixture version and tolerances, deterministic reference-model forward/bundle parity, Safetensors/native/ONNX round trips with corruption rejection, default-CPU-registry versus Pure Go reference parity, schema-version upgrade boundaries, and the published unsupported lists. Changing a pinned version, fixture tolerance, or unsupported entry without updating that suite and this document is a compatibility change.

## Direct Go workflow

The Go-native path is documented in [Direct Go model loading and conversion workflows](GO_MODEL_WORKFLOWS.md): validate the manifest and fixtures, parse config and optional generation metadata, resolve the plan, load tokenizer assets, read the sharded index and materialize declared dtypes into `nn.StateDict`, then exchange tensors through Safetensors, native containers or an ONNX graph description. No Python export script, external converter or CGo binding is required for these subsets.

The workflow stops at validated artifacts. It does not construct a full model, bind arbitrary parameter names to modules, or prove equality with an external framework; ONNX execution is limited to the closed-registry subset above, and GGUF generation runs through the bounded generator described in the TASK_14 contracts. `bert`, `gpt2`, architectures outside the registry, and operators or attribute combinations outside the matrix and executable registry remain explicitly unsupported. Loading a weight file alone never upgrades an architecture to `supported`.
