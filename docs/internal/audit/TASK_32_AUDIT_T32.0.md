# TASK_32 Audit — T32.0 Existing Capability and Gap Audit

> **Audit date:** 2026-12-10
> **Repository:** `adhitiad/gotorch`
> **Audited main commit:** `02c6f891a406890fa17b9cc30c5203be889c162f`
> **Stable package baseline:** `v0.2.7`
> **Selected qualification target:** `HuggingFaceTB/SmolLM2-135M-Instruct` (pinned below)
> **Status:** T32.0 source/test audit and fixture selection complete. This report does not claim that the selected real checkpoint has been loaded or qualified.

## 1. Executive result

The repository already has the essential parts of a bounded Hugging Face/SafeTensors loader: config parsing, tokenizer asset readers, SafeTensors readers and shard index, weight mapping, model construction, strict state-dictionary loading, and decoder-only forward execution.

The critical gap is integration and qualification, not absence of every component. Existing `model_build_test.go` creates synthetic Hugging Face-shaped tensor fixtures, writes them into SafeTensors shards, loads them into a decoder-only model, and verifies forward parity against a manually constructed model. It is not a real model downloaded from Hugging Face and does not prove tokenizer equivalence.

**Decision:** retain the existing `src/interop` and `src/transformer` implementations. Do not create a parallel loader. Use one small, pinned, Apache-2.0 Llama checkpoint to close the real-checkpoint path first; only then widen architecture coverage.

## 2. Source inventory

| Concern | Existing implementation | Current evidence / boundary |
|---|---|---|
| Hugging Face config | `src/interop/huggingface_config.go` | Bounded allow-list parser with duplicate/unknown-field rejection; model-specific config fields outside the allow-list currently fail. |
| Architecture registry | `src/interop/huggingface_arch.go` | `llama`, `mistral`, `qwen2` are `experimental`; `bert` and `gpt2` are `planned`. A registry entry is not full model compatibility. |
| HF execution plan | `src/interop/huggingface_plan.go` | Validates dimensions/head counts and creates a model plan; it does not load files or build the model. |
| Weight name mapping | `src/interop/model_mapping.go` | Maps decoder-only embedding, norms, q/k/v/o, SwiGLU and LM-head weight names. Current mapping is weight-only for attention projections; q/k/v bias names are not mapped. |
| SafeTensors file reader | `src/interop/safetensors.go` and related files | Bounded header/tensor parsing and tensor extraction exist. |
| SafeTensors shard index | `src/interop/safetensors_index.go` | Strict `safetensors.index.json` parser with limits and safe shard names. |
| SafeTensors state loader | `src/interop/safetensors_loader.go` | Loads indexed tensors in deterministic shard/name order, checks sizes/counts/dtypes and strict key diagnostics, and constructs an `nn.StateDict`. |
| Model builder | `src/interop/model_build.go` | `BuildAndLoadDecoderOnlyModel` builds the generic decoder-only model and requires a pre-built `SafetensorsIndex`; supports F32/F64 target model dtypes and converts F16/BF16 inputs to F32/F64. |
| Transformer model | `src/transformer/` | Decoder-only embedding, decoder blocks, final norm, LM head, GQA and KV-state forward path exist. Generic decoder descriptor defaults to RMSNorm, SwiGLU, RoPE, and no attention QKV bias. |
| Generic tokenizer assets | `src/data/tokenizer_config.go`, `tokenizer_from_config.go`, `bpe.go`, `unigram.go` | Reads vocab.json/vocab.txt, merges.txt, added_tokens.json, special_tokens_map.json and tokenizer_config.json. Does not parse the full Hugging Face `tokenizer.json` graph. |
| GGUF runtime/tokenizer | `src/inference/gguf_model.go`, `gguf_tokenizer.go` | Separate real-checkpoint GGUF loader path with tokenizer metadata, model assembly, incremental inference and an independently qualified Qwen2.5-0.5B Q4_0 fixture (TASK_30). This does not establish equivalent SafeTensors/HF support. |

## 3. Existing test path traced

The current synthetic HF-shaped test path is:

1. `src/interop/model_build_test.go` creates Llama-like tensors with `hfEntries`.
2. Test helpers write those values as SafeTensors files and create a sharded index using `writeTwoShards`.
3. `BuildAndLoadDecoderOnlyModel` resolves the decoder descriptor, creates a skeleton model, derives expected HF keys from model parameters, and calls `LoadSafetensorsWeights` in strict mode.
4. The builder converts allowed source dtypes to the selected target dtype, binds the StateDict using `nn.LoadStateDict`, and checks that every model parameter is present.
5. `TestBuildAndLoadDecoderOnlyUntiedParity` compares its forward result with a manually constructed model and uses a 1e-5 output tolerance. Separate tests cover tied embeddings, F16-to-F32 conversion, missing/unexpected keys, shape mismatch, and explicit tied/untied conflicts.

This traces the loader mechanics from serialized bytes to model forward. The fixture is generated inside a test and is **not** external model provenance. Separately, TASK_30 documents the real Qwen2.5-0.5B Q4_0 GGUF path. That GGUF path is evidence for the GGUF runtime, not the HF SafeTensors builder.

## 4. Material gaps found

### 4.1 No first-class single-file checkpoint assembly

The selected Hugging Face artifact is the normal single-file `model.safetensors` layout. The current public builder takes a `*SafetensorsIndex` and the loader resolves each tensor through a shard map. Existing model-build tests exercise indexed multi-shard files. T32.1/T32.2 must add a single-file entry path or a validated index-construction path using the existing reader; it must not add a second file parser.

### 4.2 Hugging Face config allow-list is narrower than the selected real config

The pinned config includes fields such as `attention_bias`, `attention_dropout`, `initializer_range`, `is_llama_config`, `mlp_bias`, `pretraining_tp`, `rope_interleaved`, `rope_scaling`, and nested `transformers.js_config`. The current strict config parser rejects fields outside its allow-list.

T32.1 must classify each field:
- parse and validate fields that affect model semantics;
- accept and explicitly preserve/ignore documented metadata only where it cannot change the instantiated graph;
- reject unsupported non-default variants (for example, non-null rope scaling or interleaved RoPE until specifically implemented).

Unknown arbitrary fields must remain rejected.

The selected fixture uses `attention_bias=false`, `mlp_bias=false`, and `rope_interleaved=false`, so it does not require QKV bias or a new RoPE variant for its declared baseline. Qwen2.5 remains a later target: its attention bias must be represented, mapped, loaded, and tested before it is claimed.

### 4.3 Tokenizer parity is not established

The repository reads common tokenizer sidecar assets and supports generic BPE/byte-BPE/WordPiece/Unigram algorithms, but it does not consume the full Hugging Face `tokenizer.json` graph. The current `BPETokenizer.Encode` uses GoTorch's own word-span logic; this is not evidence that the Hugging Face ByteLevel pre-tokenizer and normalization pipeline are reproduced.

For the selected model, the next work must compare token IDs and decode output against the pinned Hugging Face tokenizer on multilingual, whitespace, punctuation, code, special-token, and Unicode fixtures. A vocab-size match alone is insufficient. Do not load or generate text through a tokenizer that has not passed exact token-ID parity.

### 4.4 Model assembly constraints

- The builder currently maps attention projection weights; it does not map q/k/v bias parameters. This is acceptable for the selected Llama fixture only because its config says `attention_bias=false`.
- The builder has F32/F64 target model dtypes. BF16 SafeTensors can be converted to F32 through the existing conversion utility, but tests currently demonstrate F16 conversion more directly than a real BF16 checkpoint.
- Tied embedding behavior is implemented and covered by a synthetic test. The selected fixture declares `tie_word_embeddings=true`, so real checkpoint qualification must verify that the weight file omits the separate LM head and that model embedding/head parameters are the same underlying parameter.
- Strict missing/unexpected mapping and final parameter coverage checks exist. Preserve them; do not silently initialize missing pretrained weights.
- The loader reads SafeTensors shards into named tensors and then constructs a StateDict. The selected real path is not yet proven to be zero-copy, streaming, or fully memory-mapped. Report peak RSS and conversion copies; do not call it lazy/off-heap unless source and measurements prove that path.

### 4.5 Existing resource bounds

The default SafeTensors load limits are 1 GiB per shard, 4 GiB total, 4096 tensors, and 2^26 elements per tensor (plus header/rank/string limits). The selected 269 MB single-file checkpoint is within the file-size budget, and its largest expected matrix is below the per-tensor element limit. The full model has roughly 134.5M parameters across many tensors; that total must not be confused with the per-tensor limit. T32.4 must measure actual RSS and peak conversion memory.

## 5. Initial architecture and checkpoint decision

**GO for qualification target only — not yet supported.**

| Field | Selected value |
|---|---|
| Model repository | `HuggingFaceTB/SmolLM2-135M-Instruct` |
| Architecture / class | `llama` / `LlamaForCausalLM` |
| Model parameters | approximately 134.5M |
| License | Apache-2.0 (verify and retain exact upstream model card at qualification time) |
| Pinned repository revision | `83212e1e2b3cfd6958f3707877bb878945dea8ee` |
| Weight file | `model.safetensors` (single file; approximately 269 MB) |
| Weight SHA-256 | `5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c` |
| Xet object hash | `73b079dc7bd546aed26d20a82289bd752fc52a2fda13e7f2b551f3af73845b59` |
| Config dimensions | vocab 49,152; hidden 576; intermediate 1,536; 30 layers; 9 query heads; 3 KV heads; head dimension 64; max positions 8,192 |
| Model details | RMSNorm epsilon 1e-5; SwiGLU; RoPE theta 100,000; tied word embeddings; source dtype BF16; Q/K/V attention bias false |
| Tokenizer files listed upstream | `tokenizer.json`, `tokenizer_config.json`, `vocab.json`, `merges.txt`, `special_tokens_map.json` |

The revision, config, license and weight checksum were checked against the upstream Hugging Face artifact pages on the audit date. The artifact remains an external input: qualification must download it at the pinned revision, verify the SHA-256 locally, and record all tokenizer file names/digests as well.

Why this fixture first:
- small enough for routine CPU qualification compared with multi-billion-parameter checkpoints;
- Apache-2.0 and a pinned real SafeTensors artifact;
- uses the existing `llama` architecture mapping and standard decoder-only model shape;
- tied embeddings and BF16 exercise real loader behavior beyond the current synthetic F16 fixture;
- QKV bias is false, avoiding an unimplemented Qwen2.5 attention-bias path in the first target.

Counterpoint: this is still only one Llama-family model and does not establish Qwen2, Mistral, MoE, vision, audio, or broad Hugging Face compatibility. It is a first vertical slice, not an ecosystem-wide coverage claim.

## 6. Reuse decisions and no-duplicate rules

1. Reuse `ReadSafetensorsFile`, `ReadSafetensorsIndexFile` / `ParseSafetensorsIndex`, `LoadSafetensorsWeights`, `MapDecoderOnlyKey`, `ResolveHuggingFacePlan`, `BuildAndLoadDecoderOnlyModel`, `nn.LoadStateDict`, and the existing transformer model.
2. Extend `huggingface_config.go` with an explicit, tested field policy rather than allowing arbitrary JSON keys.
3. Add single-file handling by building a verified index/view from the existing SafeTensors metadata reader or by a narrowly designed API over the same validated metadata.
4. Integrate tokenizer assets only through the existing `src/data` tokenization contracts; exact parity with the upstream tokenizer is a gate.
5. Do not build a parallel GGUF loader, SafeTensors reader, model registry, tokenizer core, or PEFT package.
6. Do not promote `llama`, `mistral`, or `qwen2` from experimental based solely on this audit or on a synthetic fixture.

## 7. Competitive target implications

GoTorch should not try to win by copying every API of the four comparison frameworks. The practical first advantage to prove is a complete Go-native CPU workflow: pinned model artifact → exact tokenizer → strict model assembly → inference → SFT/LoRA → saved artifacts, with no Python runtime in the mandatory core path.

The four competitors have distinct strengths; benchmark strata and fair-comparison rules are captured in [COMPETITIVE_TARGETS.md](../planning/COMPETITIVE_TARGETS.md). Current research references:
- Candle README: https://github.com/huggingface/candle
- Burn docs: https://burn.dev/docs/burn/
- PyTorch compiler FAQ: https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/torch.compiler_faq.html
- TensorFlow distributed training: https://www.tensorflow.org/guide/distributed_training

The main gaps that prevent a current claim of parity are:
- no real HF SafeTensors checkpoint qualification;
- no proven exact HF tokenizer parity for the selected model;
- a bounded compiler path, not full decoder inference/training compilation;
- model-backed SFT/LoRA still unqualified end-to-end;
- no physical GPU kernel execution and no separate-physical-host production qualification.

## 8. Verification record

- **Performed:** source inventory and source/test trace for the named Go files and existing test helpers.
- **Performed:** upstream model metadata/config/license/revision/file-size/checksum check.
- **Not performed:** downloading the 269 MB weight in this session; running Go tests, race tests, vet, benchmarks, or three-platform CI locally; executing the real model through the HF SafeTensors builder.
- **Conclusion:** T32.0 is complete as an audit and fixture-selection checkpoint only. T32.1 is the next implementation checkpoint; no real HF model support is claimed.