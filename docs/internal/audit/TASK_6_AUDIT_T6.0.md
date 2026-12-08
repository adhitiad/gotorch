# TASK_6 Audit T6.0 — Model and Operator Capability Inventory

> Date: 2026-12-05. Baseline: `main` after TASK_5 completion (commit `8e23345` + merge `accbe52`).
> Method: source inventory of `src/transformer`, `src/nn`, `src/peft`, `src/interop`,
> `src/data` (tokenizer), `src/generation`, `src/inference`, `src/quantization`, and
> `cmd/examples`, cross-checked against public docs (`MODEL_INTEROP.md`,
> `NEURAL_NETWORKS.md`, `CORE_CONTRACTS.md`, `KNOWN_LIMITATIONS.md`). Evidence commands:
> `go test ./src/transformer/ ./src/nn/ ./src/peft/ ./src/interop/ ./src/generation/
> ./src/inference/ ./src/quantization/ ./cmd/examples/ -count=1` — all PASS at audit time.
>
> Guardrail (from TASK_6): a transformer block, a config parser, or a weight reader is
> not a complete LLM engine. Every row below therefore separates primitives from
> complete load-and-run paths.

## 1. Inventory: implemented primitives vs complete paths

### 1.1 `src/transformer` — primitives only, no complete model

Implemented and tested (`transformer_test.go`, `attention_test.go`,
`attention_grad_test.go`, `block_test.go`, `feedforward_test.go`):

- `MultiHeadAttention` — single implementation covering MHA/GQA/MQA via
  `QueryHeads`/`KeyValueHeads` (validation: divisibility, `kvHeads <= queryHeads`,
  `ModelDim == QueryHeads*HeadDim`), causal flag, padding mask. Autograd gradients
  for inputs and weights are tested. Projections are bias-free `nn.Linear`.
- `EncoderBlock` (attention + residual + norm + FFN + residual + final norm),
  `DecoderBlock` (causal self-attention + cross-attention + FFN, optional encoder
  memory), `NewEncoderStack` (repeated encoder blocks). **There is no decoder-only
  stack constructor and no encoder-decoder stack.**
- `TokenEmbedding`, `RotaryEmbedding` (cos/sin tables, tested numerics).
  **RoPE is not integrated into `MultiHeadAttention`**: no RoPE field exists in
  `AttentionConfig`, and q/k are projected internally, so callers cannot apply
  `RotaryEmbedding` between projection and scoring without restructuring attention.
- `FeedForward` (GELU MLP) and `SwiGLU`, norms via `nn.LayerNorm`/`nn.RMSNorm`.
- Dtypes: `resolveDType` only accepts float32/float64; anything else silently
  defaults to float64 at construction (`contract.go:62-67`).

Missing for a complete model: embedding+stack+head assembly, LM head, tied-weight
semantics, decoder-only stack, learned positional embeddings (BERT/GPT-2 rows in
interop explicitly note "not implemented"), and any construction from a validated
config. No `Llama`/`Mistral`/`Qwen` types exist in the package.

### 1.2 `src/nn` — eager autograd modules, not compiler graphs

- Modules: `Linear`, activations, `LayerNorm`, `RMSNorm`, `Conv2D`, `MaxPool2D`,
  `AvgPool2D`, `Dropout`, losses (`MSELoss`, `CrossEntropyLoss`), module tree with
  named parameters/buffers.
- `StateDict` with `MarshalBinary`/`UnmarshalBinary` (versioned), and
  `LoadStateDict(module, state)` binding parameters/buffers **by name**
  (`state.go:214`). This is the binding primitive a model loader would use.
- Execution is autograd-tape eager. **There is no builder that lowers an `nn`
  module tree into a compiler `Graph`** (the tracer in `src/compiler/capture`
  covers only simple traced ops), so transformer blocks cannot run through
  `compiler.Session` today. Compiled parity for any nn/transformer block does not
  exist. See §5 for the TASK_5 feedback.

### 1.3 `src/interop` — metadata mapping and artifact I/O, no model assembly

- HF config parsing (`config.json` subset) and generation metadata parsing are
  bounded and tested. Architecture registry (`huggingface_arch.go`) contains
  exactly five rows:

  | model_type | status | GoTorch target | norm/ffn/position |
  |---|---|---|---|
  | `llama` | experimental | `transformer.decoder_block` | RMS / SwiGLU / RoPE |
  | `mistral` | experimental | `transformer.decoder_block` | RMS / SwiGLU / RoPE |
  | `qwen2` | experimental | `transformer.decoder_block` | RMS / SwiGLU / RoPE |
  | `bert` | planned (rejected by validation) | `transformer.encoder_stack` | Layer / GELU / learned |
  | `gpt2` | planned (rejected by validation) | `transformer.decoder_block` | Layer / GELU / learned |

  All rows declare dtypes float16/bfloat16/float32/float64, which overstates
  executability: nn/transformer modules only run float32/float64 (see §3).
- `ResolveHuggingFacePlan` maps config+generation metadata to primitive values
  (dims, heads, sampling config, BOS/EOS/PAD). **It does not construct modules,
  load weights, or execute** — its own doc comment says so (`huggingface_plan.go:11-13`).
  Note: `do_sample=false` is recorded as `DoSample=false`, but the resolved
  `SamplingConfig` still defaults to temperature 1.0 sampling; nothing downstream
  consumes a greedy intent (and greedy itself is broken, §4).
- Safetensors: bounded reader/writer, sharded index parsing, and
  `LoadSafetensorsWeights` materializing named tensors into `*nn.StateDict` with
  diagnostics (strict mode available). **Missing:** HF checkpoint key mapping
  (e.g. `model.layers.0.self_attn.q_proj.weight`) to GoTorch module parameter
  names, shape/dtype validation against a constructed model, and tied-weight
  handling. The loader produces a state dict; nothing binds it into a model
  because no model construction exists to bind into.
- ONNX import/export exist at `experimental` status for the documented operator
  subset; they do not execute and do not promote any architecture row.
- Compatibility manifests (version 1) validate dtype/operator/architecture
  references and fixture digests; they record support per architecture but do not
  construct or run models.

### 1.4 `src/data` — tokenizer exists, pipeline linkage does not

- `Tokenizer` interface (Encode/Decode/SpecialTokens/ID/Token) with implementations:
  BPE (incl. training), WordPiece, Unigram (SentencePiece-style algorithm),
  ByteTokenizer, CharLevelBPETokenizer. Bounded HF asset loading
  (`vocab.json`, `vocab.txt`, `merges.txt`, `added_tokens.json`,
  `special_tokens_map.json`, `tokenizer_config.json`, 32 MiB/file cap) in
  `tokenizer_config.go`.
- Gaps: **no SentencePiece `.model` (protobuf) loader** (the Unigram algorithm
  exists but cannot ingest standard `.model` files); **no chat template** anywhere
  in `src/` (grep: zero matches); no link from tokenizer identity/version into
  model compatibility manifests at construction time (manifests record tokenizer
  format/asset names via `ManifestTokenizerArtifact`, but nothing binds those
  assets to a constructed model or validates vocab size against a model plan's
  `VocabularySize`);
  `Encoding` carries offsets only where implementations provide them.

### 1.5 `src/generation` — generic loop over a callback, with defects

Implemented: `KVCache` (Get/Set/Reset/Close, per-layer entries), `Generator`
autoregressive loop over a caller-supplied `ForwardFn`, `SamplingConfig`
(temperature/top-k/top-p/repetition penalty/seed), stop conditions
(token/max/composite), context cancellation per step.

Defects found (file `src/generation/kv_cache.go`):

1. **Greedy decoding is not implemented.** `SamplingConfig` documents
   "0 or negative means greedy" (line 134), but `sample()` (lines 412-418) only
   scales logits when temperature > 0 and always draws from softmax with the RNG.
   There is no argmax path.
2. **Top-p always keeps only the top-1 token.** In `topP`, the loop variable `p`
   (current token probability) shadows the threshold parameter `p`
   (lines 489-491): the condition `cumProb >= float64(p)` is already true at
   `i == 0`, so `cutoffIdx` is always 1 whenever top-p filtering is active.
3. `Generator.Generate` never calls `SamplingConfig.Validate()`; invalid configs
   (negative temperature, top-p outside [0,1], non-positive repetition penalty)
   are silently accepted. A nil `stop` condition panics at the first check
   (line 315) instead of returning an error, and there is no internal max-token
   bound if the stop condition never fires.
4. `sample()` panics if `RNG` is nil (struct-literal construction bypassing
   `NewGenerator`, line 434) or if the vocabulary is empty (`softmax` indexes
   `values[0]`, line 530).
5. `KVCache` is **unbounded**: sequence growth is limited only by the caller's
   `ForwardFn`; there is no capacity/budget concept (T6.2 requires bounded
   memory). `Len()` assumes sequence length is shape dimension 1 of the key
   tensor (line 60) — an undocumented layout contract on `ForwardFn`.
   `Set` closes previously stored tensors and takes ownership of the new ones;
   that ownership transfer is not stated in the API docs.
6. No streaming token output: `Generate` returns a completed slice; there is no
   callback/channel per token (T6.2 streaming item is unimplemented).
7. Top-k keeps all tokens tied at the k-th value (can exceed k) — minor.

These contradict the generation claims in `CORE_CONTRACTS.md` (which describes
greedy/temperature/top-k/top-p/repetition as working policies). The public docs
must be corrected or the code fixed under T6.2; as of this audit the code is wrong.

### 1.6 `src/inference` — generic request sessions, no model wiring

`Session`/`BatchSession` provide bounded worker/queue request lifecycles over a
caller-supplied infer function. They are not connected to `generation.Generator`,
transformer modules, or the compiler `Session`; there is no model-serving path
that takes a loaded model. Cancellation/queue semantics are tested.

### 1.7 `src/peft` — adapter lifecycle mostly present

LoRA (`LoRALinear` with B@A delta scaled alpha/rank, Merge/Unmerge), generic
`Adapter` with `MarshalState`/`LoadState`, target matching by glob, plus IA3 and
prompt/prefix tuning prototypes with explicit limits. Missing per T6.7: injection
into a *complete model* (no target model exists to inject into), adapter
save/load round-trip against a real base model, and base-preservation parity
tests at model level. LoRA requires an explicit RNG (nil RNG is rejected) and
float32/float64 only.

### 1.8 `src/quantization` and examples

- Quantization kernels exist for INT8 (per-tensor/blockwise), INT4, NF4, FP4,
  double quantization, calibration, mixed precision, Optim8, and QLoRA helpers,
  with golden/fixture tests. **No model-level integration**: no quantized linear
  layer wired into `nn`/`transformer`, no quantized matmul on the compiler path,
  and no model-output quality measurements (T6.5 is entirely open).
- `cmd/examples` modes: inference, training, distributed (run by CI), plus
  `compiled` (compiler graph vs eager), `backend`, and `interop` examples.
  None of them loads a pretrained model, tokenizes text end-to-end, or generates
  text from a model. The `compiled` example is a 2x2 matmul MLP-shaped graph.

## 2. Architecture matrix

Status key: `supported` = runnable evidence exists for that cell;
`experimental` = metadata/mapping only; `partial` = primitive exists but not
integrated; `absent` = not implemented; `rejected` = validation refuses it.

| Architecture | Config | Tokenizer | Weight layout | DType (executable) | Attention | Construction | Forward parity | Generation | Training |
|---|---|---|---|---|---|---|---|---|---|
| llama | experimental (parse+plan) | loaders exist, not linked | safetensors read+shard load to StateDict; no HF key mapping | f32/f64 only in practice (declared f16/bf16 too) | MHA/GQA primitive; RoPE not wired into attention | absent (no stack/LM head) | block-level only | generic loop only; greedy/top-p broken | block autograd only |
| mistral | experimental (parse+plan) | loaders exist, not linked | same as llama | f32/f64 only in practice | same (sliding-window absent) | absent | block-level only | generic loop only | block autograd only |
| qwen2 | experimental (parse+plan) | loaders exist, not linked | same as llama | f32/f64 only in practice | same (QKV bias variants absent) | absent | block-level only | generic loop only | block autograd only |
| bert | planned (rejected) | loaders exist | safetensors generic | f32/f64 only | encoder primitive; learned positions absent | absent (encoder stack exists, no BERT assembly) | none | n/a | none |
| gpt2 | planned (rejected) | loaders exist | safetensors generic | f32/f64 only | decoder block primitive; learned positions absent | absent | none | generic loop only | none |

No architecture row today has a complete config → tokenizer → weights → forward →
generation path. The closest existing end-to-end flows are (a) block-level
nn/transformer tests with randomly initialized weights, and (b) artifact-level
interop tests (parse/load/bind-to-StateDict) that stop before model execution.

## 3. Claim audit (public docs vs evidence)

- `MODEL_INTEROP.md` / `KNOWN_LIMITATIONS.md`: HF rows, manifest, and Safetensors
  statements match the code (experimental/planned labels are honest). One
  correction needed at T6.8: the declared per-architecture `DTypes` include
  float16/bfloat16, but no executable model path accepts them.
- `CORE_CONTRACTS.md` generation section: describes greedy, temperature, top-k,
  top-p, repetition penalty and stop conditions as operative. **Greedy and top-p
  are defective (§1.5 defects 1-2)** — the doc overstates the code.
- `NEURAL_NETWORKS.md` / `CORE_CONTRACTS.md` nn sections match the module
  inventory. No public doc claims a complete LLM; `ARCHITECTURE.md` correctly
  keeps GGUF/quantized-ONNX/agent capabilities as not claimed.

## 4. Defect register (feed into owning slices)

| # | Defect | Evidence | Owning slice |
|---|---|---|---|
| D1 | Greedy decoding documented but unimplemented; temperature<=0 still samples | `generation/kv_cache.go:134` doc vs `:412-445` code | T6.2 |
| D2 | Top-p cutoff uses shadowed loop variable; always top-1 | `generation/kv_cache.go:489-495` | T6.2 |
| D3 | `Generate` panics on nil stop; no internal max-token bound; `Validate()` never called; nil `RNG`/empty vocab panic | `generation/kv_cache.go:242-325,434,530` | T6.2 |
| D4 | KV cache unbounded and layout contract undocumented; ownership transfer in `Set` undocumented | `generation/kv_cache.go:44-106` | T6.2 |
| D5 | RoPE module exists but is not applied by `MultiHeadAttention` | `transformer/embedding.go:119+`, absent in `attention.go` | T6.1/T6.2 |
| D6 | Declared HF dtypes include f16/bf16; executable modules are f32/f64 only | `interop/huggingface_arch.go:152` vs `transformer/contract.go:58-67` | T6.1/T6.8 |
| D7 | Silent dtype defaulting: invalid/unsupported dtype in transformer/peft constructors resolves to f64 instead of failing | `transformer/contract.go:62-67`, `peft/lora.go:45-48` | T6.1 |

## 5. Feedback to TASK_4 / TASK_5 (do not duplicate kernels)

- **No nn→compiler lowering exists.** TASK_5's compiler executes graphs built
  from its own IR (21 ops) or via `Capture` tracing of simple ops; `nn` modules
  execute on the autograd tape. A transformer forward therefore cannot run
  through `compiler.Session` today, and there is no compiled-vs-eager parity
  evidence for any block. T6.1 must choose: (a) a graph builder that lowers
  module forwards into compiler IR for the supported op subset, or (b) stay
  eager-only and document compiled execution as unsupported for models. Either
  decision is a TASK_6 design record; do not quietly build a second kernel stack.
- **Missing compiler ops for attention-shaped graphs** (if option (a) is chosen):
  scaled dot-product attention as compositions exists in principle (matmul,
  mul, softmax, matmul are in the compiler matrix), but RoPE application,
  embedding gather, and layernorm decomposition have no compiler ops. Feed these
  to a TASK_5 successor only if (a) is adopted; they are not needed for eager.
- **TASK_4 numeric surface is sufficient for the eager path** (autograd ops for
  attention/FFN/norm backward are tested at block level). No TASK_4 kernel gaps
  block T6.1/T6.2 on the eager path; quantized kernels for T6.5 already exist in
  `src/quantization` but lack model-level wiring and quality evidence.

## 6. Recommended order

1. **T6.1 first**, but scoped: architecture registry + decoder-only stack
   assembly with LM head and tied weights, RoPE integrated into attention,
   explicit dtype rejection instead of silent defaulting (D5/D6/D7), and a
   deterministic forward fixture for one declared family (llama-shaped, tiny).
2. **T6.2** generation correctness: fix D1-D4 (greedy, top-p, validation/nil
   guards, bounded KV cache contract) with parity tests cache vs no-cache.
3. **T6.4** loading: HF key mapping + binding into the T6.1 construction, driven
   by a tiny synthetic safetensors checkpoint (no Python export), then expand
   architectures one manifest row at a time.
4. **T6.3** tokenizer linkage: vocab-size validation against the plan, tokenizer
   identity in manifests, SentencePiece `.model` loader only if a declared model
   needs it, chat templates versioned with the model row.
5. **T6.5/T6.6/T6.7** only after a complete eager load-and-run path exists;
   quantization and multimodal claims stay internal until then.
6. **T6.8** publication: rewrite the public matrix from the T6.1-T6.4 evidence,
   including the D6 dtype correction.
