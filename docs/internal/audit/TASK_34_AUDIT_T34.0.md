# TASK_34 Audit — T34.0 Existing Training-Path Audit

> **Audit date:** 2026-12-11
> **Repository:** `adhitiad/gotorch`
> **Audited main commit:** `35538e308aaa375a42037005f2cf9816e40b8f29`
> **Stable package baseline:** `v0.2.7`
> **Selected CI model fixture:** tiny synthetic Llama checkpoint through the qualified TASK_32 builder path (§7.1)
> **Selected real-checkpoint tier:** pinned SmolLM2-135M-Instruct, env-gated only (§7.2)
> **Status:** T34.0 audit and fixture selection complete. No production code was changed in this stage;
> every finding below is a gap to close under T34.1–T34.5, not a claim that model-backed SFT works today.

## 1. Executive result

The repository has most of the parts a native SFT workflow needs: a tape-based trainer
(`src/training.SFTTrainer`), a transformer recipe with checkpoint/resume (`TransformerRecipe`),
bounded instruction data contracts (`src/data.InstructionSample`, `InstructionCollate`,
`ChatTemplate`, bounded `JSONLSource`), SGD/Adam/AdamW with serializable state, a versioned
atomic training checkpoint (v3), and a qualified checkpoint loader for one real Llama model
(TASK_32). The missing proof is integration, and the audit found three defects that make the
current SFT path incorrect or silently ineffective even before integration:

1. **The causal-LM loss is shifted the wrong way (G1).** `computeCrossEntropyLoss` scores the
   logit at the target token's own position instead of the previous position. An oracle with
   causally correct logits scores loss `5.6932` while identity (copy-current-token) logits score
   `0.000136` (§5). The loss-decrease evidence in TASK_7 therefore does not prove causal
   prediction.
2. **Gradient accumulation in `SFTTrainer` drops every micro-batch except the last (G2).** A
   fresh `nn.Context` is built per micro-batch, so the token-weighted rescale, clipping, and
   optimizer step at group end only see the last micro-batch's leaf variables. Executed oracle:
   swapping sample order changes the result by `0.0965` (max abs), and the result matches the
   "last micro-batch only" prediction to `1.19e-07` (§5). `OptimizerTrainer` already implements
   the correct group-context pattern; `SFTTrainer` does not reuse it.
3. **Several invalid inputs train nothing, silently (G3/G4).** Out-of-vocabulary targets,
   prompt-only truncation, NaN/Inf logits, and a collate loss-mask that can come out empty at a
   tokenizer boundary all complete with no error (or, for empty sample lists, a panic).

**Decision:** retain `SFTTrainer`, `TransformerRecipe`'s checkpoint/resume machinery, the data
contracts, and the TASK_32 loader. Fix the identified internals under T34.1–T34.3 and add the
missing loaded-model binding. Do not build a second trainer, DataLoader, or loader.

## 2. Source inventory

| Concern | Existing implementation | Observed boundary |
|---|---|---|
| SFT example CLI | `cmd/sft/main.go` | Manual MLP + hand-derived MSE gradient; one `nn.Context` reused for all epochs (stale parameter snapshots after the first step, §6 G9); no tokenizer, checkpoint, or causal LM. Public usage docs already state it is not `training.SFTTrainer`. |
| SFT trainer | `src/training/sft_trainer.go`, `sft_trainer_part2.go` | One sample per batch (`samples[batchIndex%len]`), no `paddingMask` in `SFTForwardFn`, float32 logits only, manual cross-entropy seed. `Packing` config field is declared and never read. No lifecycle-machine embedding (callbacks only). |
| Transformer recipe | `src/training/recipe_transformer.go`, `recipe_transformer_part2.go` | Trains a from-scratch float32 `DecoderOnlyModel` from `input_ids`/`target_ids` fields; full-state checkpoint/resume via v3. Cannot accept a pre-loaded model; `Evaluate` shares the shifted loss. |
| Generic trainer lifecycle | `src/training/lifecycle.go`, `loop.go`, `optimizer.go` (`OptimizerTrainer`) | Lifecycle machine embedded in `Trainer`, `TrainLoop`, `EvalLoop`, `OptimizerTrainer` only. `OptimizerTrainer` implements correct group accumulation (one fresh context per group, `optimizer.go:172-199`, partial-group flush). |
| Optimizers/schedulers | `src/optim` (`SGD`, `Adam`, schedules with `StatefulScheduler`) | Parameters without a gradient are skipped (`gradientValues` → `ErrNoGradient` → no-op), which is what makes frozen parameters safe today (§5 frozen oracle). State serialization is bit-exact per TASK_7 T7.2. |
| Loss functions | `src/nn/loss.go` `CrossEntropyLoss`; manual loss in `sft_trainer_part2.go:176-249` | `nn.CrossEntropyLoss` is rank-2 classification `[batch, classes]` only — no sequence, ignore-index, or shift semantics. SFT uses a manual softmax gradient seeded at the logits variable via `Tape.BackwardWithGradient`. |
| Autograd | `src/autograd` (`Tape.BackwardWithGradient`, `ZeroGrad`) | Gradients are keyed by graph node id (`backward.go:61-172`), i.e. by `Variable` identity. Repeated backward accumulates per node; `ZeroGrad` nils gradient tensors but nodes are never pruned (`tape.go:106,209` append-only; no prune/reset API). Custom `nn.*` ops carry Backward rules only (TASK_27/T27.4 matrix); sufficient for a training step, no JVP/higher-order needed. |
| NN context/parameters | `src/nn/context.go`, `contract.go` | One cached leaf `Variable` per `Parameter` per `Context` (`context.go:125-144`); a context reused across optimizer steps reads stale snapshots. `Parameter.Value()` is borrowed; `SetRequiresGrad(false)` freezes. |
| Instruction data | `src/data/schema.go` (`InstructionSample`), `jsonl_source.go` | `SampleText()` is a fixed unversioned Indonesian format (`Instruksi:/Masukan:/Balasan:`), explicitly leaving template mapping to the consumer. `JSONLSource` is bounded (1 MiB/line, field/node/depth caps) and reusable for the fixture file. |
| SFT collate | `src/data/sft_collate.go` (`InstructionCollate`) | Encodes `SampleText()` whole, truncates, then reconstructs the loss mask by reverse-matching separately encoded output tokens (§6 G4). Emits `input_ids`/`loss_mask` — a different field contract than `CollectSFTSamples` consumes (`target_ids`), so the two halves do not connect today. |
| Chat template | `src/data/chat_template.go` | Versioned templates (`chatml/1`, `llama3/1`) with explicit `Version`. Not referenced by the collate, the trainer, or any checkpoint today. |
| Tokenizer | `src/data/tokenizer_hf_pipeline.go` (`HuggingFaceByteLevelTokenizer`) | Pinned ByteLevel+Digits pipeline subset with exact parity for SmolLM2 (TASK_32). `Encode` inserts no BOS (pinned `post_processor` is null); special tokens come from added-token splitting. Symbols missing from vocab without UNK are dropped (`lookupSymbol`). |
| Decoder model | `src/transformer` (`DecoderOnlyModel.Forward(ctx, tokens, paddingMask)`) | Batched `[batch, time]` forward with `[batch*keyLen]` padding mask (1=real, 0=pad); batched-vs-single equivalence proven in `padding_batch_test.go`. Tied LM head shares the embedding `*nn.Parameter` and appears once in `Parameters()`/StateDict (`lm_head.go:14-27`); a packed (forward-only) projector is possible only via GGUF-style replacement and must be rejected for training. |
| Checkpoint loading | `src/interop/hf_checkpoint_executable.go` (`LoadExecutableHuggingFaceCheckpoint`) | Returns `{Model *transformer.DecoderOnlyModel, Tokenizer, Report, Resolution, Summary}`; requires the parity-proven ByteLevel tokenizer type, validates vocab/specials/dims, publishes nothing on failure. Target dtype defaults to Float32, Float64 supported (`model_build_part2.go:70-75`). Tiny synthetic precedent: vocab 260, hidden 8, 2 layers, 5352 params untied / 3272 tied (`hf_checkpoint_executable_test.go`). |
| Training checkpoint | `src/training/checkpoint*.go` (v3), `restore_all.go`, `resume.go` | Model StateDict + optimizer + scheduler + sampler bytes + RNG seed/draw count + progress + SHA-256 trailer; atomic save; validate-before-mutate with rollback in `RestoreAll`. Metadata string map exists (`WithMetadata`) but no recipe writes tokenizer/template/dataset identity, and accumulation/tape-gradient state is not recorded. |

## 3. Existing test path traced

- `TestSFTTrainBasic` (`sft_trainer_test.go:116-180`) uses a fake forward returning a detached
  constant leaf `[1,1,1]`. Backward seeds that leaf; no parameter gradient exists; the optimizer
  skips every parameter; the test asserts only epoch completion. It proves loop plumbing, not
  gradient flow.
- `TestTransformerRecipeLossDecreasesAndEvaluationDeterministic` (`recipe_transformer_test.go:88-120`)
  trains a from-scratch model where each sample is `input_ids = seq[:3]`, `target_ids = seq[3:]`
  (length 1). Under the current loss the scored logit is at the target's own position, whose
  embedding input is the target token itself — an identity shortcut. Loss decrease here cannot be
  mapped onto causal next-token correctness (G1).
- `TestTransformerRecipeSaveResumeEquivalence` (same file:122-178) proves v3 resume equivalence
  (≤1e-6, float32) for the scratch recipe, including sampler/scheduler/RNG restoration. It does
  not cover tokenizer/template/dataset identity or mid-accumulation checkpoints (G7).
- `TestInstructionCollate` (`src/data/collate_test.go:120-173`) asserts field presence, lengths,
  and the max-length bound only — never which positions the mask marks. The boundary failure in
  G4 is therefore invisible to the suite.
- `TestChatTemplates` (`src/data/tokenizer_t63_test_part2_test.go:9`) covers rendering/registry
  only; no encoding or masking contract.

## 4. TASK_7 acceptance evidence mapped to model-backed SFT

| TASK_7 item | Evidence (test names) | Maps to TASK_34? | Boundary |
|---|---|---|---|
| Trainer lifecycle (T7.1) | `TestCanTransitionTable`, `TestTrainerLifecycle*`, `TestOptimizerTrainerLifecycle` | Partially | Machine exists but is not embedded in `SFTTrainer`/`TransformerRecipe` (recorded T7.1 boundary). T34.3 decides embed-or-document. |
| Optimizer math/state (T7.2) | `TestSGDFixturesAnalytical`, `TestAdamFixturesAnalytical`, `TestOptimizerResumeMatchesUninterrupted` | Yes | SGD/Adam/AdamW updates and bit-exact state resume are reusable as-is for the selected workflow. |
| Clipping/finite gradients (T7.2) | `TestGradientClipperRejectsNonFinite`, `TestScaleGradientsAndFiniteCheck` | Yes, with ordering caveat | Primitives are sound; `SFTTrainer` only invokes the clipper at group end on the last micro-batch context (G2), and never finite-checks the loss itself (G3). |
| Accumulation exactness (T7.2) | `TestOptimizerTrainerAccumulationMeanGradient`, `TestOptimizerTrainerAccumulationPartialGroup` | **No for SFTTrainer** | Proofs cover `OptimizerTrainer`'s group-context design only. The SFT accumulation oracle (§5) shows the opposite behavior in `SFTTrainer`. |
| Recipes deterministic + decreasing (T7.3) | `TestTransformerRecipeLossDecreasesAndEvaluationDeterministic`, `TestMLPRecipeDeterministicAndDecreasing` | Weakened | Determinism/resume parts map; the transformer loss-decrease part is compromised by G1 and does not involve a loaded checkpoint or real tokenizer. |
| Checkpoint/resume (T7.4) | `TestCheckpointV3ChecksumRejectsCorruption`, `TestRestoreAllRollbackOnMismatch`, `TestResumeEquivalenceUninterrupted` (≤1e-12), `TestLoadStateDictValidationIsAtomic` | Yes, with additions | v3 format, atomicity, rollback, RNG/scheduler/sampler exactness carry over. Tokenizer/template/dataset identity and accumulation-boundary policy are new (G7). |
| Evaluation determinism (T7.3) | `TestEvalLoopLifecycleDeterministic`, recipe `Evaluate` tests | Partially | Streaming evaluator is reusable; recipe `Evaluate` shares the shifted SFT loss (G1) and must be re-proven after the fix. |
| DPO/PPO/reward correctness (T7.8) | `TestDPOLossFiniteDifference`, `TestPPOGradFiniteDifference`, reward held-out tests | Out of scope | Separate gated capabilities. Note: DPO/PPO trainers share the per-step-context accumulation pattern flagged in G2; fixing them is a TASK_7 follow-up, not TASK_34 scope. |

## 5. Executed oracle evidence (T34.0)

Baseline before oracles (2026-12-11, `go1.27.4 windows/amd64`, this commit):
`go test ./src/training ./src/data ./src/nn ./src/optim ./src/transformer ./src/interop -count=1` — all PASS.

Temporary oracle tests were added, executed, and removed after recording; constructions below are
exact so each result is reproducible. Permanent regression tests are a T34.1/T34.2 deliverable.

| # | Oracle construction | Observed result | Interpretation |
|---|---|---|---|
| O1 | `computeCrossEntropyLoss`, dims `[1,4,4]`, prompt len 2, targets `[1,2]`. Causally correct logits: position 1 one-hot target0, position 2 one-hot target1 (logit 10). Identity logits: position 2 one-hot target0, position 3 one-hot target1. | Causal loss `5.693215283960011`; identity loss `0.00013626550167832833`; both 2 tokens, no error | **G1 confirmed.** Scoring is unshifted/self-consuming. |
| O2 | Same loss, single target `99` with vocab 4. | loss `0`, tokens `0`, gradient non-nil (all zero), err `nil` | **G3 confirmed.** Invalid target silently skipped. |
| O3 | Loss with NaN logit and with +Inf logit, valid target. | loss `NaN`, tokens `1`, err `nil` (both cases) | **G3 confirmed.** Non-finite logits are never rejected. |
| O4 | `SFTTrainer.Train` with `nil` samples, `numBatches=1`, fake forward (panic recovered in test). | `runtime error: integer divide by zero` at `samples[batchIndex%len(samples)]` | **G3 confirmed.** Panic on ordinary invalid input. |
| O5 | `SFTTrainer`, `MaxSeqLength=2`, sample input `[1,2,3]` targets `[4,5]`; forward records input length. | Forward saw length 2; train result `FinalLoss=0`, err `nil`, epoch reported complete | **G3 confirmed.** Truncation silently yields a prompt-only, zero-loss step. |
| O6 | Tiny `DecoderOnlyModel` (vocab 8, hidden 16, 1 layer, seed 7), SGD lr 0.03. Samples s1=`[1,2,3]→[4]`, s2=`[3,2,1]→[5]`. Runs: `[s1,s2]` accum=2, `[s2,s1]` accum=2, `[s2]` accum=1. | max\|AB−BA\| = `0.09650439023971558`; AB vs prediction `init − 0.5·(init − single2)` max diff = `1.1920928955078125e-07` | **G2 confirmed.** Step uses only the last micro-batch, scaled by its token share. Order invariance required by token weighting is violated. |
| O7 | Same tiny model, embedding parameter frozen via `SetRequiresGrad(false)`, one SGD step, accum=1. | Embedding (`lm.embedding.weight`) bit-unchanged; all 11 other parameters changed; err `nil` | Frozen parameters are safe **today** through the optimizer no-gradient skip. Must be re-proven for Adam and with clipping/accumulation under T34.3. |
| O8 | `InstructionCollate` over the data package's synthetic ByteLevel tokenizer (merges `Ġ t`, `Ġ a`, `a t`); sample instruction `x`, output `at`. | `Encode("at") = [258]`; full text ends `[..., 257, 116]`; collate `loss_mask` all false (23 positions) | **G4 confirmed.** Boundary merge makes the separately-encoded output unfindable; output would not be trained at all, silently. |

Not performed in T34.0: race tests (no production code changed; Windows host race linking is a
known local limitation recorded in TASK_27), cross-platform builds, real SmolLM2 training (no
pinned fixture available in this environment; env-gated under §7.2), and any T34.1+ implementation.

## 6. Material gaps

### G1 (critical) — Unshifted causal loss

`computeCrossEntropyLoss` (`sft_trainer_part2.go:190-207`) computes
`tIdx = s − promptLen` and scores `logits[s]` against `targetIDs[tIdx]`, i.e. the token at
position `s` itself. There is no shift anywhere in `src/training`. Consequences: the first target
is never predicted from prompt context; the model is rewarded for copying its current input token;
`TransformerRecipe.Evaluate` shares the defect. Fix under T34.2: score `logits[s−1]` for target
position `s`, with finite-difference proof through a real decoder block. The `nn.CrossEntropyLoss`
rank-2 op cannot express sequence+ignore+shift semantics, so the fix stays in the manual seeded
loss (or promotes a sequence-aware op to `nn` — T34.2 design decision; manual fix is smaller).

### G2 (critical) — Accumulation sees only the last micro-batch

`trainStep` builds a fresh `nn.Context` per micro-batch (`sft_trainer_part2.go:24-28`) and
overwrites `t.ctx`. Gradients live on per-context leaf variables (§2), so at group end
`ScaleGradients`/`Clip`/`optimizer.Step` (`:133-150`) read only the last micro-batch's gradients,
rescaled by `1/accumTokens`. Oracle O6 proves this exactly. `OptimizerTrainer` already solves it
with one fresh context per group plus `ZeroGrad` at group start and a partial-group flush
(`optimizer.go:172-199,203-207`); `SFTTrainer` also never flushes a trailing partial group at
`Train` end, and its accumulators carry silently across epochs. Fix pattern under T34.3: adopt
the group-context pattern in `SFTTrainer` (fresh context per group, not per micro-batch), keep
the token-weighted seed scaling, flush partial groups at epoch/train end.

### G3 (high) — Silent no-op training and panic paths in `SFTTrainer`

Invalid target ids, out-of-range positions, and short logit buffers `continue` silently
(`sft_trainer_part2.go:200-212`); `totalMask=0` returns loss 0 with a zero gradient and no error
(O2). NaN/Inf logits produce NaN loss/gradients with no rejection (O3). Truncation slices the
sequence without checking that any target survives (O5). Empty `samples` panics (O4). The
`Packing` field is dead configuration. On the success path the input tensor created at
`:52-67` is never closed (and the recipe's forward closure creates a second variable from the
same tensor), so ownership of the borrowed input tensor is undocumented and leaked. A forward
function returning logits disconnected from the parameters is also accepted silently (the
existing `TestSFTTrainBasic` fixture does exactly this): the trainer must assert gradients
actually reached the selected parameters.

### G4 (high) — Collate loss-mask reconstruction is unsound at boundaries

`buildLossMask` (`sft_collate.go:135-159`) re-encodes the output alone and reverse-matches those
ids in the full encoding. Oracle O8 shows a ByteLevel merge across the prompt/output boundary
makes the mask empty. Truncation compounds it: the mask is built over truncated ids while
indexing the untruncated encoding's special-token mask (`:91-95,137-149`). Fix under T34.1:
build the boundary from tokenization itself — encode rendered prompt (through the assistant
prefix) and the full rendered text, require the prompt ids to be a prefix of the full ids, and
reject otherwise; completion ids are the remaining suffix (including the template EOS). No
reverse matching, no silent empty masks: an empty completion is an error.

### G5 (high) — Data-path halves do not connect; no template in the loop

`InstructionCollate` emits `input_ids`/`loss_mask`; `CollectSFTSamples` requires
`input_ids`/`target_ids` (`recipe_part2.go:17-63`). `ChatTemplate` is used by neither. The
collate's rendering is the unversioned `SampleText()` format. T34.1 must define one schema +
template version end to end (record → rendered prompt/completion → ids/labels/mask → batch) and
make collate and trainer consume the same fields. `SFTForwardFn` also has no padding-mask
parameter, while `DecoderOnlyModel.Forward` already supports batched padded forward; either the
forward signature grows a mask (additive new type preferred over silently breaking the existing
one) or the binding keeps batch=1 and proves padding semantics at loss level separately.

### G6 (high) — No binding from a TASK_32-loaded model to training

`TransformerRecipe` only constructs from scratch (`recipe_transformer.go:50-99`) and hard-gates
float32. `LoadedCheckpointModel` (model + tokenizer + summary) has no training entry point.
The loss reads logits as float32 only (`sft_trainer_part2.go:83`), so a Float64-target loaded
model would fail late; the selected workflow (§7) pins Float32 target and the binding must
reject other dtypes at construction. Ownership must be explicit in the new binding: the loaded
model is caller-owned (borrowed) unless the constructor documents transfer; `TransformerRecipe`
closes a model it created, and the new binding must not double-close a caller's model. A packed
forward-only LM head (GGUF path) must be rejected for training — gradients cannot reach its
input (TASK_27 matrix).

### G7 (medium) — Checkpoint lacks SFT identity and an accumulation boundary policy

V3 records model/optimizer/scheduler/sampler/RNG/progress but no tokenizer revision, template
version, dataset digest, model summary/revision, or training config (struct at
`checkpoint.go:49-88`; recipe `saveCheckpoint` writes no metadata). `RestoreAll` validates state
components but cannot detect “wrong tokenizer/template/model” before mutating. Tape gradients and
accumulation counters are not (and should not be) serialized; equivalence therefore requires
checkpointing only at optimizer-step boundaries after a group flush. T34.4: write identity via the
existing `WithMetadata` map (no format bump unless validation shows otherwise), verify it in a
preflight phase before `RestoreAll`, and document the boundary policy.

### G8 (medium) — Step-level memory growth

Tape nodes are append-only; `ZeroGrad` does not release node values, and a long-lived recipe
tape grows with every step. The manual loss also allocates a full `[batch,seq,vocab]` gradient
buffer plus a per-position `exps` slice (`sft_trainer_part2.go:220-238`). T34.3 must record
step-level allocations/`NodeCount` and choose a mitigation (fresh tape per optimizer step in the
binding, measured; or an autograd pruning API as a separately reviewed change). No claim is made
for long SmolLM2 runs until this is measured.

### G9 (medium) — Lifecycle, example, and public-doc alignment

`SFTTrainer`/`TransformerRecipe` have callbacks but no lifecycle state machine exposure
(T7.1 deferred this). `cmd/sft` reuses one `nn.Context` across all epochs — the stale-snapshot
pattern `context.go:123-144` warns about — and hand-computes an MSE gradient, so it demonstrates
neither the trainer nor causal LM training. Public docs currently overstate the present state
(e.g. `CORE_CONTRACTS.md`: “only target tokens contribute to loss” for `SFTTrainer`, which is
true of masking intent but not of the shifted scoring in G1). T34.5 aligns `cmd/sft` (or relabels
it), `cmd/examples`, usage pages, and the support matrix with the qualified boundary; no public
doc is edited in T34.0 because the corrections land with the T34.2 fix.

## 7. Selected model, configuration, and fixture

### 7.1 CI tier (always-run): tiny Llama through the TASK_32 builder

| Field | Selection |
|---|---|
| Path | `LoadExecutableHuggingFaceCheckpoint` (same code as the pinned SmolLM2 qualification; weights/tokenizer generated deterministically in-test, no redistributed binary) |
| Architecture | llama / `LlamaForCausalLM`, tied word embeddings (matches SmolLM2; exercises shared embedding+head gradient) |
| Vocabulary | 260: 256 byte-alphabet tokens + `<\|im_start\|>`=256, `<\|im_end\|>`=257, `<\|endoftext\|>`=258, `Ġa`=259 (precedent `hf_checkpoint_executable_test.go`) |
| Dimensions | hidden 8, intermediate 16, layers 2, query heads 2, KV heads 1, head dim 4, RoPE theta 10000 |
| Max positions | 128 (rendered fixture prompts are byte-level, roughly one token per character; T34.1 verifies actual per-record token counts and freezes the bound) |
| Target dtype | Float32 (builder default; matches the float32 loss path — T34.2 pins this explicitly) |
| Special ids | BOS `[256]`, EOS `[257]`, PAD `[257]` per plan precedent; loader validates all are tokenizer specials |
| Parameters | 3272 unique (tied), 20 tensors — per executable-test precedent |
| Weights | Deterministic in-test formula with bounded magnitudes (exact formula frozen in T34.2; the `start+i*0.01` precedent reaches ~20 and is too hot for training logits) |

Placement note: the binding lives in `src/training` without importing `src/interop` (it accepts
`*transformer.DecoderOnlyModel` + `data.Tokenizer`); the CI integration test lives in
`src/training` test files, which may import `interop` test-side (no cycle: `interop` does not
import `training`) and reuse the exported `WriteSafetensorsFile`. No duplicate loader.

### 7.2 Qualification tier (env-gated): pinned SmolLM2-135M-Instruct

Revision `83212e1e2b3cfd6958f3707877bb878945dea8ee`, `model.safetensors` SHA-256
`5af571cb…ab8c`, tokenizer digests as pinned in `hf_checkpoint_qual_test.go`; gated on the same
env vars (`GOTORCH_SMOLLM2_CHECKPOINT_DIR`, `GOTORCH_SMOLLM2_TOKENIZER_JSON`) and skipped in CI
without the fixture. Training qualification is bounded to a few optimizer steps over ≤2 fixture
records at Float32 target with the TASK_32 memory-budget options — it proves the loaded real
model trains, not throughput. Full fine-tuning of 135M parameters is explicitly not required or
claimed.

### 7.3 Starting training configuration (frozen by evidence in T34.2/T34.5, not asserted now)

Optimizer Adam (state-serializable), constant scheduler (stateful), lr `0.01`, gradient clip
norm `1.0`, accumulation 1 for the base fixture with a dedicated accum=2 equivalence test after
the G2 fix, batching per the G5 decision (batch=1 is acceptable only if padded-batch loss/attention
semantics are proven separately). Overfit epoch count for T34.5 is set from measured loss curves
in T34.2 development and recorded there; the audit does not claim a number today.

Default trainable set: all parameters once (tied embedding counted once, as in `Parameters()`).
Frozen-parameter tests freeze a named subset (e.g. layer 0 via `SetRequiresGrad(false)` or
`peft` targeting helpers) and assert bit-unchanged values; note that in the tied CI model,
freezing `embedding.weight` also freezes the LM head — tests must not freeze it casually.

### 7.4 Instruction fixture (tiny, original, redistributable)

File: `src/training/testdata/t34_instruction_fixture.jsonl` — 6 records, authored for this
repository (no external dataset, no license encumbrance), ASCII-only so the 260-token byte-level
CI tokenizer covers them.

- Schema per record: `{"instruction": string, "input": string, "output": string}` — exactly the
  existing `InstructionSample`/`ValidateSchema` fields (`input` may be empty).
- SHA-256: `1c67d8757b7eaa2ebf2c9ab67b91692211e48ec8fa8786882f4acbba6d4f2272` (6 lines; each line
  JSON-parsed during the audit).
- Template selection: **`chatml/1`** rendered as user message from `instruction` (plus `input`
  when non-empty — exact rendering frozen in T34.1) and assistant message from `output`. Rationale:
  the CI tokenizer defines `<|im_start|>`/`<|im_end|>` specials and the TASK_32 loader already
  validates plan BOS/EOS/PAD specials for the real tier; `llama3/1`'s `<|begin_of_text|>` is not
  a special in the CI tokenizer and would byte-encode literally. The binding must verify every
  template special exists in the supplied tokenizer and reject mismatches (T34.1).
- EOS policy (for T34.1 to freeze): the assistant suffix `<|im_end|>` is part of the completion
  and is trained; no extra BOS is prepended (`Encode` adds none; the leading `<|im_start|>` is
  the sequence start and is masked).
- Overfit subset for T34.5: the first two records (shortest), repeated for the recorded epoch
  count; loss-decrease on this fixture is a memorization proof only, never a quality claim.

## 8. Reuse decisions and no-duplicate rules

1. Fix `SFTTrainer` internals (shift, accumulation group-context pattern copied from
   `OptimizerTrainer`, input validation, ownership closes, flush semantics). No new trainer.
2. Keep data loading on `data.DataLoader` + bounded `JSONLSource`; make collate and trainer
   share one field contract (G5) instead of adding a parallel batch type.
3. Extend `InstructionCollate` (or add a template-aware collate beside it) with the
   prefix-property mask construction (G4); delete reverse matching, do not keep both paths.
4. Add the loaded-model binding as a new constructor on the existing recipe/trainer surface
   accepting `*transformer.DecoderOnlyModel` + `data.Tokenizer` (+ identity strings); do not
   import `src/interop` into production `training` code and do not add a second checkpoint loader.
5. Reuse checkpoint v3 + `WithMetadata` + `RestoreAll` preflight for identity (G7); bump the
   format only if metadata validation proves insufficient, with migration per `checkpoint.go`
   versioning rules.
6. Reuse `optim` SGD/Adam + `StatefulScheduler`, `GradientClipper` finite-first ordering, and
   `peft` freeze/targeting helpers for parameter selection in tests/binding options.
7. Keep the manual seeded cross-entropy gradient (sequence semantics exceed
   `nn.CrossEntropyLoss` today) *only* with the G1 shift fix and finite-difference proof through
   a real decoder; promoting a sequence-aware `nn` op is a T34.2 alternative to be decided there.
8. DPO/PPO accumulation contexts (same pattern as G2) are flagged for TASK_7 follow-up and are
   not silently fixed or claimed here.

## 9. Verification record for T34.0

- **Performed:** full source reads of `cmd/sft`, `src/training` SFT/recipe/checkpoint/optimizer/
  clipper/lifecycle surfaces, `src/data` schema/collate/template/tokenizer/JSONL/sampler,
  `src/nn` context/loss/ops contracts, `src/optim` contract/schedulers, `src/autograd`
  backward/tape lifecycle, `src/transformer` model/config/padding/tied-head, and
  `src/interop` executable/checkpoint loading; TASK_7/TASK_27/TASK_32 evidence cross-read.
- **Performed:** baseline `go test` for `training`, `data`, `nn`, `optim`, `transformer`,
  `interop` — PASS (`go1.27.4 windows/amd64`, commit `35538e3…`).
- **Performed:** oracle executions O1–O8 with exact numbers in §5 (temporary tests, removed after
  recording; constructions fully specified for reproduction).
- **Performed:** fixture validation — 6 records JSON-parsed, fields match
  `InstructionSample`; SHA-256 recorded in §7.4.
- **Not performed:** race tests, cross-platform builds/CI, real SmolLM2 training steps,
  benchmarks. No production code changed, so no new race surface was introduced; T34.2+
  implementation stages owe the full local checks plus native CI per their checklists.
- **Conclusion:** T34.0 is complete as an audit + selection checkpoint. T34.1 (data/template) is
  next; G1/G2 fixes land in T34.2/T34.3 with permanent regression tests derived from §5.
