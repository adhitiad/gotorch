# TASK_33 Audit — T33.0 Compiler Capability and Dependency Audit

> **Audit date:** 2026-12-10
> **Repository:** `adhitiad/gotorch`
> **Audited HEAD:** `ba4eaf9b310eadc21d315365706620116d0798c6` (branch `main`)
> **Dependencies:** TASK_29 complete, TASK_30 complete, TASK_32 complete (including native CI green on `066ef30`)
> **Status:** T33.0 audit complete. This report inventories capabilities and records decoder gaps; it implements no lowering and claims no decoder compilation support.

## 1. Executive result

The TASK_29 lowering contract in `src/nncompile` is reusable as-is for decoder work: typed IR with atomic inference commit, explicit parameter ownership modes, validate-before-execution runtime, observable eager fallback, and one lowered transformer block fixture. The decoder-specific gaps are exactly five: **token embedding lookup, RoPE, GQA/MQA head expansion, a causal decoder block composition, and the LM head**, plus the cross-cutting conflict between static-shape graph specialization and incremental KV decode.

Three findings shape every later subtask:

1. **Seeded parameters are mandatory for a full model.** `ConstantParameter` snapshots values into the graph constant table (`[]float64`); for SmolLM2's 134,515,008 parameters that is roughly 1.1 GB of graph constants before any execution materialization. Only `ParameterInput` seeded mode (borrow the current parameter tensor per run) is viable at model scale.
2. **Compiled execution measured slower than eager on every TASK_29 benchmark size** (1.24×–4.1×, reference backends, no BLAS tag). T33.5's "benefit or explicitly not faster" gate is a real risk, not a formality; T33.1 must name the workload class where dispatch overhead can amortize or accept a functional-only outcome in advance.
3. **RoPE and GQA may be composable from existing IR ops** (reshape/transpose/mul/add for rotate-half; reshape + broadcast-multiply for head repetition) — these are hypotheses to prove with parity fixtures in T33.2, not established facts. Token embedding has no composition path: there is no gather operation in the IR and no int64→float one-hot construction either.

## 2. Compiler inventory (verified at HEAD)

### 2.1 IR operations and validation

Core ops (`src/compiler/graph.go:73-95`, schemas in `op_registry.go`): placeholder, constant, add, sub, mul, div, matmul, relu, sigmoid, tanh, exp, log, sqrt, output, sum, mean, sum_axes, mean_axes, transpose, reshape, conv2d, softmax (22), plus seven fused ops registered as schemas (`fused_add_relu`, `fused_add_sigmoid`, `fused_add_add`, `fused_mul_add`, `fused_mul_mul`, `fused_matmul_relu`, `fused_elementwise_chain`) — **29 registered schemas** total. Every schema carries shape/dtype inference and validation hooks plus a determinism declaration; `RegisteredOps()` is the machine-checked list behind the COMPILER.md matrix.

Validation is tiered: structural `Validate()` (DAG, single producer, no duplicate outputs, output-node invariants, negative dims, numel overflow), arity/semantics validation (known-op arity, declared attribute types, dtype/shape contracts, complete metadata required), and pure per-node inference with right-aligned broadcast and overflow checks. `AssignInferredOutputs` commits inferred metadata atomically; `LowerGraph` = inference assignment + execution-plan creation. Plan kernel selection is coverage-driven and reference-first by default (per TASK_29 evidence: SIMD claims only documented coverage at ≥32 output elements, BLAS only rank-2 contiguous float32/float64 at M·N·K ≥ 32768).

### 2.2 Passes and fusion

Default pass order (`src/compiler/pass_defaults.go`): shape_propagation → constant_fold → common_subexpression_elimination → dead_code_elimination → layout_propagation → fusion, with fixpoint bounds, per-pass validation, and snapshot/restore atomicity. The T29.2 audit correction stands: CSE must skip constant/placeholder leaves (their identity is their value/input, not their empty input list). Seven built-in fusion patterns (`fusion_patterns.go:223-232`) are gated by `fusion_legality.go` shape/side-effect/mutation rules; custom patterns register through `FusionPatternRegistry`.

### 2.3 Runtime executors and fallback semantics

- `Session.Compile` computes the `MemoryPlan` (live-range slots, alias constraints, optional budget) and surfaces `PeakBytes` in run metrics, but executors currently allocate a fresh tensor per step and do **not** consume slot reuse — evaluated in TASK_29, deliberately not rewired.
- `CPUExecutor` validates plan metadata before any kernel runs; `RunCPU` and `Session.Run` return nil outputs on any run error, close produced tensors, and leave caller inputs alive and unmutated. The parallel engine has its own cancellation atomicity pin (T29.4 follow-up). `RunEager` closes exactly the tensors it created (seeded constants and intermediates), never caller inputs.
- Fallback is a **per-run flag**, not a counter: `RunCPUWithEagerFallback` reports `fellBack=true` only when backend lowering fails with `ErrUnsupportedOperation`/`ErrUnsupportedBackend` and eager was attempted (including when eager then also fails, with both errors wrapped); unknown-op graphs report `fellBack=false` with nil outputs. `ExecutionMetrics`/`SessionProfile` (`session_metrics.go`) contain steps, dispatches, times, workspace/peak/allocation bytes, plans compiled, cache hits, failed runs — **no cumulative fallback counter exists**. If T33.4 needs aggregated fallback reporting, that is new API to design, not an existing field to read.

### 2.4 Inherited constraints

Static shapes only (negative/dynamic dims rejected, reshape `-1` rejected, shapes fixed at lowering; a differently-shaped input fails validation rather than re-specializing); contiguous layout only (no layout-conversion node); no implicit dtype promotion; compiled CPU execution covers floats (integer/complex graphs can pass inference yet fail backend lowering); graph constants materialize only float32/float64; values have exactly one producer; parameters/mutable marks survive clone/serialization. Compiler graphs are forward-inference only — there is no backward/training graph concept, and `nn` gradients flow exclusively through Tape rules.

## 3. nncompile lowering inventory

`SupportedOps()` (`builder.go:851`) plus the method surface of `Builder`/`transformer.go` give the exact compiled subset today:

| Area | Compiled today | Evidence |
|---|---|---|
| Linear (transpose+matmul[+bias]), Conv2D, BiasAdd | ✓ | `builder.go` Linear/Conv2D; parity suites T29.1/T29.2 |
| Activations relu/sigmoid/tanh direct; silu and gelu_tanh composed | ✓ | exact erf GELU rejected explicitly |
| Dropout | eval or p=0 identity only | training p>0 rejected (static graph cannot draw fresh masks) |
| LayerNorm / RMSNorm | ✓ composed (mean_axes/sub/mul/sqrt/div) | T29.3 parity incl. float32 |
| MHA (plain, causal/padding masks) | ✓ | T29.3 parity incl. cross-length shapes |
| FeedForward (gelu_tanh), SwiGLU | ✓ | T29.3 parity |
| LearnedPositionEmbedding | ✓ (sliced table constant + add, static length) | T29.3 parity |
| EncoderBlock (one selected block) | ✓ whole-block fixture | T29.3 end-to-end fixture, float64 and float32 |

Parameter ownership has exactly two modes and they never mix in one graph: `ConstantParameter` (defensive snapshot at lowering; later eager updates invisible, pinned by test) and `ParameterInput` + `SeedParameterInputs` (marked parameter values borrowing the current tensor per execution; updates between runs observed without re-lowering). Lowering-time rejections recorded by test include non-float32/float64 dtypes, dynamic/negative shapes, non-rank-2 Linear inputs, and unsupported activation variants. The builder is fail-fast: a rejected lowering records an error and produces no graph — there is no per-op silent eager fallback inside `nncompile`; fallback exists only at the `compiler.RunCPUWithEagerFallback` API level.

## 4. Selected architecture eager path (verified before any compiler rule)

Selected architecture: the TASK_32 target — `llama` / `LlamaForCausalLM` (SmolLM2-135M-Instruct: vocab 49,152; hidden 576; intermediate 1,536; 30 layers; 9 query heads / 3 KV heads; head dim 64; RoPE θ=100,000; RMSNorm ε=1e-5; SwiGLU; tied embeddings). The generic descriptor defaults (RMSNorm, SwiGLU, RoPE, LM head) match this family.

Eager trace (`src/transformer`): `DecoderOnlyModel.Forward` (`model.go:154`) = token embedding → position (nil for RoPE descriptors) → per-layer `CausalDecoderBlock.Forward` (`stack.go:156`) → final norm → LM head. The causal block is **pre-norm**: Norm1 → causal attention → residual → Norm2 → feed-forward → residual (`stack.go:164-205`). This order differs from `EncoderBlock` (attention → residual → Norm1 → FFN → residual → Norm2), whose lowering must therefore not be copied structurally into a causal block.

Attention internals that lowering must reproduce: per-head reshape/transpose projections; RoPE applied via `nn.RoPE` with the **half-split rotate_half convention** — coordinate `i` paired with `i+dim/2` (`nn/attention_ops.go:63-102`, explicitly documented as the HF llama/mistral/qwen2 convention, adjacent pairing intentionally unused); GQA handled inside the `nn.Attention` compute kernel (grouping order is a parity obligation for any lowering expansion); additive causal/padding mask; softmax over the last axis. `ForwardWithKV` (TASK_30) reuses the same core with `startPos` offsets: it rejects padding masks, requires self-attention with a single shared input, validates cached shapes/dtype against batch/heads/length/head-dim, concatenates cached K/V along the sequence axis, and commits next state only on full success.

Verification performed for this audit at HEAD `ba4eaf9`: `go test ./src/compiler/ ./src/nncompile/ ./src/transformer/ -count=1` PASS, and the env-gated `TestSmolLM2PinnedCheckpointQualification` PASS against the pinned snapshot (strict binding, sampled parameter values vs an independent safetensors parse, deterministic forward, greedy continuation matching the PyTorch reference). Earlier records stand behind these: TASK_30's GGUF incremental-vs-full parity suites and TASK_32's real-checkpoint forward/logit comparison. The eager path is a trustworthy correctness reference; no new eager evidence is required by T33.0.

## 5. Decoder gap matrix (exact lowerability classification)

| Component | Eager today | nncompile today | Classification |
|---|---|---|---|
| Token embedding gather (int64 ids) | `TokenEmbedding.Forward` | **Unsupported** — no builder method; no gather IR op (noted at `transformer.go:359-363`) | Needs new IR gather op (full pipeline per §6) or an explicit runtime-managed-input contract decision in T33.1 |
| RoPE application | `RotaryEmbedding.forwardWithOffset` → `nn.RoPE` rotate_half | **Unsupported** — MHA lowering rejects `Rotary != nil` (`transformer.go:195-197`) | Hypothesis: composable from reshape/transpose/mul/add with broadcast cos/sin patterns; must be proven by parity fixture, else new slice/concat or fused rope op |
| GQA/MQA head expansion | `nn.Attention` kernel grouping | **Unsupported** — rejected when `KVHeads != QueryHeads` (`transformer.go:198-200`) | Hypothesis: reshape + broadcast-multiply by ones + reshape reproduces repeat-interleave; grouping order must be pinned against eager first |
| Causal mask (static shapes) | additive mask in attention | **Compiled-ready** (existing MHA lowering builds the −Inf mask constant at lowering) | Fully-masked rows are rejected at lowering (eager yields zeros, compute softmax yields NaN) — decoder lowering inherits this rejection |
| RMSNorm / LayerNorm | ✓ | **Compiled** (composed) | — |
| SwiGLU feed-forward | ✓ | **Compiled** (`down(silu(gate(x))·up(x))`) | Exact-erf GELU feed-forward remains unsupported but is irrelevant to the selected architecture |
| Residual adds | ✓ | **Compiled** (`Add`) | — |
| CausalDecoderBlock composition | ✓ eager | **Unsupported** (no builder method) | Mechanical composition once attention is extended; order is pre-norm (see §4) |
| Final norm | ✓ | **Compiled** as component | — |
| LM head (tied or untied Linear) | `LMHead` over `nn.Linear` | **Unsupported** (no builder method) | Lower via existing Linear lowering on the head projector; tied mode needs the fan-out contract for one seeded parameter feeding both embedding gather and head projection |
| Full DecoderOnlyModel (static shapes) | ✓ eager | **Unsupported** | Composition of the above; shape specialization per declared (batch, seq) set |
| KV incremental decode | `ForwardWithKV` + transactional `KVState` (TASK_30) | **Unsupported** | Static-shape graphs vs growing KV tensors — see §6 decision D5; contiguous K/V materialization must not be described as paged attention |

Projector restriction: `linearProjector` accepts only concrete `*nn.Linear` (`transformer.go:22-31`); PEFT/quantized projectors are rejected explicitly. That is correct for the selected dense Float32 skeleton (also proven by the TASK_32 weight binding), and any future packed/LoRA lowering is separate work.

## 6. Decisions T33.1 must record before implementation (from this audit)

- **D1 — Parameter representation:** seeded `ParameterInput` for all 272 checkpoint tensors is the only viable mode at model scale (constant snapshots of 134.5M parameters as `[]float64` ≈ 1.1 GB before execution). Tied embedding/head must be one seeded value consumed by both gather and projection; verify IR fan-out and alias rules allow it, or lower the head from a second seeded input borrowing the same tensor with an explicit alias contract.
- **D2 — Token embedding:** add a gather IR operation end-to-end (schema, inference, validation, `CPUExecutor` dispatch, `RunEager` dispatch, fusion-legality exclusion by default, COMPILER.md matrix row via the auto-derived matrix test, builder method, eager parity incl. out-of-range id behavior) following the sub/div/sqrt precedent — or explicitly declare embedding a runtime-managed input outside the compiled graph and scope the claim accordingly. Silent host-side lookup presented as compiled embedding is not acceptable.
- **D3 — RoPE:** prototype the rotate-half composition from existing ops (reshape to pair axes, transpose swap, broadcast cos/sin patterns, sign pattern via mul by −1 constant) and pin it against `nn.RoPE` eager output; only if composition fails or measurably distorts numerics, add slice/concat or a fused rope op through the same full pipeline as D2.
- **D4 — GQA:** pin eager grouping semantics first (which query heads share each KV head in `nn.Attention`), then prove the reshape/broadcast composition or add a repeat op. A parity fixture with kvHeads=3, queryHeads=9 (the selected architecture's ratio) is the minimum evidence.
- **D5 — Shapes and KV state:** declare the specialization boundary before T33.3: which (batch, seq, kv-length) tuples T33.2/T33.5 support, whether KV tensors enter as seeded external inputs (fixed shapes per specialization) or remain runtime-managed state with a compiled single-step graph per length, and how position offsets enter (compile-time constants per specialization vs invocation inputs). Recompiling per decode step must be measured, not assumed away.
- **D6 — Value gate:** name the workload class where compiled execution is expected to beat eager (dispatch amortization at large batch/sequence) or record up front that T33 accepts a functional-only outcome per its exit criteria. If aggregated fallback reporting is required by T33.4, design the counter then; today only the per-run flag exists.

## 7. Verification record

- **Performed:** source inventory of `src/compiler` (graph, op registry, passes, fusion, session/metrics, eager/CPU executors), `src/nncompile` (builder and transformer lowering incl. every explicit rejection), `src/transformer` (decoder model, causal block, attention core, RoPE, KV state), and `src/nn` attention/RoPE kernels; traced eager forward from token ids to logits for the selected architecture; ran `go test ./src/compiler/ ./src/nncompile/ ./src/transformer/ -count=1` PASS and the env-gated pinned SmolLM2 qualification PASS at HEAD `ba4eaf9`.
- **Not performed:** any decoder lowering attempt (no builder methods exist to invoke for embedding/RoPE/GQA/block/head), any new benchmark (TASK_29 measurements are cited as the existing record), and any production code change (this subtask is audit-only).
- **Conclusion:** T33.0 is complete as an audit. The reusable contract is TASK_29's as-is; the decoder work is bounded to the five gaps in §5 plus decisions D1–D6, and T33.1 is the next checkpoint.
