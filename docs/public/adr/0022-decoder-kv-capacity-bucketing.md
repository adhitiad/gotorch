# ADR-0022: Bucketed static shapes for incremental decoder KV cache

- Status: Accepted
- Date: 2026-12-11

## Context

Compiled decoder graphs are specialized to static shapes
(`DecoderSpecialization{Batch, SeqLen, KVLength}`). In incremental
decode the total KV length grows by `SeqLen` on every token, so every
decode step is a new specialization: `CompiledDecoderSession` recompiles
(builder lowering + inference + execution plan + memory plan) per token.
Measured on the T33 tiny fixture (AMD Ryzen 5 5600G, Go 1.27.4,
windows/amd64): one specialization costs ~4.1–4.7 ms and ~28k allocations
(GC ~31% of compile CPU in profile), making a compiled decode step
~5.5–7.3 ms/op versus ~0.9–1.2 ms/op eager, with `plans-compiled ==
session-runs` in the decode benchmark profile. The compiler's static-shape
contract (TASK_29 dynamic-shape policy) rules out silently re-specializing
a cached graph for a different length.

Three ways to amortize compilation across decode steps were considered:

1. True symbolic/dynamic shapes in the graph IR: lengths become runtime
   values. This touches shape inference, the execution plan, memory
   planning (slot sizes are static), output allocation in the executor,
   and every kernel's shape assumptions. It is a compiler-wide contract
   change, not a decoder-local optimization.
2. Template cloning: cache one built graph and, per new length, clone it,
   rewrite value shapes, re-run inference/planning/memory planning. This
   saves only builder graph construction; planning and memory planning
   (the allocation-heavy part, ~28k allocs/op total compile) still run
   per token.
3. Bucketed static shapes (chosen): keep every graph fully static, but
   specialize on a padded KV capacity (next power of two) instead of the
   exact length. Length-dependent values (causal/padding semantics) move
   from compile-time constants to a per-step invocation input.

## Decision

Adopt capacity bucketing at the decoder lowering contract level
(`DecoderSpecialization.KVCapacity`, zero meaning the legacy exact path):

- Bucket policy: capacity is the smallest power of two >= the new total
  length, minimum 16, never above `decoderKVBucketBound(MaxSeqLen)`
  (smallest power of two >= MaxSeqLen, minimum 16). A session compiles
  O(log MaxSeqLen) decode graphs over its lifetime instead of one per
  token.
- The graph's cached-KV inputs carry `KVCapacity` positions, left-aligned:
  valid cached keys/values first, zero padding after. The concat inside
  the graph appends the new projections behind the padded cache, so the
  graph key length is `KVCapacity + SeqLen`.
- Semantics that depend on the true length move to a new invocation-time
  input, the complete additive attention mask
  (`DecoderRoleAttentionMask`, shape `[batch, 1, seq, capacity+seq]`),
  supplied per step by the session. Bucketed lowering adds no baked
  causal constant. The mask is the only place absolute positions and
  padding hide; RoPE positions for new tokens are unchanged
  (runtime-side slices at the absolute offset).
- `DecoderSpecialization.Key()` remains the compiled-graph identity: on
  the bucketed path its `kv` component is the graph key length
  (`capacity+seq`), so all true lengths inside one bucket share one cache
  entry. On the exact path the key is unchanged.
- Canonical KV state stays exact-length in `transformer.KVState`
  (its contract requires `dims[2] == length`). The session pads exact
  cache entries to capacity for the graph input, and repacks graph
  outputs (capacity+seq) back to exact length before the transactional
  commit. Padding/repacking are per-`(batch, head)` contiguous byte-range
  copies done session-side; they are O(capacity) per layer, the same
  order as the padded attention itself.
- Bucketing is default-on for decode steps in `CompiledDecoderSession`
  when the cached tensors are contiguous at offset 0 (otherwise the step
  silently uses the exact path for that step — a performance fallback,
  never a numerics change). `DecoderSessionOptions.ExactShapes` restores
  the legacy per-length compilation exactly.
- Prefill (no cached KV) is unchanged and always exact. Chunked steps
  with `seq > 1` after a cache exists are bucketed with the same mask
  construction (query absolute positions `startPos+i`).

## Alternatives

- Symbolic dimensions in the IR and executor: rejected for now. It is the
  principled long-term answer but changes plan/memory/executor contracts
  globally; bucketing captures most of the decode amortization benefit
  inside the existing static contract.
- Template cloning with shape rewrite: rejected as the primary mechanism.
  Profiling shows compile cost is allocation churn across builder,
  planning, and memory planning together; cloning still pays planning and
  memory planning per token. It remains possible later to combine with
  bucketing for the remaining per-bucket compile.
- Persistent padded KV buffers updated in place: deferred. The current
  implementation allocates padded inputs and exact repacked outputs per
  step (transient tensors owned by the step). Keeping session-owned
  padded buffers would save those copies but complicates the
  transactional commit and cross-step aliasing rules; it can be layered
  on later without changing this contract.
- Masking padded keys with very negative finite values instead of -Inf:
  rejected. -Inf is the established compiled-softmax exclusion semantics
  in this codebase (baked causal masks already use it), and padded slots
  with K=V=0 would otherwise dilute real attention weights.

## Consequences

- Decode steps compile once per bucket crossed; per-token cost becomes
  steady-state execution over at most 2x-padded keys plus O(capacity)
  pad/repack copies per layer.
- On the T33 tiny fixture the compiled decode step drops from a median
  7.26 ms/op (plans-compiled == session-runs) to ~2.5 ms/op
  (5 plans compiled per ~100 steps in the benchmark loop). The compiled
  path remains slower than eager (~1.0 ms/op on the same fixture) due to
  per-step dispatch/validation and padded execution; the T33.5
  "functional but not faster" classification is unchanged.
- Bucketed and exact results are bitwise identical on the tested
  float64 fixtures (padded softmax terms are exact zeros), and within
  float32 tolerance (1e-5 rel) on float32; both pinned by tests against
  per-length exact sessions and the eager KV path.
- `DecoderGraphInputs` gains `AttentionMask`; `DecoderTensorRoles` gains
  `attention_mask` between `padding_mask` and `rope_cosine`.
  `Builder.DecoderAttentionWithKVAndAttentionMask` is additive; the
  existing `DecoderAttentionWithKV` signature and semantics (exact path,
  baked causal) are unchanged.
- A fully-masked attention row cannot occur on the bucketed path: every
  query attends to at least its own new key. The legacy fully-masked-row
  rejection in the exact/padding paths is unchanged.

## Security impact

Bucket capacities are bounded by `decoderKVBucketBound(MaxSeqLen)` and
validated before any allocation; mask/padding/repack sizes derive from
validated specialization fields with overflow-checked multiplication.
Padded tensors are zero-initialized by the tensor allocator, so padding
slots never leak stale cache bytes into attention (they are masked in
any case). No new untrusted-input surface: contracts, shapes, and dtypes
continue to go through the existing validation paths.

## Compatibility and migration

`KVCapacity == 0` reproduces the exact pre-bucket graphs bit-for-bit in
structure (same keys, same baked masks), so existing exact-path consumers
are unaffected. The only observable key change is on the new bucketed
path itself. Serialized graphs (ADR-0017) are shape-static values and are
unaffected: a bucketed graph serializes like any other static graph.

## Validation evidence

- `TestDecoderKVBucketPolicyAndValidation`: bucket/bound policy, contract
  rejections (capacity on prefill, capacity below cached length, capacity
  above bound, negative capacity, bucketed+padding-mask), key identity
  sharing within a bucket.
- `TestPadAndRepackBucketedKV`, `TestBuildBucketedAttentionMaskValues`:
  per-(batch,head) slice mapping and mask values including causal and
  internal-padding positions.
- `TestCompiledDecoderSessionBucketAmortizesCompile`: 6 steps compile
  2 plans (prefill + one bucket) bucketed vs 6 plans exact; KV state
  bitwise equal to the exact session after every step.
- `TestCompiledDecoderSessionBucketCrossing`: crossing capacity 16 -> 32
  at length 17 compiles exactly one new plan; parity vs eager KV at every
  step including after the crossing.
- `TestCompiledDecoderSessionBucketsFloat32`: float32 parity within the
  established 1e-5 relative tolerance.
- Existing T33.3/T33.4/T33.5 suites (parity, shape coverage, isolation,
  cancellation atomicity, deterministic dispatch, parameter mutation)
  pass unchanged on the bucketed default path.
- Benchmarks: `BenchmarkCompiledDecoderSessionDecodeStep` median of 5
  ~2.5 ms/op with 5 plans compiled per ~100-step loop (baseline: 7.26
  ms/op, plans-compiled == session-runs); reproduce with
  `go test -run '^$' -bench 'Benchmark(CompiledDecoderSessionDecodeStep|EagerDecoderKVDecodeStep)' -benchmem -benchtime=200ms -count=5 ./src/nncompile/`.
