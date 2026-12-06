# TASK_7 — Model Parallelism Design Record (T7.6)

> Status: design definitions for TP/PP/EP; **none of the three strategies is
> implemented** beyond the networked sharded-state component described in
> `DISTRIBUTED.md`. This document records the contracts each strategy must
> satisfy before any production claim. It is a design record, not a roadmap:
> implementation order is decided per workstream item with its own tests.

## Shared constraints (all strategies)

- Execution is CPU-first Go processes; "device placement" means process and
  node placement from `Topology` (`RankIdentityForRank` resolves a rank to its
  node/local rank). No GPU/NPU placement exists in core (TASK_4 accelerator
  contracts are metadata-only).
- Collectives available today: `Broadcast`, `AllReduce`, `AllGather`, `Reduce`,
  `ReduceScatter`, `Barrier` (simulated engine + `NetworkCollectiveEngine`).
  There is **no all-to-all primitive**; expert parallelism needs one (see EP).
- Autograd is per-process tape execution. Cross-process activation/gradient
  transfer therefore moves tensors, never tape nodes; each process builds its
  own tape slice per micro-batch/window (the `DDPStepResources` pattern).
- Recovery semantics are uniform: failures are fail-fast (no collective
  retry), recovery is checkpoint restart with identical world/layout/epoch
  (manifest gate). Elastic resize is out of scope until T7.7 defines it.

## Tensor Parallelism (TP) — designed, not implemented

Decomposition: split each large `nn.Linear` into column-parallel (weight
sharded on output dim; input replicated) followed by row-parallel (weight
sharded on input dim; partial sums all-reduced). LayerNorm/RMSNorm stay
replicated; embeddings use vocabulary parallelism (logits all-gather or
masked local loss per Megatron rule).

Required new primitives before any claim:

1. Parallel linear modules in `nn` with shard-aware weight layout compatible
   with `ShardRanges` (flattened global order must match the unsharded
   parameter order so checkpoints stay interchangeable).
2. Autograd-correct partial-sum reduction points (all-reduce in forward,
   identity in backward for replicated inputs; implemented inside the
   parallel op's registered backward, not by trainer-side hooks).
3. Equivalence fixture: sharded (world 2, loopback) vs unsharded forward and
   gradient match within declared tolerance on a small MLP.

Why not now: `nn` has no tensor-parallel primitives and its autograd ops are
dense per-process; adding them is a `nn`-level feature (TASK_6 follow-up),
not a trainer-layer change. Gate: no TP claim until (1)–(3) exist with
multi-process tests.

## Pipeline Parallelism (PP) — designed, not implemented

Decomposition: partition an `nn.Module` tree (or a `DecoderOnlyModel` block
stack) into contiguous stages, one stage per pipeline rank group; stage
boundaries transfer activation tensors forward and gradient tensors backward
through the transport (`Transport.Send`/`Recv` with bounded payloads via
`ResourceLimits`).

Microbatch scheduling: GPipe-style all-f/b schedule first (simplest correct
lifetime story: activations for all micro-batches of a step live until the
backward phase completes; memory bound = stages × micro-batches × activation
size, accounted against `ResourceLimits.MaxTensorBytes` per transfer).

Activation lifetime: each stage keeps one tape+context per in-flight
micro-batch (the `DDPStepResources` pattern); activations are freed by
`ZeroGrad`/tape close at window end. No activation checkpointing in v1.

Synchronization/failure: stages are lockstep per micro-batch collective
sequence (send/recv pairs share the engine sequence space — a mismatch fails
fast). A stage failure aborts the step on all ranks (collective timeout);
recovery is full checkpoint restart with identical stage placement
(manifest records stage assignment). Elastic rejoin is out of scope (T7.7).

Placement constraints: stage order must be a contiguous rank interval;
stages-per-node placement is expressed with `Topology` (validated by
`ValidateTopology` + `RankIdentityForRank`); cross-node stages require the
authenticated transport (mTLS) — loopback `AllowInsecure` configurations are
test-only.

Required new primitives: stage partitioner for module trees (children split
by registered module order), activation send/recv ops with typed bounded
payloads, equivalence fixture (pipelined world 2 vs unsharded loss/gradients
within tolerance).

## Expert Parallelism (EP) — designed, not implemented

Decomposition: MoE feed-forward layers (none exist in `nn`/`transformer`
today) with experts placed on disjoint rank subsets; token dispatch via
all-to-all, expert compute locally, combine via all-to-all return.

Required new primitives before any claim:

1. MoE module in `transformer`/`nn` (router + expert MLPs) with deterministic
   routing (top-k with explicit tie-breaking and capacity policy).
2. All-to-all collective in `CollectiveExecutor` (variable per-peer counts —
   the current engine contracts assume equal shapes, so this needs a
   count-exchange phase first) implemented in both engines.
3. Token capacity/drop semantics defined in the router (dropped tokens must
   make the loss path explicit, never silent).
4. Equivalence fixture: EP world 2 vs replicated MoE forward/loss within
   tolerance.

Why not now: both prerequisites (MoE modules, all-to-all) are absent;
design-only is the honest status.

## What T7.6 did implement

- `NetworkedShardedState`: networked gather/reduce-scatter over
  `ShardRanges` with bounded gathers, uneven-shard padding, manifest-backed
  shard checkpoints, and topology placement validation
  (`NewNetworkedShardedStateWithTopology`). This is the execution substrate
  a future FSDP-style trainer would build on; it is not itself FSDP.
- Shard layout/ownership/version semantics: rank `r` owns
  `ShardRanges(layout, world, total)[r]` for both parameters and optimizer
  state (identical layout, possibly different totals); checkpoint manifest
  version 1 is the resume gate (strategy, per-rank ranges, totals,
  recovery limits); layout/world/epoch mismatches reject resume before any
  collective runs.
