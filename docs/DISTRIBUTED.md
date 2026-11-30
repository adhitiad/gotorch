# Distributed Computing Architecture

## First-class design, staged implementation

Distributed computing is a core architectural capability, but local execution remains the default low-overhead path. Contracts for identity, placement, serialization, and execution should be considered from P0. Network collectives and distributed training are implemented after local tensor, autograd, and training semantics stabilize.

## Components

- Coordinator: run lifecycle, membership, and orchestration.
- Worker: executes assigned work and reports health/results.
- Transport: authenticated, bounded, deadline-aware communication.
- Collective engine: Broadcast, AllReduce, AllGather, ReduceScatter.
- Placement: maps tensors, parameters, and work to ranks.
- Distributed training: initially data parallel/DDP; later tensor/model/pipeline parallelism.
- Checkpoint: captures model, optimizer, scheduler, RNG, and progress state as applicable.
- Recovery: detects failure and applies documented restart/rejoin policy.

## Semantics to define

- Rank and world-size lifecycle.
- Membership changes and epoch/run identity.
- Collective ordering and mismatch handling.
- Timeout, cancellation, retry budget, and idempotency.
- Partial worker failure and recovery guarantees.
- Gradient reduction precision and determinism.
- Checkpoint consistency and atomic publication.

## Experimental sharded state (P10-015)

`ShardedStateManager` is an explicit, in-process reference implementation of sharded parameter and optimizer state. It is not FSDP and it does not launch processes or transport shards by itself.

- Identity: each manager is bound to one `(WorldSize, Rank, ShardLayout)`. `ShardRanges` is the single deterministic mapping; contiguous layout assigns ordered blocks and interleaved layout assigns round-robin indices.
- Ordering: `Version` changes when a local shard is published or restored. `Gather` is read-only and idempotent; repeating it cannot advance state.
- Peer data: `SetPeerShard` publishes another rank's shard locally. Repeating an identical payload is a no-op; a conflicting payload for the same rank is rejected with `errs.ErrInvalidState`. Missing shards are rejected before allocation.
- Bounds: `MaxGatherElements` limits both `Shard` and `Gather`. Exceeding it returns `ResourceLimitError`. Count arithmetic is checked before allocation, and `context.Context` cancellation is observed at safe boundaries.
- Local fast path: no network call happens in this implementation. Multi-process transport of shards remains a separate integration concern.

Recovery limits are intentionally narrow and are exposed by `ShardRecoveryLimits`: elastic world resize, missing-shard recovery, and replication are not supported. Resume requires the same world size, rank, layout, and membership epoch; losing any shard requires a complete checkpoint and a full restart. A gather temporarily materialises the full state in memory, bounded by `MaxGatheredElements`.

## Checkpoint manifests (P10-016)

`CheckpointManager.SaveWithManifest` writes the rank checkpoint together with a versioned JSON sidecar (`<checkpoint>.manifest.json`). `LoadForResume` loads both and treats the manifest as the resume gate.

- Manifest fields: version, run ID, training epoch, membership epoch, batch, world size, rank, sharding strategy, total parameter/optimizer element counts, per-rank shard offsets/lengths/strides, resumability flag, and recovery limits.
- Validation: `Validate` checks internal shard coverage and ordering; `ValidateForResume` additionally checks run ID, world size, rank, membership epoch, and optional expected layout. Unknown versions use `errs.ErrUnsupportedSerializationVersion`; identity mismatches use `errs.ErrInvalidDistributedID` or `errs.ErrInvalidState`.
- File safety: manifests are written atomically and read with a fixed byte limit. The checkpoint binary format now writes an explicit null-terminated run ID and bounds-checks every field; truncated or malformed input fails with `errs.ErrInvalidSerialization` instead of panicking.
- Failure policy: a missing, malformed, or inconsistent manifest rejects resume. There is no partial resume from a checkpoint whose manifest cannot be validated.

## Security

Authenticate workers, protect control-plane endpoints, validate message sizes, and never trust peer-provided tensor metadata without validation.
