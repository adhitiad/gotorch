# Distributed Computing Architecture

## First-class design, staged implementation

Distributed computing is a core architectural capability, but local execution remains the default low-overhead path. Contracts for identity, placement, serialization, and execution should be considered from the foundation. Network collectives and distributed training are implemented after local tensor, autograd, and training semantics stabilize.

## Components

- Coordinator: run lifecycle, membership, and orchestration.
- Worker: executes assigned work and reports health/results.
- Transport: authenticated, bounded, deadline-aware communication.
- Collective engine: Broadcast, AllReduce, AllGather, ReduceScatter, implemented locally as the in-process `CollectiveEngine` and over the network as the public `NetworkCollectiveEngine`.
- Placement: maps tensors, parameters, and work to ranks.
- Distributed training: initially data parallel/DDP; later tensor/model/pipeline parallelism. `DDPTrainer` accepts any `CollectiveExecutor`, so the local or network-backed collective can be used interchangeably.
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

## Public network collective engine

`NetworkCollectiveEngine` is the network-backed implementation of the public collective API. It satisfies the `CollectiveExecutor` contract together with the in-process `CollectiveEngine`, which keeps local execution network-free.

- **Backend:** any `Transport` provided through `NetworkCollectiveConfig`. The engine owns the transport exclusively for the duration of a run and expects no other reader on the same transport.
- **Operations:** `Broadcast`, `AllReduce`, `AllGather`, and `ReduceScatter`, backed by the same semantics as the local collective engine: AllReduce and ReduceScatter sum values (they do not average); callers that need an average divide by the world size after the reduce.
- **Scope:** collectives operate on one-dimensional tensors with float32 or float64 elements (uint8 byte payloads for AllGather). The engine validates dtype, shape, tensor size limits, and reduction support before exchanging payloads.
- **Protocol:** operations are serial and ordered within a run. Sequence numbers start at 1 and advance by one per collective. Out-of-order delivery from the transport is buffered for the expected sequence while stale or too-far-ahead sequences are rejected.
- **Limits:** payloads are split into chunks sized from `ResourceLimits.MaxMessageSize`, the package-level `MaxMessageSize`, and the collective chunk size. Tensor byte and element limits, duplicate chunk rejection, chunk metadata consistency, and dtype/shape validation are enforced before delivery.

```go
engine, err := distributed.NewNetworkCollectiveEngine(distributed.NetworkCollectiveConfig{
    Self:      "worker-0",
    Rank:      0,
    WorldSize: 2,
    Workers:   []distributed.WorkerID{"worker-0", "worker-1"},
    RunID:     "training-run-1",
    Epoch:     1,
    Limits:    distributed.DefaultResourceLimits(),
    Transport: transport,
})
```

## Experimental sharded state

`ShardedStateManager` is an explicit, in-process reference implementation of sharded parameter and optimizer state. It is not FSDP and it does not launch processes or transport shards by itself.

- Identity: each manager is bound to one `(WorldSize, Rank, ShardLayout)`. `ShardRanges` is the single deterministic mapping; contiguous layout assigns ordered blocks and interleaved layout assigns round-robin indices.
- Ordering: `Version` changes when a local shard is published or restored. `Gather` is read-only and idempotent; repeating it cannot advance state.
- Peer data: `SetPeerShard` publishes another rank's shard locally. Repeating an identical payload is a no-op; a conflicting payload for the same rank is rejected with `errs.ErrInvalidState`. Missing shards are rejected before allocation.
- Bounds: `MaxGatherElements` limits both `Shard` and `Gather`. Exceeding it returns `ResourceLimitError`. Count arithmetic is checked before allocation, and `context.Context` cancellation is observed at safe boundaries.
- Local fast path: no network call happens in this implementation. Multi-process transport of shards remains a separate integration concern.

Recovery limits are intentionally narrow and are exposed by `ShardRecoveryLimits`: elastic world resize, missing-shard recovery, and replication are not supported. Resume requires the same world size, rank, layout, and membership epoch; losing any shard requires a complete checkpoint and a full restart. A gather temporarily materialises the full state in memory, bounded by `MaxGatheredElements`.

## Checkpoint manifests

`CheckpointManager.SaveWithManifest` writes the rank checkpoint together with a versioned JSON sidecar (`<checkpoint>.manifest.json`). `LoadForResume` loads both and treats the manifest as the resume gate.

- Manifest fields: version, run ID, training epoch, membership epoch, batch, world size, rank, sharding strategy, total parameter/optimizer element counts, per-rank shard offsets/lengths/strides, resumability flag, and recovery limits.
- Validation: `Validate` checks internal shard coverage and ordering; `ValidateForResume` additionally checks run ID, world size, rank, membership epoch, and optional expected layout. Unknown versions use `errs.ErrUnsupportedSerializationVersion`; identity mismatches use `errs.ErrInvalidDistributedID` or `errs.ErrInvalidState`.
- File safety: manifests are written atomically and read with a fixed byte limit. The checkpoint binary format now writes an explicit null-terminated run ID and bounds-checks every field; truncated or malformed input fails with `errs.ErrInvalidSerialization` instead of panicking.
- Failure policy: a missing, malformed, or inconsistent manifest rejects resume. There is no partial resume from a checkpoint whose manifest cannot be validated.

## Multi-process testing

Three integration tests launch real OS processes on one machine and communicate over TCP loopback:

- `TestMultiProcessNetworkCollectives` verifies all four public collective operations (`Broadcast`, `AllReduce`, `AllGather`, `ReduceScatter`) through the real `NetworkCollectiveEngine` and TCP transport, for two and three worker processes, including chunked payload delivery and expected reduction order.
- `TestMultiProcessDDPWithNetworkEngine` runs a two-worker data-parallel training loop through `DDPTrainer` wired to the `NetworkCollectiveEngine`, covering parameter broadcast and gradient all-reduce through the network transport.
- `TestMultiProcessDDPNetworkTransport` trains a two-worker DDP example over TCP and checks that both workers converge.
- `TestMultiProcessAllReduceOnOneMachine` verifies N-way all-reduce for two and three worker processes, including payload validation and sequence ordering.

All three start the test binary again with `os/exec`; the multi-process tests also use a start barrier file, so no worker sends before every listener is ready. All tests skip only under `-short`.

These tests exercise the TCP wire protocol and `NetworkCollectiveEngine` chunking/ack handling through the test harnesses in `multiprocess_worker_test.go` and `network_collective_mp_test.go`. The in-process loop transport covers engine behavior within one process, while the OS-process tests are the cross-process proof that the public collective API runs over a real network transport.

The remaining public collective path, the local `CollectiveEngine`, stays in-process and network-free, as required by the local fast path.

Security-relevant protocol behavior is covered by the wire payload validation tests: unknown operation/kind/dtype, malformed chunk metadata, truncated payloads, and malformed acknowledgements are rejected, and duplicate chunks from the same rank are dropped as protocol violations.

The remaining public collective path, the local `CollectiveEngine`, stays in-process and network-free, as required by the local fast path.

Strong-scaling measurement is opt-in because it launches several process groups:

```powershell
$env:GOTORCH_DISTRIBUTED_SCALING = '1'
go test ./src/distributed -run '^TestMeasureMultiProcessScaling$' -v -count=1
Remove-Item Env:GOTORCH_DISTRIBUTED_SCALING
```

```bash
GOTORCH_DISTRIBUTED_SCALING=1 go test ./src/distributed -run '^TestMeasureMultiProcessScaling$' -v -count=1
```

The test calibrates a fixed compute workload, divides it across the requested world size, and reports the median of three runs for one, two and four worker processes. Each run also reports the time spent inside the all-reduce exchange, separately from compute.

## Multi-machine test harness

`TestMultiMachineAllReduce` is an opt-in harness for real machines. It does nothing unless `GOTORCH_MM_CONFIG` points to a per-machine JSON file:

```json
{
  "self": "w0",
  "rank": 0,
  "listen": "0.0.0.0:29500",
  "peers": {
    "w1": "host-b:29500",
    "w2": "host-c:29500"
  },
  "world_size": 3,
  "steps": 5,
  "vector": 1024
}
```

Run the test on every machine with its own configuration file:

```bash
GOTORCH_MM_CONFIG=/etc/gotorch/mm-w0.json go test ./src/distributed -run '^TestMultiMachineAllReduce$' -v -count=1
```

All machines must be able to reach each other's `listen` address. The harness has **not** been executed across machines in this repository's CI; it is not evidence of multi-node capability until an actual multi-machine run passes. Single-host loopback tests must not be reported as multi-node results.

## Measured single-host overhead

The following samples were collected on Windows AMD64 with an AMD Ryzen 5 5600G, Go 1.27.4, TCP over `127.0.0.1`, `-benchtime=300ms`, five samples per case, and median values. Run the same commands on the target host before using these numbers for capacity planning:

```bash
go test ./src/distributed -run '^$' -bench 'BenchmarkTCPTransportRoundTrip|BenchmarkTCPTransportAllReduceTwoWorkers' -benchmem -benchtime=300ms -count=5
go test ./src/distributed -run '^$' -bench 'BenchmarkDistributedCheckpointSave|BenchmarkDistributedCheckpointLoad|BenchmarkRecoverFromDeadWorker' -benchmem -benchtime=300ms -count=5
```

### Transport and synchronization

| Workload | Payload | Median | B/op | allocs/op |
|---|---|---:|---:|---:|
| TCP round trip | 64 B | 25.5 µs | 484 | 10 |
| TCP round trip | 4 KiB | 25.2 µs | 14.0 KiB | 10 |
| TCP round trip | 256 KiB | 370.2 µs | 803.7 KiB | 12 |
| Two-worker all-reduce | 1024 float64 (8 KiB each direction) | 63.9 µs | 54.6 KiB | 20 |

The round-trip benchmark measures one `Send` plus one `Recv` on loopback, so it includes framing, allocation, and goroutine handoff. The all-reduce benchmark sends one gradient-shaped payload in each direction and is the synchronization cost used by the scaling measurement. `B/op` is heap allocation per operation from `-benchmem`, not process peak RSS.

### Checkpoint, recovery, and failure behavior

| Workload | Parameters | Median | B/op |
|---|---|---:|---:|
| Atomic checkpoint save | 1,000 | 0.73 ms | 13.0 KiB |
| Atomic checkpoint save | 100,000 | 1.80 ms | 1.09 MiB |
| Checkpoint load | 1,000 | 0.090 ms | 17.4 KiB |
| Checkpoint load | 100,000 | 0.94 ms | 1.49 MiB |
| Recover dead worker checkpoint | 10,000 | 0.28 ms | 182 KiB |

`TestWorkerFailureDetectionLatency` configures an 80 ms heartbeat timeout and polls every 2 ms. The observed detection latency was about 81.6 ms, which is the timeout plus one poll interval. Detection is caller-driven by `CheckStale`; it is not a real-time guarantee.

### Strong-scaling efficiency

The measurement uses a fixed total compute workload, eight steps, a 1024-element float64 all-reduce per step, and the median of three runs:

| Workers | Slowest worker elapsed | Sync time | Efficiency |
|---:|---:|---:|---:|
| 1 | 804.1 ms | 0 | 1.0000 |
| 2 | 404.1 ms | 1.6 ms | 0.9949 |
| 4 | 203.2 ms | 3.0 ms | 0.9892 |

Efficiency is `T1 / (N * TN)`, where `T1` is the single-worker elapsed time and `TN` is the slowest worker elapsed time for `N` workers. Sync time and efficiency vary with host load; treat these values as samples, not bounds. These samples show that loopback TCP synchronization is a small fraction of the measured workload on this host. They do not measure cross-machine latency, packet loss, bandwidth limits, or heterogeneous hardware.

## Security

Authenticate workers, protect control-plane endpoints, validate message sizes, and never trust peer-provided tensor metadata without validation.

On top of transport-level validation, the `NetworkCollectiveEngine` rejects malformed wire headers, unknown collective operations/kinds/dtypes, inconsistent chunk metadata, duplicate chunks, stale or out-of-order sequences, and out-of-limit tensor payloads before applying the collective result. Errors keep the `errs` error taxonomy and preserve context through `errors.Is`/`errors.As`.
