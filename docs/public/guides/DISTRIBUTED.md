# Distributed Computing Architecture

## First-class design, staged implementation

Distributed computing is a core architectural capability, but local execution remains the default low-overhead path. Contracts for identity, placement, serialization, and execution should be considered from the foundation. Network collectives and distributed training are implemented after local tensor, autograd, and training semantics stabilize.

## Components

- Coordinator: run lifecycle, membership, and orchestration.
- Worker: executes assigned work and reports health/results.
- Transport: authenticated, bounded, deadline-aware communication.
- Collective engine: Broadcast, AllReduce, Reduce, AllGather, ReduceScatter, and Barrier, implemented locally as the in-process `CollectiveEngine` and over the network as the public `NetworkCollectiveEngine`.
- Placement: maps tensors, parameters, and work to ranks.
- Distributed training: initially data parallel/DDP; later tensor/model/pipeline parallelism. `DDPTrainer` accepts any `CollectiveExecutor`, so the local or network-backed collective can be used interchangeably. `GradientSynchronizer` captures autograd gradients from `nn.Context`, runs `AllReduce`, applies optional averaging/post-scale, and writes the global gradients back before `optimizer.Step`. `NewDDPTrainerWithResources` provides the tape/context-per-step integration path for this synchronization. Gradient weighting is explicit (`DDPConfig.GradientWeighting`): legacy world-average (sum/world-size × accumulation post-scale), or exact sample/token weighting (local gradients scaled by the window's sample/token count, summed, then normalized by the all-reduced total). Constructors verify the sampler and cross-check engine rank/world identity when the engine exposes it. Collective operations are fail-fast with no automatic retry (sequence safety); recovery is restart from checkpoint.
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

## Execution model

The current implementation is a library contract, not an auto-scheduled cluster runtime. It defines these roles and identities:

- **Coordinator:** the process that owns membership and run lifecycle through `WorkerManager` (`Register`, `Activate`, `Heartbeat`, `Leave`, `Fail`, `CheckStale`). It is a role, not a separate binary; there is no coordinator election or failover in this implementation.
- **Worker:** a process identified by `WorkerID` that executes assigned work and reports heartbeats. `Identity` binds a worker to `RunID`, `Epoch`, `Rank`, and `WorldSize`.
- **Rank:** unique index in `[0, WorldSize)`. `ValidateMembership` rejects duplicate ranks or worker IDs and inconsistent run metadata.
- **World size:** the fixed number of ranks in one world epoch, bounded by `ResourceLimits.MaxWorldSize`.
- **Topology:** `ProcessLaunchConfig`, `BuildTopologyFromEnv`, and `RankIdentity` derive node/local rank and world rank from explicit configuration or `RANK`/`WORLD_SIZE`/`LOCAL_RANK`/`NODE_RANK`. `ValidateTopology` rejects inconsistent node layouts.
- **Lifecycle:** `StateMachine` enforces transitions from `init` through `registering`, `registered`, `ready`, `active`, `shutting_down` to `left`; `failed` is terminal until the next epoch. `MemberState` is the coordinator-side view, `WorkerStatus` the worker-side view.

An epoch change creates a new world identity. Membership changes bump `Membership.Version`, and `Identity.Epoch` prevents stale workers from rejoining the wrong epoch.

## TCP transport

`TCPTransport` is the network transport for worker control messages and collectives.

- **Framing:** each message is one length-prefixed frame written with a single `Write`, so concurrent `Send` calls to the same peer cannot interleave header and payload.
- **Timeouts:** `ResourceLimits.DialTimeout` bounds connection establishment and `ResourceLimits.RPCTimeout` bounds each frame write/read. A context deadline shortens the write deadline when it is earlier.
- **Cancellation:** `Send` and `Recv` observe `context.Context` cancellation and deadlines; `Close` is idempotent and unblocks both.
- **Retry:** `TCPTransportConfig.Retry` applies only to transient dial or frame-write failures. Validation, unknown-peer, authentication, closed-transport, and context errors are never retried. Backoff is bounded by `RetryPolicy.MaxAttempts`, `InitialBackoff`, `MaxBackoff`, and `Multiplier`; a zero policy uses `DefaultRetryPolicy`, and `MaxAttempts: 1` disables retries. An incomplete frame is discarded by the receiver, so a retry cannot deliver a partially decoded message. The transport does not provide exactly-once delivery; higher layers use `Message.Sequence` for duplicate suppression.
- **Backpressure:** received messages enter a bounded queue (`QueueSize`, default 128). When the queue is full the read loop blocks, which propagates backpressure through TCP.
- **Connection management:** one outbound connection per peer is reused, re-dialed after failure, and closed by `Close`. Inbound connections are bounded by `MaxInboundConnections` (default 256); excess connections are closed without stalling the accept loop, and `Close` terminates both inbound and outbound connections.
- **Security:** a network endpoint refuses to start without access control. Unless `AllowInsecure` is set, the transport requires `TLSPolicyRequired`, a certificate/key pair, a CA bundle, and `tls.RequireAndVerifyClientCert`; plaintext or one-way TLS is only available through the explicit `AllowInsecure` test opt-in. Inbound connections complete the TLS handshake and pass `Authenticator.AuthenticatePeer` before any frame is read, every message passes `AuthenticateMessage`, and `ClientCAs` is populated from the CA bundle so client certificates are verified. mTLS authenticates the peer node; `NoopAuthenticator` adds no application-level checks and must only be used where mTLS or a trusted local transport already authenticates peers.

## Public network collective engine

`NetworkCollectiveEngine` is the network-backed implementation of the public collective API. It satisfies the `CollectiveExecutor` contract together with the in-process `CollectiveEngine`, which keeps local execution network-free.

- **Backend:** any `Transport` provided through `NetworkCollectiveConfig`. The engine owns the transport exclusively for the duration of a run and expects no other reader on the same transport.
- **Operations:** `Broadcast`, `AllReduce`, `Reduce`, `AllGather`, `ReduceScatter`, and `Barrier`, backed by the same semantics as the local collective engine: AllReduce, Reduce, and ReduceScatter sum values (they do not average); callers that need an average divide by the world size after the reduce. `Reduce` delivers its result only to the root rank and returns `nil` elsewhere; `Barrier` exchanges a synchronization message with every peer.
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

`NetworkedShardedState` is the networked counterpart built on the same `ShardRanges` mapping: `AllGather` reconstructs the full vector with zero-padding (collectives require equal sizes), `ReduceScatterGrads` returns this rank's summed gradient shard, and `SaveCheckpoint`/`LoadShardCheckpoint` persist the local shard through `CheckpointManager.SaveWithManifest`/`LoadForResume` and reject layout/identity mismatches before any collective runs. This is sharded-state execution with bounded gathers — it is not a full FSDP trainer (no automatic per-forward parameter all-gather exists in the trainer layer), and state vectors are float32.

Recovery limits are intentionally narrow and are exposed by `ShardRecoveryLimits`: elastic world resize, missing-shard recovery, and replication are not supported. Resume requires the same world size, rank, layout, and membership epoch; losing any shard requires a complete checkpoint and a full restart. A gather temporarily materialises the full state in memory, bounded by `MaxGatheredElements`.

## Checkpoint, recovery, and rescheduling

`CheckpointManager.SaveWithManifest` writes the rank checkpoint together with a versioned JSON sidecar (`<checkpoint>.manifest.json`). `LoadForResume` loads both and treats the manifest as the resume gate. `RecoverForRank`/`RecoverFromDeadWorker` load the latest checkpoint for a dead rank. `TaskAssigner.RescheduleFailedWorker` atomically moves pending tasks from a failed worker to healthy workers, increments `RetryCount`, and returns tasks that exceeded `MaxRetries` as dead-lettered. These are library primitives; automatic multi-host process restart/orchestration is not yet implemented.

- Manifest fields: version, run ID, training epoch, membership epoch, batch, world size, rank, sharding strategy, total parameter/optimizer element counts, per-rank shard offsets/lengths/strides, resumability flag, and recovery limits.
- Validation: `Validate` checks internal shard coverage and ordering; `ValidateForResume` additionally checks run ID, world size, rank, membership epoch, and optional expected layout. Only `CheckpointManifestVersion` (currently 1) is accepted; older or newer versions fail with `errs.ErrUnsupportedSerializationVersion`, and there is no automatic migration. Identity mismatches use `errs.ErrInvalidDistributedID` or `errs.ErrInvalidState`.
- File safety: manifests are written atomically and read with a fixed byte limit. The checkpoint binary format now writes an explicit null-terminated run ID and bounds-checks every field; truncated or malformed input fails with `errs.ErrInvalidSerialization` instead of panicking.
- Failure policy: a missing, malformed, or inconsistent manifest rejects resume. There is no partial resume from a checkpoint whose manifest cannot be validated.

## Multi-process testing

Integration tests launch real OS processes on one machine and communicate over TCP loopback:

- `TestMultiProcessNetworkCollectives` verifies all six public collective operations (`Broadcast`, `AllReduce`, `Reduce`, `AllGather`, `ReduceScatter`, `Barrier`) through the real `NetworkCollectiveEngine` and TCP transport, for two and three worker processes, including chunked payload delivery and expected reduction order.
- `TestMultiProcessDDPWithNetworkEngine` runs a two-worker data-parallel training loop through `DDPTrainer` wired to the `NetworkCollectiveEngine`, covering parameter broadcast and gradient all-reduce through the network transport.
- `TestMultiProcessDDPWeightedConvergence` trains through the full `DDPTrainer.Train` path (resources variant) with exact sample weighting over uneven shards (7 samples, world 2) and checks both ranks converge to the same parameters.
- `TestMultiProcessDDPWeightedTLS` runs the same weighted training over mutually authenticated TLS transport (`TLSPolicyRequired` with generated CA/certs).
- `TestMultiProcessDDPWeightedWorkerDisconnect` kills one worker after the start barrier and checks the survivor fails bounded (collective timeout) instead of hanging.
- `TestMultiProcessShardedStateRoundTrip` exercises networked sharded state across two OS processes: uneven-shard all-gather reconstruction, reduce-scatter gradient sums, per-rank manifest checkpoint save/load, and re-gather equality after reload.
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

The following samples were collected on 2026-12-06 on Windows AMD64 with an AMD Ryzen 5 5600G, Go 1.27.4, TCP over `127.0.0.1`, `-benchtime=300ms`, five samples per case, and median values. Run the same commands on the target host before using these numbers for capacity planning:

```bash
go test ./src/distributed -run '^$' -bench 'BenchmarkTCPTransportRoundTrip|BenchmarkTCPTransportAllReduceTwoWorkers' -benchmem -benchtime=300ms -count=5
go test ./src/distributed -run '^$' -bench 'BenchmarkDistributedCheckpointSave|BenchmarkDistributedCheckpointLoad|BenchmarkRecoverFromDeadWorker' -benchmem -benchtime=300ms -count=5
```

### Transport and synchronization

| Workload | Payload | Median | B/op | allocs/op |
|---|---|---:|---:|---:|
| TCP round trip | 64 B | 34.5 µs | 609 B | 10 |
| TCP round trip | 4 KiB | 45.9 µs | 18.4 KiB | 10 |
| TCP round trip | 256 KiB | 333.6 µs | 1.02 MiB | 12 |
| Two-worker all-reduce | 1024 float64 (8 KiB each direction) | 111.2 µs | 71.9 KiB | 20 |

The round-trip benchmark measures one `Send` plus one `Recv` on loopback, so it includes framing, allocation, and goroutine handoff. The all-reduce benchmark sends one gradient-shaped payload in each direction and is the synchronization cost used by the scaling measurement. `B/op` is heap allocation per operation from `-benchmem`, not process peak RSS.

### Checkpoint, recovery, and failure behavior

| Workload | Parameters | Median | B/op |
|---|---|---:|---:|
| Atomic checkpoint save | 1,000 | 2.00 ms | 13.2 KiB |
| Atomic checkpoint save | 100,000 | 4.59 ms | 1.09 MiB |
| Checkpoint load | 1,000 | 0.108 ms | 17.4 KiB |
| Checkpoint load | 100,000 | 1.68 ms | 1.49 MiB |
| Recover dead worker checkpoint | 10,000 | 0.358 ms | 182 KiB |

`TestWorkerFailureDetectionLatency` configures an 80 ms heartbeat timeout and polls every 2 ms. The observed detection latency was about 81.6 ms, which is the timeout plus one poll interval. Detection is caller-driven by `CheckStale`; it is not a real-time guarantee.

### Strong-scaling efficiency

The measurement uses a fixed total compute workload, eight steps, a 1024-element float64 all-reduce per step, and the median of three runs:

| Workers | Slowest worker elapsed | Sync time | Efficiency |
|---:|---:|---:|---:|
| 1 | 805.2 ms | 0 | 1.0000 |
| 2 | 404.4 ms | 4.0 ms | 0.9954 |
| 4 | 204.8 ms | 2.5 ms | 0.9830 |

Efficiency is `T1 / (N * TN)`, where `T1` is the single-worker elapsed time and `TN` is the slowest worker elapsed time for `N` workers. Sync time and efficiency vary with host load; treat these values as samples, not bounds. These samples show that loopback TCP synchronization is a small fraction of the measured workload on this host. They do not measure cross-machine latency, packet loss, bandwidth limits, or heterogeneous hardware.

## Observability and failure handling

`WorkerManager` exposes `HealthSnapshot` and optional structured `Logger`/`Metrics`. `Event` carries component, level, run/worker/rank/epoch/sequence, and error fields for log correlation. `HeartbeatSupervisor` runs one bounded goroutine that periodically calls `CheckStale` (the timeout policy remains `ResourceLimits.HeartbeatTimeout`, the single source of truth); detection marks workers `Failed` and emits events but never restarts them — recovery is the coordinator's job via checkpoint restart or re-registration. `MessageDedupe` is wired into `NetworkCollectiveEngine` intake: duplicate (sender, sequence, op, kind, chunk) deliveries from the at-least-once transport are dropped before sequence processing, while stale or out-of-window sequences still fail the engine. Collectives are fail-fast with no automatic retry (sequence safety); the local `RetryExecutor`/`RetryBudget`/`IdempotencyStore` primitives apply to idempotent coordinator operations, not collective replay. A failed worker may rejoin only with its identical identity (including rank) via `Register`; `RemoveWorker` deletes terminal members and frees their ID and rank. Coordinator restart is re-registration into a fresh `Membership`/`WorkerManager` under the same `WorldID`. Checkpoint recovery composes deterministically: `LoadAllShards` loads every rank's shard with cross-rank manifest consistency enforced, then `ShardedStateManager.Restore` and `Gather` rebuild the global state — bounded by the manifest limits, and a corrupt latest checkpoint fails the whole load explicitly. Elastic world-size changes remain unsupported: resume requires the same world size, rank, layout, and membership epoch. Network partition is surfaced as degraded/unhealthy health and bounded collective timeouts; automatic quorum reconfiguration and exactly-once delivery are not implemented.

## Limits and support boundaries

- **Topology:** static rank/world-size membership for a run epoch. The `WorkerManager` is an in-process coordinator primitive; there is no leader election, automatic failover, quorum reconfiguration, or elastic resize.
- **Transport:** `TCPTransport` provides framed TCP with optional mTLS. Secure network endpoints require `TLSPolicyRequired`, certificate/key pair, CA bundle, and `tls.RequireAndVerifyClientCert`; `AllowInsecure` is local-test only. Delivery is at-least-once at the transport boundary; duplicate suppression must be handled by sequence/idempotency (`MessageDedupe`, collective sequence checks).
- **Collectives:** `Broadcast`, `AllReduce`, `Reduce`, `AllGather`, `ReduceScatter`, `Barrier` are implemented for local and network engines. Reduction correctness is validated on loopback/local process tests; multi-machine evidence is opt-in and not part of default CI.
- **Workload/size:** payloads are bounded by `ResourceLimits` (message/tensor/queue/timeout). Large payloads are chunked by `NetworkCollectiveEngine`, but memory/throughput limits depend on host RAM, NIC, and configured limits. `DDPTrainerWithResources` is the supported autograd gradient-sync path for data parallel training.
- **Recovery:** checkpoint manifests and `RecoverForRank`/`RescheduleFailedWorker` are primitives. Deterministic restart on one host from a shared checkpoint directory is test-covered (cross-rank shard reload + re-gather equality; a corrupt latest checkpoint fails the whole load). Full deterministic restart across failed multi-host processes requires external orchestration and has not been demonstrated in CI.

## Support and evidence matrix

Each row names its process/topology model and the evidence that backs it. "Loopback" means multiple OS processes on one host over `127.0.0.1`; it is not multi-host evidence.

| Capability | Process/topology model | Correctness evidence | Performance evidence | Status / boundary |
|---|---|---|---|---|
| In-process collectives | Single process, network-free | `src/distributed` collective unit tests | No network cost by construction; no throughput claim made | Supported |
| Network collectives over TCP | Loopback, 2–3 processes | `TestMultiProcessNetworkCollectives`, `TestMultiProcessAllReduceOnOneMachine` | TCP round-trip and two-worker all-reduce benchmarks (Measured single-host overhead) | Supported single-host; multi-host unproven |
| DDP training (weighted/world-average) | Loopback processes | `TestMultiProcessDDPWeightedConvergence`, worker-disconnect test | Strong-scaling measurement (loopback sync fraction) | Supported single-host; fail-fast, no collective retry |
| DDP over mutual TLS | Loopback processes | `TestMultiProcessDDPWeightedTLS` | No separate TLS throughput number; steady-state collectives reuse the TCP path | Supported where certificates are configured |
| Networked sharded state | In-process loop + loopback 2-process | `TestNetworkedShardedState*`, `TestMultiProcessShardedStateRoundTrip` | Checkpoint save/load benchmarks | Substrate only — not an FSDP trainer; float32 state vectors |
| Tensor/pipeline/expert parallelism | — | Design only (`TASK_7_PARALLELISM_DESIGN.md`, internal planning) | None | Designed, not implemented |
| Multi-host deployment | Opt-in harness (`TestMultiMachineAllReduce`) | None in CI | None | Unsupported claim until a multi-machine run passes |
| Checkpoint recovery / fault tolerance | Loopback + in-process | Fault-tolerance tests, `LoadAllShards` cross-rank recovery | Checkpoint load/recover benchmarks | Bounded fail-fast + checkpoint restart; no elastic resize |
| Single-process recipes and checkpoint/resume | Single process | Recipe determinism and resume-equivalence tests | `src/training` benchmarks (samples/s, tokens/s, checkpoint save/load); run on the target host | Supported; numbers are environment-specific |

## Security

Authenticate workers, protect control-plane endpoints, validate message sizes, and never trust peer-provided tensor metadata without validation.

`TCPTransport` enforces the transport policy at construction: without `AllowInsecure`, it requires `TLSPolicyRequired`, a certificate/key pair, a CA bundle, and `tls.RequireAndVerifyClientCert`. The listener is a TLS listener, inbound handshakes and `AuthenticatePeer` complete before the first frame is read, and the CA bundle is used for both `RootCAs` and `ClientCAs`. `AllowInsecure` is a local/test escape hatch and must not be used for network endpoints. mTLS authenticates the peer node; application-specific authorization can be added by replacing `NoopAuthenticator`, which performs no checks of its own.

On top of transport-level validation, the `NetworkCollectiveEngine` rejects malformed wire headers, unknown collective operations/kinds/dtypes, inconsistent chunk metadata, duplicate chunks, stale or out-of-order sequences, and out-of-limit tensor payloads before applying the collective result. Errors keep the `errs` error taxonomy and preserve context through `errors.Is`/`errors.As`.
