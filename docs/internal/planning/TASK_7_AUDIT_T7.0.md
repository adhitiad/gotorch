# TASK 7 — T7.0 Training and Distributed Baseline Audit

> **Date:** 2026-12-06. **Branch:** `main` (read-only audit; no commit/push).
> **Baseline:** commit `2d9d15a`, `gotorch.Version = "1.0.0"`, `go.mod` `go 1.27.4`.
> **Scope (T7.0):** source inventory of `src/training`, `src/optim`, `src/nn`,
> `src/autograd`, `src/distributed`, checkpointing wherever it lives, and examples;
> trainers/loops/losses/evaluation/schedulers/gradient accumulation/checkpoint-resume/
> DDP/sharding/collectives/process launch; supported optimizer/model/dtype/precision
> combinations; gaps in RNG, dataloader state, optimizer state, scheduler state, and
> atomic checkpoint restore.
> **Guardrail (from TASK_7):** package existence is not production capability. Training
> claims and distributed claims require separate evidence. An in-process shard manager
> is not FSDP; a simulated collective is not a networked collective; a loopback
> multi-process test is not multi-host deployment.
> **Note:** `src/checkpoint` does not exist. Checkpointing is split across
> `src/training` (single-process training checkpoint), `src/distributed`
> (distributed checkpoint + manifest v1), `src/nn` (`StateDict`), and `src/optim`
> (optimizer state v1). This document is a pre-T7.1 snapshot; findings closed by
> later sub-tasks remain as audit history.

## 1. Sources audited

### 1.1 Canonical and published documents

| Document | Role in this audit |
|---|---|
| `AGENTS.md`, `.agent/rules/*.md` | Repo contract; distributed-first, local operations network-free |
| `docs/internal/planning/TASK.md` | P8/P10 already `[x]`; TASK_7 is gap closure, not greenfield |
| `docs/internal/planning/TASK_7.md` | T7.0–T7.9 checklist and acceptance bars |
| `docs/public/guides/DISTRIBUTED.md` | Published distributed claims/limitations to keep honest |
| `docs/public/guides/KNOWN_LIMITATIONS.md` | Official checkpoint/distributed limits |
| `docs/public/api/NEURAL_NETWORKS.md`, `AUTOGRAD_API.md`, `CORE_CONTRACTS.md` | nn/autograd/training-adjacent contracts |

### 1.2 Source and test packages

| Package | Main surface | Evidence level reached |
|---|---|---|
| `src/training` | `Trainer`, `OptimizerTrainer`, `TrainLoop`/`EvalLoop`, SFT/DPO/PPO/reward trainers, `Checkpoint` v2, `ResumeManager`, `GradientClipper`, metrics, `PrecisionPolicy` hook | E0 (single-process unit/integration) |
| `src/optim` | SGD, Adam/AdamW, schedulers, optimizer state v1 | E0 |
| `src/nn` | Modules, `StateDict`, `LoadStateDict`, losses (MSE, cross-entropy) | E0 |
| `src/autograd` | Tape-based reverse mode used by all trainers above | E0 |
| `src/data` | `DataLoader` (no cursor persistence), samplers, batcher | E0 |
| `src/rng` | `Generator` + serializable `State{Seed, DrawCount}`; not used by `src/training` resume | E0 |
| `src/distributed` | Identity/membership/topology, samplers, simulated + network collectives, TCP/TLS transport, DDP trainer, sharded state, checkpoint/manifest, retry/heartbeat primitives | E2 (loopback multi-process) for collectives/DDP; E1/E0 elsewhere; **no E3** |
| `cmd/examples` | `training` (linear toy + resume-point save), `distributed` (in-process identity demo) | E0 |
| `cmd/sft`, `cmd/dpo`, `cmd/lora` | Recipe entry points; no checkpoint/resume wiring found | E0 |

`src/training` and `src/optim` have **no benchmark files**. `src/distributed` has
`performance_bench_test.go` (TCP round-trip, two-worker all-reduce, checkpoint
save/load, dead-worker recovery) — transport/checkpoint micro-benchmarks, not
training-throughput evidence.

## 2. Verification baseline

Host: Windows AMD64, Go 1.27.4, AMD Ryzen 5 5600G, `CGO_ENABLED=0`.

| Command | Result |
|---|---|
| `go test ./src/training ./src/optim ./src/nn ./src/autograd ./src/data ./src/distributed ./cmd/examples -count=1` | **PASS** (all packages) |
| `go vet` (same set) | **PASS** |
| `gofmt -l` (same set) | **PASS** (no files listed) |
| `go test -race ...` | **NOT RUN locally** (Windows host without C compiler); Linux CI race job remains the race source of truth |
| Targeted multi-process run (below) | **PASS**; multi-host test **SKIP** |
| `.github/scripts/validate-docs.ps1` | Run after this document lands; see T7.0 completion report |

Evidence-level probe (run during audit):

| Test | Result | Level |
|---|---|---|
| `TestMultiProcessAllReduceOnOneMachine` (workers=2,3) | PASS | E2 loopback |
| `TestMultiProcessNetworkCollectives` (workers=2,3) | PASS | E2 loopback |
| `TestMultiProcessDDPWithNetworkEngine` | PASS | E2 loopback |
| `TestMultiProcessDDPNetworkTransport` | PASS | E2 loopback |
| `TestMultiMachineAllReduce` | SKIP (`GOTORCH_MM_CONFIG` unset) | E3 not evidenced |

## 3. Evidence levels and status labels

- **E0** — unit tests / in-process simulation in one OS process.
- **E1** — in-process collectives: multiple simulated ranks in one OS process
  (the simulated `CollectiveEngine`).
- **E2** — loopback multi-process: real separate OS processes over `127.0.0.1`.
- **E3** — real multi-host deployment. **No E3 evidence exists.** The multi-machine
  harness is opt-in, skips in CI, and its example config uses `AllowInsecure: true`.

Status labels: **Supported baseline** (implemented + tested at the stated level),
**Partial** (usable core with named gaps), **Metadata-only** (declared/validated but
not executed), **Missing**.

## 4. Training inventory (`src/training`, `src/optim`, `src/nn`, `src/autograd`)

### 4.1 Trainers and loops — Partial (E0)

- `Trainer` + `Config` (epochs, learning rate, `Seed` default 42): callback-driven
  loop over a user `TrainStepFunc`. **No trainer state machine exists** — no
  initialized/training/evaluating/checkpointing/completed/cancelled/failed/closed
  lifecycle (T7.1). `Config.Seed` is recorded/printed but **not wired into data
  ordering or shuffling**; determinism of a run depends on caller-supplied steps.
- `OptimizerTrainer`: binds optimizer + parameters + optional scheduler + tape;
  applies `GradientClipper` (by-norm only) and gradient-norm metric when clipping
  is enabled. This is the most complete single-process loop.
- `TrainLoop` / `EvalLoop`: thin epoch/batch drivers with context cancellation and
  step-error propagation; tested including nil-receiver and cancellation paths.
- SFT / DPO / PPO / reward trainers: separate gated recipes. Their doc comments
  claim gradient accumulation and "resumable checkpoints", but **no checkpoint or
  resume calls exist in those trainers** — only comments mention them. Treat the
  claim as aspirational until T7.3/T7.8 land.
- No early stopping and no best-checkpoint policy anywhere (T7.3).

### 4.2 Losses, metrics, evaluation — Partial (E0)

- `nn.MSELoss` and `nn.CrossEntropyLoss` (autograd-native) plus hand-rolled float32
  cross-entropy inside SFT/DPO/PPO trainers (logits read via `tensor.Read[float32]`).
- `MetricSet` with loss and gradient-norm metrics; concurrent-access race test exists.
- `EvalLoop` runs a step function per batch; there is no streaming metric
  aggregation contract (windowed/EMA/per-split) and no deterministic
  validation-path guarantee beyond the `nn.Module` train/eval flag (T7.1/T7.3).

### 4.3 Gradient accumulation — Partial

Exists only in the SFT/DPO/PPO family (internal `accumSteps`/`accumStep` counters).
The base `Trainer`, `OptimizerTrainer`, and `DDPTrainer` have **no accumulation**.
Weighting semantics (per-sample vs per-token vs per-microbatch) are not declared
as a shared contract (T7.2).

### 4.4 Callbacks and clipping — Partial

`Callback` interface (`OnTrainStart/End`, `OnEpochStart/End`, `OnBatchStart/End`)
is invoked synchronously; error propagation and ordering are tested via the
counting-callback fixture. `GradientClipper` clips by global norm only. **Missing:**
clip-by-value, finite-gradient (NaN/Inf) checks, skip-step semantics (T7.2).

## 5. Optimizer inventory (`src/optim`) — Supported baseline with gaps (E0)

- **SGD**: coupled L2 weight decay (added to gradient). **Adam/AdamW**: one type
  selected by the `AdamW` flag, decoupled weight decay; Adam state carries a step
  counter. Both reject non-float parameters (`paramCount` accepts only float32/
  float64 parameter tensors).
- **State serialization v1** (`state.go`): named float64 vectors, version-checked,
  foreign versions rejected. Resumed-optimizer equivalence vs uninterrupted
  training is not yet asserted by a dedicated tolerance test (T7.2).
- **Schedulers** (`schedule.go`): Constant, Exponential, StepLR, Linear, Cosine,
  Warmup over a minimal interface (`Step(Optimizer)`, `LastLearningRate`, `Reset`).
  **No scheduler serialization exists** — checkpointing stores only
  `SchedulerStep` + `SchedulerLR` scalars, which cannot reconstruct e.g. a cosine
  schedule's phase or a warmup/decay composition (T7.2/T7.4).

## 6. Distributed inventory (`src/distributed`)

### 6.1 Identity, membership, topology — Supported baseline (E0/E1)

`RunID`/`WorkerID`/`WorldID`, `Membership` with a `MemberState` state machine
(`CanTransition`), `Topology`/`RankIdentity` (node, local rank, world rank), and
`WorkerManager` with caller-driven `Heartbeat`/`CheckStale` (marks stale members
`Failed` after `HeartbeatTimeout`). Structured `Event`/`Logger` observability
exists. Liveness is **poll-based**: no supervisor owns heartbeat checking, restart,
or rejoin (T7.7).

### 6.2 Distributed sampler — Partial (E0)

Deterministic per-epoch sharding by rank. `SetEpoch(epoch)` implements epoch
variation as `Seed = Seed + epoch` — a cumulative mutation, so calling it twice
with the same epoch advances twice, and the sampler's effective seed is not part
of any checkpoint. `DDPTrainer` never calls `SetEpoch` (grep: only tests do).

### 6.3 Collectives — Supported baseline at E1/E2; no E3

- Simulated in-process `CollectiveEngine` (broadcast, all-reduce, all-gather,
  reduce-scatter) — E1 simulation semantics only.
- `NetworkCollectiveEngine` over `TCPTransport`: sequence-numbered, chunked
  (`maxCollectiveChunks`), timeouts via `ResourceLimits`, bounded payloads,
  stale-sequence rejection — proven at **E2 loopback** with 2–3 OS processes
  (`TestMultiProcessNetworkCollectives`, `TestMultiProcessAllReduceOnOneMachine`).
- Semantics for DDP gradient averaging live in `GradientSynchronizer`: gradients
  are divided by **world size**, not by actual global sample/token count (T7.5).
  Loss reporting is better: `DDPTrainer.aggregateLoss` all-reduces
  `[lossSum, batchCount]` and `WeightedLoss` divides sums — but both values are
  cast through float32 payloads, losing integer exactness above 2^24 batches
  and float64 loss precision (finding for T7.5).

### 6.4 DDP trainer — Partial (E2 loopback)

`DDPTrainer` broadcasts parameters from root (`SyncParameters`), synchronizes
gradients through a `CollectiveExecutor`, and aggregates loss as above; proven
with the network engine across two OS processes on loopback. Gaps:

- `DDPConfig.LossScale` is declared and validated (`> 0`) but **never used** in
  the step path — loss scaling is metadata-only today (T7.2).
- `DDPConfig.GradientClipNorm` and `MaxSeqLength` are likewise declared/defaulted
  but clipping is not applied in the DDP step (no `GradientClipper` reference in
  the package); `MaxSeqLength` is not enforced by the trainer.
- No sample/token-weighted gradient scaling; no finite-gradient handling.

### 6.5 Transport and security — Partial (E2 loopback, plaintext tests)

`TCPTransport` security validation is real: plaintext requires explicit
`AllowInsecure`; secure mode requires `TLSPolicyRequired`,
`RequireAndVerifyClientCert`, certificate+key, and a CA file, and rejects
`InsecureSkipVerify`. However, **all multi-process tests run with
`AllowInsecure: true` on loopback**, and the opt-in multi-machine harness config
also uses `AllowInsecure: true`. TLS path therefore has unit-level validation
evidence but no multi-process/multi-host authenticated-run evidence (T7.5).

### 6.6 Sharding — Partial/Metadata-only (E0)

`ShardedStateManager` shards flat float32 parameter/optimizer vectors in-process
(single process, `map[uint32]ShardedStateVector`); `Gather` is bounded by
`MaxGatherElements`; `Restore` builds the next map and swaps under lock
(validate-then-swap, credit where due). `ShardRecoveryLimits.Validate` explicitly
rejects elastic world resize, missing-shard recovery, and replication. This is a
local shard simulation — **not FSDP**; no networked shard execution, no TP/PP/EP
(T7.6). `CheckpointManifest` v1 (run/world/rank, sharding strategy, per-rank shard
ranges, resumable flag, recovery limits) is the versioned gate describing this
state; it validates version and cross-checks the distributed checkpoint version.

### 6.7 Retry, idempotency, process launch — Partial (E0/E2 tests only)

`RetryBudget`, `IdempotencyStore`, `RetryExecutor` (retryable-error classification,
TTL'd idempotency keys) exist as in-process primitives; they are not wired into
collective operation recovery. Process launch exists only as test infrastructure
(workers re-execute the test binary; `runMPWorkers`). There is no production
launcher/supervisor, no elastic membership change, and `cmd/examples/distributed`
is an in-process demo that registers a fabricated peer locally (E0).

## 7. Checkpoint and resume inventory

### 7.1 Single-process training checkpoint (`src/training`) — Partial (E0)

- `Checkpoint` **v2**: epoch, step, learning rate, RNG seed + draw count,
  scheduler step + LR, model `StateDict`, optimizer state bytes, metadata.
  Magic/version-checked; v1 fixtures load through migration-tolerant decode
  (`checkpoint_regression_v1.bin` regression test + fuzz seed corpus).
- `Save` is atomic (temp file + sync + rename); `Load` is size-bounded
  (256 MiB cap) and validates into a fresh object before returning it.
- `ResumeManager.RestoreModel/RestoreOptimizer` rebind state;
  `RestoreSchedulerState` returns only `(step, lr)` scalars (see §5 gap).
- **RNG gap (concrete):** `RestoreRNGState` fast-forwards `rand.Rand` by calling
  `Int63()` draw-count times. `Int63` draws are not equivalent to the actual
  consumption of `Intn`/`Float64`/shuffle calls, so restored streams diverge
  whenever non-`Int63` draws occurred. Meanwhile `src/rng.Generator` +
  `State{Seed, DrawCount}` + `FromState` exist but are **not** what training
  resume uses — two parallel RNG systems (T7.4).
- **Dataloader/sampler gap:** v2 carries no sampler or dataloader state, and
  `data.DataLoader` explicitly stores no cursor ("tidak menyimpan cursor"), so
  resume cannot reproduce the exact next batch (T7.4).
- `nn.LoadStateDict` copies parameters/buffers by name sequentially; a mid-copy
  failure can leave a module partially restored. Atomic restore (validate-all
  then apply-all) is a T7.4 requirement, not current behavior.
- Hygiene: `src/training/checkpoint.go:32` contains a stray non-Indonesian token
  (`"상태"`) inside an Indonesian comment — fix opportunistically in T7.4.

### 7.2 Distributed checkpoint (`src/distributed`) — Partial (E0)

`DistributedCheckpoint` v1 stores flat `[]float32` model/optimizer vectors plus
run/epoch/world/rank/batch/timestamp/dtype and metadata; binary format is
version- and count-checked with a 256 MiB read cap. `CheckpointManager` adds
per-rank files, `LatestBatch`, and dead-worker recovery helpers
(`RecoverFromDeadWorker`, `RecoverForRank`, validated variant). Limitations:
float32-only payloads (float64 models lose precision — see §8), no RNG/scheduler/
sampler state, no cross-rank consistency proof, and recovery is file-based
housekeeping, not collective-level fault tolerance (T7.4/T7.7).

## 8. Supported optimizer / model / dtype / precision combinations

| Combination | Status | Evidence |
|---|---|---|
| SGD / Adam / AdamW × float32 params | Supported baseline | `src/optim` unit tests; rejected otherwise by `paramCount` |
| SGD / Adam / AdamW × float64 params | Supported baseline | same; optimizer state vectors are float64 internally |
| Optimizer × float16/bfloat16 params | **Rejected** | `paramCount` accepts only float32/float64 |
| `nn` modules (Linear/Conv/norms/losses) × float32/float64 | Supported baseline | `isDifferentiable` gate (`nn/contract.go`) |
| `nn`/`transformer` × float16/bfloat16 | **Not executable** | transformer `resolveDType` silently defaults unknown dtypes to float64; interop rows declaring f16/bf16 are metadata-only (T6.0 §3) |
| `OptimizerTrainer`/`TrainLoop` × any `nn.Module` eager tape | Supported baseline | E0 tests incl. cancellation |
| SFT/DPO/PPO/reward trainers × decoder-style forward returning logits | Partial, **float32-logits only** | hard-coded `tensor.Read[float32]` on logits/values in all four trainers |
| `PrecisionPolicy` (fp16/bf16/fp32/fp64) in `src/training` | **Metadata-only hook** | declared cast policy; underlying nn/transformer compute is float32/float64 (T6), so mixed precision training is not executable until T7.2's precondition (TASK_4 compute/gradient dtype support) holds |
| DDP × float32/float64 model params | Partial (E2 loopback) | parameter payloads carry the model dtype; loss aggregation payload is float32 |
| Distributed checkpoint × float64 model | **Precision-losing** | `ModelParams`/`OptimizerParams` are `[]float32` unconditionally |
| Sharded state × float64 | **Precision-losing** | `ShardedStateManager` operates on `[]float32` vectors |

Net: the executable training core today is **float32/float64 eager tape training**
with SGD/Adam/AdamW; every fp16/bf16 or mixed-precision row is declaration-only,
and the distributed/sharded persistence paths silently narrow float64 to float32.

## 9. Claim separation (what may and may not be claimed)

**Training (single-process) — may claim:** callback-driven eager training loops
with SGD/Adam/AdamW and basic schedulers; by-norm gradient clipping; metrics and
cancellation; versioned checkpoint v2 with atomic save, bounded load, optimizer
state, and scalar scheduler/RNG restore; SFT/DPO/PPO-family trainers with internal
gradient accumulation at float32-logits scope.

**Training — may not claim:** unified lifecycle/state machine; exact-resume
reproducibility (RNG fast-forward and missing dataloader/sampler/scheduler state);
mixed-precision execution; early stopping/best-checkpoint; resumable SFT/DPO/PPO
runs.

**Distributed — may claim:** validated identity/membership/topology contracts;
simulated in-process collectives; network collectives and DDP parameter broadcast
+ gradient sync across separate OS processes on loopback (E2, 2–3 workers);
bounded/sequenced network engine; TLS-required transport validation; in-process
shard simulation with explicit recovery limits; checkpoint manifest v1.

**Distributed — may not claim:** multi-host/multi-node production training (E3
absent; harness opt-in, skips in CI, insecure example config); authenticated
multi-process runs (tests use `AllowInsecure`); FSDP/TP/PP/EP; elastic resize or
replication; sample/token-weighted gradient averaging; working loss scaling.

## 10. Gap register (feeds T7.1–T7.9)

| # | Gap | Evidence | Owner |
|---|---|---|---|
| G1 | No trainer lifecycle state machine; graceful stop/restart undefined | no state enum on any trainer | T7.1 |
| G2 | `Config.Seed` not wired to data order; no deterministic validation contract | `training/config.go`, `data.DataLoader` no cursor | T7.1/T7.3 |
| G3 | No clip-by-value, no finite-gradient check/skip-step | `GradientClipper` norm-only | T7.2 |
| G4 | Gradient accumulation only in SFT/DPO/PPO; weighting semantics undeclared | `accumSteps` local to those trainers | T7.2 |
| G5 | No scheduler serialization (step+LR scalars only) | `optim/schedule.go` interface; `training/checkpoint.go` v2 fields | T7.2/T7.4 |
| G6 | RNG restore inexact (`Int63` fast-forward); duplicate RNG systems (`src/rng` unused by resume) | `training/resume.go:111-119` | T7.4 |
| G7 | Checkpoint lacks sampler/dataloader state; exact next-batch resume impossible | `training/checkpoint.go`; `data/loader.go:27-28` | T7.4 |
| G8 | `nn.LoadStateDict` sequential copy → partial restore on failure | `nn/state.go:214+` | T7.4 |
| G9 | DDP `LossScale`/`GradientClipNorm` declared but unused; gradient averaging divides by world size, not samples/tokens; float32 loss-aggregation payload | `distributed/ddp_trainer.go:30-31,63`; `gradient_sync.go`; `aggregateLoss` | T7.2/T7.5 |
| G10 | Sampler `SetEpoch` cumulative seed mutation; never called by `DDPTrainer`; seed not checkpointed | `distributed/sampler.go:173-174` | T7.5 |
| G11 | All E2 tests plaintext loopback; TLS validated but never run authenticated multi-process; E3 harness opt-in + insecure | `multiprocess_worker_test.go:159`; `multimachine_test.go` SKIP | T7.5 |
| G12 | Sharding in-process float32 simulation; elastic/replication/missing-shard recovery explicitly unsupported; distributed checkpoint narrows float64→float32 | `sharded_state.go`; `shard_layout.go:169-170`; `checkpoint.go:38-40` | T7.6/T7.4 |
| G13 | No supervisor: heartbeat poll-based, retry/idempotency unwired to collectives, process launch is test-only | `worker.go:333+`; `retry_policy.go` | T7.7 |
| G14 | No early stopping/best-checkpoint; SFT/DPO/PPO "resumable" claims are comments only; no training/optim benchmarks | §4.1–4.3; bench inventory §1.2 | T7.3/T7.8 |

## 11. Recommended sequencing

T7.1 (lifecycle) and T7.4 (checkpoint semantics) are on the critical path: G1/G2
block deterministic recipes (T7.3), and G5–G8 block trustworthy resume that both
T7.3 acceptance and T7.7 recovery depend on. G9/G10 are prerequisites for honest
DDP semantics in T7.5; G11 requires an authenticated loopback run before any
multi-host claim. G12 keeps FSDP/TP/PP/EP explicitly out of production claims
until networked execution exists. No public-doc claims change in T7.0; any
`DISTRIBUTED.md`/`KNOWN_LIMITATIONS.md` tightening belongs to the sub-task that
closes the corresponding gap.
