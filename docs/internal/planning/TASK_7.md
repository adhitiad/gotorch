# TASK 7 — Advanced Training & Distributed Learning

> **Status:** Planned
> **Target branch:** `main`
> **Related published contracts:** `NEURAL_NETWORKS.md`, `AUTOGRAD_API.md`, `DISTRIBUTED.md`, `CORE_CONTRACTS.md`, `KNOWN_LIMITATIONS.md`
> **Dependencies:** TASK_4 numerical/autograd guarantees; TASK_5 execution planning; TASK_6 model execution; TASK_8 data pipeline.

## 1. Objective

Build a reliable training system for single-process, multi-process, and eventually multi-node workloads. Make training behavior reproducible, resource-bounded, checkpointable, and numerically verifiable.

The main branch already has neural-network modules, SGD/Adam/AdamW and scheduler APIs, autograd contracts, data-loader primitives, network collective APIs, process-level integration coverage, and checkpoint/manifest foundations. However, the published limitations explicitly distinguish in-process/reference collective behavior from production deployment guarantees; experimental sharded state is not equivalent to production FSDP. TASK_7 must close these gaps without overstating existing distributed capability.

## 2. Scope boundaries

- Training loop/optimizer semantics are separate from model architectures (TASK_6).
- Distributed training must use the existing local/remote collective boundary; local tensor operations must remain network-free.
- DDP/FSDP/tensor/pipeline/expert parallelism are separate capabilities with separate acceptance criteria.
- Authentication, transport, checkpoint consistency, and recovery are correctness requirements, not optional enhancements.
- Do not advertise production multi-node training until real multi-host tests pass.

## 3. Work breakdown

### T7.0 — Training and distributed baseline audit

- [ ] Audit `src/training`, `src/optim`, `src/nn`, `src/autograd`, `src/distributed`, `src/checkpoint` (if present), and examples.
- [ ] Inventory trainers, loops, losses, evaluation, schedulers, gradient accumulation, checkpoint/resume, DDP, sharding, collectives, and process launch.
- [ ] Distinguish unit simulations, in-process collectives, loopback multi-process tests, and real multi-host deployments.
- [ ] Record supported optimizer/model/dtype/precision combinations.
- [ ] Identify gaps in RNG, dataloader state, optimizer state, scheduler state, and atomic checkpoint restore.

**Acceptance:** training and distributed claims have separate evidence and do not infer production capability from package existence.

### T7.1 — Unified trainer lifecycle

- [ ] Define trainer state machine: initialized, training, evaluating, checkpointing, completed, cancelled, failed, and closed.
- [ ] Define epoch/step/batch progress and context cancellation.
- [ ] Integrate module train/eval state, optimizer, scheduler, loss, gradient zeroing, and clipping.
- [ ] Add callbacks/hooks with bounded and documented execution semantics.
- [ ] Support deterministic validation/evaluation paths.
- [ ] Define graceful stop and restart behavior.

**Acceptance:** trainer lifecycle tests verify all transitions, cancellation, errors, and cleanup.

### T7.2 — Optimizer and numerical training policies

- [ ] Audit SGD, Adam, AdamW, scheduler, weight decay, step counters, and optimizer serialization.
- [ ] Add gradient clipping by value/norm and finite-gradient checks.
- [ ] Add gradient accumulation with exact sample/token weighting semantics.
- [ ] Add mixed-precision training policy only when TASK_4 compute/gradient dtype support exists.
- [ ] Implement loss scaling and overflow/skip-step semantics where needed.
- [ ] Define deterministic optimizer update tolerance and state migration.

**Acceptance:** optimizer updates match analytical/reference fixtures; resumed optimizer state matches uninterrupted training within declared tolerance.

### T7.3 — Training recipes and evaluation

- [ ] Define reusable SFT/training configuration and dataset/collator bindings.
- [ ] Add metric aggregation and streaming evaluation.
- [ ] Add early stopping and best-checkpoint policy with explicit metric direction.
- [ ] Add reproducible recipes for a small MLP and one supported Transformer from TASK_6.
- [ ] Add model/optimizer/scheduler/RNG/data state integration.
- [ ] Keep DPO, reward modeling, and PPO/RL trainers as separately gated capabilities.

**Acceptance:** each published recipe is deterministic on a small fixture and verifies expected loss/metric direction plus save/resume.

### T7.4 — Checkpoint and recovery semantics

- [ ] Define versioned full training checkpoint manifest.
- [ ] Include model, optimizer, scheduler, RNG, epoch/step, sampler/dataloader state, distributed identity, shard layout, and compatibility metadata as applicable.
- [ ] Write checkpoints atomically with bounded reads and integrity verification.
- [ ] Validate checkpoint before mutating in-memory training state.
- [ ] Define rollback behavior for partial writes and failed restore.
- [ ] Add migration support or explicit rejection for older/incompatible schemas.
- [ ] Verify resume against uninterrupted reference training.

**Acceptance:** corrupt, incomplete, unsupported, or mismatched checkpoints fail safely without partially restoring trainer state.

### T7.5 — Distributed data-parallel training

- [ ] Validate coordinator/worker identity and membership lifecycle.
- [ ] Implement authenticated transport configuration for remote worker control.
- [ ] Use deterministic distributed sampler/sharding and record its epoch/seed.
- [ ] Implement DDP gradient synchronization using declared collective operations.
- [ ] Define average/sum semantics and gradient scaling by actual sample/token counts.
- [ ] Validate collective ordering, world/rank mismatch, timeouts, cancellation, bounded payloads, and retries.
- [ ] Add real multi-process training tests with separate OS processes.

**Acceptance:** single-process and multi-process runs converge within declared tolerance and tests cover worker disconnect/failure. Multi-host support remains unclaimed until tested on separate hosts.

### T7.6 — Sharded training and model parallelism

- [ ] Audit existing ShardedStateManager; distinguish local shard simulation from networked shard execution.
- [ ] Define shard layouts, ownership, optimizer state partitioning, gather/reduce-scatter, and version semantics.
- [ ] Implement parameter/optimizer-state sharding with bounded all-gather and checkpoint.
- [ ] Design Tensor Parallelism, Pipeline Parallelism, and Expert Parallelism as independent strategies.
- [ ] Define pipeline microbatch scheduling, activation lifetime, stage failure, and synchronization.
- [ ] Add topology and device placement constraints.
- [ ] Validate model equivalence across unsharded and sharded execution.

**Acceptance:** each strategy has actual distributed execution tests; an in-process shard manager alone cannot be marked production FSDP/TP/PP/EP.

### T7.7 — Fault tolerance and elastic operations

- [ ] Define worker failure detection and heartbeat policy.
- [ ] Define retry/idempotency and operation sequence recovery.
- [ ] Define restart/rejoin and world-size change compatibility.
- [ ] Implement checkpoint-based recovery under documented limits.
- [ ] Add network partition, duplicate message, stale membership, coordinator restart, and partial collective tests.
- [ ] Add resource limits and cleanup for failed workers.

**Acceptance:** recovery behavior is deterministic and bounded; unsupported elastic scenarios fail explicitly.

### T7.8 — Reinforcement and preference training

- [ ] Define preference/reward sample schemas and validated collators.
- [ ] Implement DPO only after log-probability and optimizer correctness is validated.
- [ ] Implement reward model training/evaluation with held-out fixtures.
- [ ] Consider PPO/RLHF only after policy sampling, reward, value estimation, clipping, and checkpoint stability.
- [ ] Add reproducible seeds, KL metrics, reward metrics, and failure diagnostics.
- [ ] Keep external environments and simulators behind explicit adapters.

**Acceptance:** each algorithm has mathematical reference tests, stable training recipes, and clearly declared limitations.

### T7.9 — Benchmark, security, and documentation

- [ ] Benchmark samples/tokens per second, time-to-train, memory, communication overhead, scaling efficiency, and recovery time.
- [ ] Separate model compute time from data wait and communication wait.
- [ ] Audit transport authentication, checkpoint file limits, worker inputs, and training artifact exposure.
- [ ] Update distributed/training API docs and supported-topology matrix.
- [ ] Publish examples only after CI can reproduce them.

**Acceptance:** every training/distributed support row has correctness, performance, and environment evidence.

## 4. Dependencies

TASK_7 depends on TASK_4 autograd/numerical correctness, TASK_5 schedule/runtime integration, TASK_6 model support, and TASK_8 deterministic data loading. It feeds TASK_9 serving/checkpoints and TASK_12 competitive benchmarks.

## 5. Definition of Done

- [ ] Single-process training is reproducible and checkpointable.
- [ ] DDP works across actual processes with authenticated transport when remote.
- [ ] Sharded or model-parallel capabilities have separate topology-specific tests.
- [ ] Cancellation, recovery, retries, and checkpoint restore are bounded and safe.
- [ ] Optimizer/precision semantics are numerically verified.
- [ ] Multi-host production support is not claimed without multi-host evidence.

## 6. Progress

| Area                  | Main baseline                              | Required gap closure                          |
| --------------------- | ------------------------------------------ | --------------------------------------------- |
| Optimizers/schedulers | Documented SGD/Adam/AdamW and schedules    | Broader tests, clipping, AMP policy           |
| Trainer lifecycle     | Audit required                             | Unified lifecycle and recipes                 |
| Checkpoint manifests  | Versioned checkpoint foundation            | Full training state/resume validation         |
| Network collectives   | Public network collective API              | Deployment-grade auth/order/recovery evidence |
| DDP                   | Trainer/collective integration foundations | Real multi-process and multi-host proof       |
| Sharded state         | Experimental in-process reference          | Distributed shard ownership and recovery      |
| TP/PP/EP              | Planned                                    | Separate executable strategies                |
| DPO/RL                | Partial/plan by algorithm                  | Algorithm-specific correctness gates          |

**Guardrail:** distributed architecture and a passing in-process collective test do not prove production distributed training.
