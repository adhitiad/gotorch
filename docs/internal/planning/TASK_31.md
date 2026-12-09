# TASK 31 — Multi-Host Distributed Runtime & Fleet Qualification

> **Status:** Planned — documentation and acceptance specification only; no physical multi-host qualification is claimed.
> **Priority:** P1
> **Target branch:** \`main\`
> **Related:** [TASK.md](TASK.md) §3.2 · [TASK_17.md](TASK_17.md) · [TASK_18.md](TASK_18.md) · [TASK_23.md](TASK_23.md) · [TASK_25.md](TASK_25.md)

## 1. Problem statement

GoTorch already has distributed identity/transport/collective components, TCP/mTLS paths, DDP foundations, an inference gateway, and worker-fleet lifecycle code. Existing loopback, WSL2, synthetic, or multiple-process tests on one machine do not prove that separate physical hosts can securely communicate, execute, recover, and be orchestrated as a fleet.

TASK_25 explicitly leaves separate-host qualification open in P21-008, P22-005, and P27-008. This workstream closes those evidence gaps without claiming a general production cluster beyond the tested topology and failure model.

## 2. Goals

- Verify distributed runtime behavior between independent physical machines.
- Qualify remote worker authentication and transport security.
- Exercise gateway routing and model/runtime integration across host boundaries.
- Test collective execution, checkpoint/recovery, and bounded failure handling.
- Qualify fleet enrollment, drain, rollout, and recovery on the declared topology.
- Publish a support matrix that distinguishes implemented code from tested deployment scope.

## 3. Checklist

### T31.0 — Audit existing distributed implementation and open gates

- [ ] Map worker identity, run/rank/world metadata, transport, collective operations, DDP, gateway, and fleet lifecycle to source and tests.
- [ ] Re-read TASK_17, TASK_18, TASK_23, and TASK_25 open-gate evidence.
- [ ] Separate unit, loopback, same-host multi-process, VM/WSL2, and independent physical-host evidence.
- [ ] Define the minimum topology, operating systems, network conditions, and hardware needed for qualification.
- [ ] Do not create duplicate implementations where an existing component only needs integration or stronger tests.

### T31.1 — Independent-host test environment

- [ ] Provision at least two independently addressable physical hosts.
- [ ] Record host identity, OS/architecture, Go version, network topology, firewall rules, and clock assumptions.
- [ ] Ensure tests do not route through loopback or silently fall back to same-host execution.
- [ ] Automate setup/teardown where safe and keep credentials outside the repository.
- [ ] Define repeatable test commands and retain redacted logs/artifacts.

### T31.2 — Remote worker security and transport

- [ ] Verify mutual authentication and peer identity on independent hosts.
- [ ] Verify certificate validation, expiry, rotation/revocation behavior, and trust configuration.
- [ ] Verify authorization for worker registration, control, and task execution.
- [ ] Test deadlines, cancellation, bounded payloads, replay/idempotency assumptions, and retry budgets.
- [ ] Verify secrets and sensitive payloads are not written to logs or error messages.

### T31.3 — Gateway and distributed inference integration

- [ ] Route a request from one host to a worker on another host using the declared worker/model identity.
- [ ] Verify model revision and capability matching before dispatch.
- [ ] Test streaming, backpressure, cancellation, timeout, and remote worker disconnect.
- [ ] Verify that gateway errors preserve request/worker context without leaking secrets.
- [ ] Record whether the tested flow is inference-only; do not infer distributed training support from it.

### T31.4 — Collective and distributed training qualification

- [ ] Run supported collectives across independent hosts with deterministic fixtures.
- [ ] Verify rank/world/run identity, collective ordering, shape/dtype agreement, and timeout behavior.
- [ ] Exercise DDP synchronization for a bounded model/workload if the implementation claims that scope.
- [ ] Test worker loss, network partition, slow worker, and collective cancellation.
- [ ] Verify checkpoint contents and resume consistency for the declared optimizer/model/training state.
- [ ] Document unsupported elastic membership or coordinator behavior rather than implying it exists.

### T31.5 — Fleet lifecycle and recovery

- [ ] Enroll and authenticate a remote worker.
- [ ] Verify desired-state reconciliation, drain, rollout, rollback, and worker removal where implemented.
- [ ] Test process crash, host loss, reconnect, stale worker lease, and duplicate enrollment.
- [ ] Verify idempotent control operations and bounded retries.
- [ ] Record which recovery behaviors are automated and which require operator action.

### T31.6 — Reliability, performance, and security evidence

- [ ] Measure network latency/throughput, request latency, collective duration, recovery time, and resource usage.
- [ ] Run repeated trials and report failures as well as successful runs.
- [ ] Test supported OS/network configurations without generalizing beyond the tested matrix.
- [ ] Review threat assumptions, firewall exposure, certificate handling, and operational procedures.
- [ ] Store logs and test artifacts with secrets and personal data removed.

### T31.7 — Close the existing qualification gates

- [ ] Close P21-008 only with separate-host gateway and remote-worker security evidence.
- [ ] Close P22-005 only with separate-host end-to-end runtime integration evidence.
- [ ] Close P27-008 only with separate-host fleet lifecycle evidence.
- [ ] Obtain the owner sign-off required by P22-008 after technical evidence is complete.
- [ ] Update TASK_17, TASK_18, TASK_23, TASK_25, and the canonical crosswalk consistently.

## 4. Non-goals

- Treating loopback or same-host multi-process tests as physical multi-host proof.
- Claiming elastic cluster membership, automatic failover coordination, or exactly-once delivery without implementation and tests.
- Treating gateway inference as proof of distributed training.
- Adding cloud infrastructure or paid services as mandatory dependencies.
- Claiming production readiness beyond the exact tested topology and failure model.

## 5. Exit criteria

- Independent physical hosts communicate using the declared authenticated transport.
- Gateway and/or collective flows pass on the declared topology with repeatable evidence.
- Failure, timeout, cancellation, and recovery behavior match documented contracts.
- Fleet lifecycle claims are limited to exercised operations.
- P21-008, P22-005, and P27-008 are closed only with their own evidence; P22-008 receives explicit owner sign-off.
- Public support and security documentation states the tested topology and remaining limitations.

## 6. Evidence record

Record host inventory (non-sensitive), topology, OS/architecture, Go version, commit SHA, certificates/trust method without secret material, commands, test run IDs, logs, network conditions, repeated-trial outcomes, and gate sign-off.

Committing this plan does not qualify distributed multi-host execution.
