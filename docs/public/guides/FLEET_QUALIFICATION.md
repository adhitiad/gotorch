# Fleet Qualification Guide

This guide states exactly what fleet lifecycle behavior has been verified, at which evidence level, and what remains unverified. Fleet support claims must not exceed the rows below.

## Evidence levels

| Level | Meaning | Fleet evidence |
| --- | --- | --- |
| In-process contracts | Service-level tests in one Go test process | Enrollment, deployment, rollout, drain, recovery, and control-plane suites in `src/fleet` |
| Multi-process loopback | Separate operating-system processes on one host over loopback HTTP | `TestQualificationSeparateProcessFlow` (child control-plane server, enroll → deploy → report → rollback → drain → retire across the process boundary) |
| Cross-OS environments | Controller process and operator/worker clients in different OS environments (Windows host ↔ WSL2 guest) over the mirrored loopback network | Full lifecycle driven by `fleetctl` from Windows against a controller binary running in the guest: enroll, deploy, report-ready, second deploy, rollback, drain, release, retire — plus controller kill (client sees connection failure) and restarted-controller recovery. A WSL2 guest is a separate OS/kernel environment on the same physical machine, so this is stronger than single-OS loopback but is **not** separate-machine evidence. |
| Separate-host | Controller and worker processes on different machines | Harness ready (`TestQualificationTwoHostOptIn`, opt-in by environment) plus the runbook below. **Not yet run on separate physical machines; multi-host support is not claimed.** |
| Native platform runs | Test binaries executed on the target OS/architecture | Windows AMD64 locally; Linux AMD64 and Linux ARM64 via the CI native matrix and `CGO_ENABLED=0` cross-builds of `src/fleet` and `cmd/fleetctl` |

## Topology matrix

| Topology | Description | Status |
| --- | --- | --- |
| Local standalone | No controller; services called in-process; inference serving unchanged | Verified (in-process suites; serving never required a fleet controller) |
| Single-host multi-process | Controller and workers are separate processes on one host | Verified over loopback HTTP (separate-process flow test) |
| Cross-OS environments | Controller in one OS environment, operator/worker clients in another (Windows host ↔ WSL2 guest, mirrored loopback) | Verified (full lifecycle + node-loss + restarted-controller recovery) for this environment pair only |
| Multi-host | Controller and workers on separate machines | **Unverified.** Opt-in harness and runbook exist; no separate-machine evidence recorded yet. The cross-OS row above must not be read as multi-host evidence. |
| External scheduler adapter | Container orchestrator or similar driving the same service interfaces | Interface-level only (adapter wiring is application work; no orchestrator is a core dependency) |

## Failure matrix

| Failure | Detection | Fleet response | Evidence |
| --- | --- | --- | --- |
| Worker crash (supervisor reports process dead) | Failure classification `crash` | Bounded re-register permit with backoff; repeated failures quarantine | Classifier and recovery suites |
| Slow worker | Latency above threshold for the configured consecutive samples | Wait with backoff; no restart permit | Classifier suite (single spike stays indeterminate) |
| Network partition | Heartbeat stale and process unreachable/unknown | Classified `partition`, isolated from placement; no recovery permit across the partition | Classifier suite; remote silence is never classified as crash |
| Unhealthy model state | Model unloaded while process alive and worker ready | Quarantine recommendation; recovery permit allowed as re-register | Classifier suite |
| Stale or corrupt advertisement | Report/readiness validation and freshness checks in reconciliation | Excluded from placement before new work; corrupt or incompatible advertisements quarantine | Capability and placement suites |
| Repeated failures | Consecutive-failure threshold per instance | Escalation to quarantine ledger | Recovery suite |
| Drain timeout | Drain deadline with sessions remaining | Explicit policy: fail remaining sessions (recorded + audited) or abort drain and resume service | Drain suite |

## Recovery matrix

| Scenario | Semantics | Limits |
| --- | --- | --- |
| Bad deployment | Rollback transactionally re-applies the last known-good revision | Known-good requires a previously ready deployment |
| Credential expiry | Worker re-enrolls with a fresh bootstrap secret after expiry | Rotation of an expired credential is rejected by design |
| Credential revocation | Operator revocation blocks authentication immediately (provider and fleet record) | Revoke requires the `fleet:revoke` action |
| Worker retry / workflow resume | Operation permits deduplicate by operation ID + payload digest | Bounded ledger evicts only completed operations; transport remains at-least-once |
| Resume checkpoint | Usable only when persisted with no active sessions at capture | Mid-session checkpoints are recorded unsafe and cannot mint permits |
| Controller restart | Desired state survives when the desired store is durable (application-provided); workers re-enroll and reconcile against it | Enrollment and deployment records are in-memory in the reference services and are lost on restart until re-established; this boundary is covered by an explicit restart test |
| Quarantined worker return | Explicit operator approval, or policy path (healthy streak + fresh healthy verdict) | Healthy reports alone never clear quarantine |

## Automated versus operator-required recovery

| Behavior | Automated by the code | Operator action required |
| --- | --- | --- |
| Duplicate enrollment | Identical replay (`request_id` + payload) is idempotent — `already_enrolled`, no new secret, no second record; a new request for an active instance conflicts. Concurrent duplicates enroll exactly once | Deliver the bootstrap secret out-of-band; on reconnect, retry the *identical* enroll request rather than improvising a new one |
| Stale desired/report fencing | Stale generations, stale enrollments, and stale reports are rejected by fencing | Re-read current desired state before acting; do not replay captured requests with old generations |
| Drain timeout | Policy is explicit: `fail_remaining` (recorded + audited) or `abort_drain`; sessions are never terminated silently | Choose the drain-timeout policy before rollout; confirm `drain-progress` reaches zero sessions before release |
| Rollback | Transactional re-apply of the last known-good revision; partial updates never become ready | Trigger rollback/`fleetctl` explicitly and record the generation before/after |
| Failure classification | Crash/slow/partition/unhealthy-model are classified from observer evidence; remote silence is `partition`, never `crash` | Supply liveness evidence (supervisor process state); a partitioned worker gets no recovery permit across the partition |
| Recovery permits | Bounded sliding-window budget with backoff and idempotency keys; operation ledger deduplicates by operation ID + payload digest | Re-register/reconcile the worker; transport stays at-least-once — do not assume exactly-once side effects |
| Quarantine return | Healthy reports alone never clear quarantine | Explicit operator requalification, or the policy path (healthy streak + fresh verdict) |
| Credential revoke/rotate | Revocation blocks authentication immediately; rotated-out secrets are rejected | Issue replacement bootstrap/credentials out-of-band; expired credentials re-enroll rather than rotate |
| Controller restart | Health and worker views answer again as a fresh instance | Re-enroll workers and re-establish deployments: reference records are in-memory; desired state survives only through an application-provided durable store |

## Security qualification

| Control | Verified by |
| --- | --- |
| Mutually authenticated transport option (client certificate required, TLS 1.2+) | mTLS qualification test over the control handler |
| Scoped operator actions per route; rotated-out secrets rejected | Control-plane auth suites |
| Credential revocation takes effect immediately | Revocation qualification test |
| Stale desired generations and stale enrollments rejected | Fencing suites (desired generation, enrollment generation, report freshness) |
| Replay of enroll/recovery operations does not duplicate side effects | Enroll replay and operation-ledger suites |
| Bounded inputs (body size, ledger sizes, rollout bounds) | Oversize-body qualification test and bound suites |

## Two-host runbook (to produce separate-host evidence)

1. On the controller host, start an application that mounts `fleet.ControlPlane.Handler()` behind TLS (client-certificate authentication recommended) with an operator credential carrying the `fleet:*` actions used below.
2. On the operator host, smoke-check reachability:

   ```bash
   export GOTORCH_FLEET_TOKEN='<operator-scoped-credential>'
   go run ./cmd/fleetctl -server https://controller.example:8443 health
   FLEET_QUAL_TWOHOST_URL=https://controller.example:8443 \
   FLEET_QUAL_TWOHOST_TOKEN=$GOTORCH_FLEET_TOKEN \
     go test ./src/fleet/ -run TestQualificationTwoHostOptIn -count=1 -v
   ```

3. Enroll a worker on the remote host (bootstrap secret delivered out-of-band), deploy a signed manifest, report the running revision from the worker credential, then exercise drain, drain-progress to zero, release, a second deployment, and rollback — recording status codes and generation numbers for each step. Retry the identical enroll request (same `request_id` and payload) and confirm `already_enrolled` with no second record; a new enroll request for the same active instance must conflict instead of creating a duplicate.
4. Simulate partition by blocking traffic to the worker host; confirm classification and placement exclusion on the controller, then heal the partition and confirm bounded recovery without duplicate operation effects.
5. Restart the controller process and confirm the recovery boundary in the matrix above (desired state intact via the durable store, re-enrollment required).
6. Record host OS/architecture, Go version, TLS configuration, and the outcome of every step. Only then may the topology matrix row for multi-host be upgraded.

## Platform matrix

| Target | Build evidence | Test execution evidence |
| --- | --- | --- |
| Windows AMD64 | Built locally | Fleet and fleetctl suites run locally |
| Linux AMD64 | `CGO_ENABLED=0` cross-build locally | Native execution via CI matrix |
| Linux ARM64 | `CGO_ENABLED=0` cross-build locally | Native execution via CI matrix |

Cross-build success alone is not presented as native execution evidence; the CI matrix is the native source of truth.

## Known limitations

- Reference services keep enrollments, deployment records, drain state, and quarantine records in memory. Durable stores are application wiring behind the same interfaces.
- The control handler does not terminate TLS itself; serving it behind authenticated TLS is the application's responsibility.
- Multi-host operation remains unverified until the runbook above has been executed on two machines and its evidence recorded here.
