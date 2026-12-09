# `fleet` package

> Status: `Experimental` · Import: `github.com/adhitiad/gotorch/src/fleet`

## Summary

The fleet package defines the worker fleet control-plane contract: cluster, worker-group, and instance topology; the desired state an operator declares; and the observed state a worker reports. Desired and observed state are distinct, schema-versioned types. A pure `Plan` function turns their difference into typed, deterministic, idempotent actions with an explicit owner, deadline, and retry budget. The package has no network code: it does not enroll workers, contact remote hosts, or execute commands.

## Usage

```go
package main

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/fleet"
)

func main() {
	ctx := context.Background()
	store, err := fleet.NewStore(fleet.StoreOptions{})
	if err != nil {
		panic(err)
	}
	desired := fleet.DesiredState{
		SchemaVersion: fleet.SchemaVersion,
		ClusterID:     "cluster-a",
		Generation:    1,
		Groups: []fleet.DesiredGroup{{
			GroupID:  "inference",
			Replicas: 2,
			Revision: fleet.Revision{BinaryVersion: "v1.2.3", ConfigRevision: "cfg-7"},
		}},
	}
	if _, err := store.PutDesired(ctx, desired); err != nil {
		panic(err)
	}
	drifted := fleet.ObservedState{
		SchemaVersion: fleet.SchemaVersion,
		ClusterID:     "cluster-a",
		GroupID:       "inference",
		InstanceID:    "worker-1",
		Generation:    1,
		Sequence:      1,
		Revision:      fleet.Revision{BinaryVersion: "v1.2.3", ConfigRevision: "cfg-6"},
		Lifecycle:     fleet.LifecycleActive,
	}
	if _, err := store.ReportObserved(ctx, drifted); err != nil {
		panic(err)
	}
	actions, err := fleet.Plan(desired, store.ListObserved("cluster-a"), fleet.DefaultReconcilePolicy("controller-1"))
	if err != nil {
		panic(err)
	}
	for _, action := range actions {
		fmt.Println(action.Kind) // create_instance, then update_instance
	}
}
```

## Contracts

- Desired state is written by an operator or controller; observed state is only a worker's report of the exact binary, configuration, and model revisions it runs. Health is never inferred from registration alone.
- Desired `Generation` is monotone and acts as a fencing token: a lower generation is stale, the same generation with different content is a conflict, and replaying identical content is idempotent. Observed reports carry a per-instance monotone `Sequence` with the same stale/conflict rules.
- Lifecycle is a closed set (`pending`, `active`, `draining`, `quarantined`, `failed`, `retired`) with an explicit transition table; `retired` is terminal and rejoining always passes through `pending`.
- `Plan` is pure and deterministic. Missing slots produce `create_instance`, drifted active or pending instances produce `update_instance`, drifted draining/quarantined/failed instances produce `hold_instance` instead of a forced update, and excess or removed-group instances produce `retire_instance` (worst lifecycle state first). Every action carries a stable idempotency key, the policy deadline, and the retry budget.
- Retry policy is bounded and validated: attempts are capped, backoff doubles up to a maximum without overflow, and action deadlines are capped. Idempotency keys make re-running an action safe; they do not claim exactly-once network delivery.
- Schema version 1 bounds groups, replicas, model references, observed inputs, and produced actions. Exceeding a bound fails closed with a resource error rather than a partial plan.
- The in-memory `Store` is a per-process reference, not persistence. Local serving never requires a fleet controller.
- Enrollment exchanges a scoped bootstrap secret (`fleet:enroll`, bound to one instance and tenant) for a short-lived worker credential (`fleet:report`) only when the group is present in desired state, the trust domain maps to that tenant, and the expected generation matches. Duplicate, stale, conflicting, revoked, rotated-out, and unauthenticated attempts fail closed and are audited without secrets. A request ID makes retries idempotent and never reissues a secret.
- Workers re-authenticate with `AuthenticateWorker`. Rotation returns a new secret and rejects the rotated-out one; revocation requires an operator credential carrying `fleet:revoke`; expired worker credentials enroll again through a fresh bootstrap secret.
- Capability reconciliation compares a worker advertisement against the immutable registry manifest for its exact model revision: architecture, tokenizer, dtype, declared quantization, required operators and features, context limit, and runtime version (dotted numeric, such as `1.2.0`). Unknown revisions fail closed.
- Readiness keeps four dimensions separate: process liveness, worker readiness, per-revision model readiness, and draining. A worker is placement-eligible only when its capability is compatible and every dimension is ready and fresh. Stale reports and snapshots are excluded without quarantine.
- Incompatible, corrupt, or identity-mismatched advertisements are quarantined in a ledger. Quarantine never clears automatically on a later compatible report; requalification is an explicit clear by the operator layer.
- Placement adds the query (model revision, platform, context, memory, quantization, required operators and dtypes) and an optional application policy on top of the verdict. A policy error fails the placement query rather than allowing placement.
- Deployment manifests are versioned and signed (Ed25519 over a canonical digest, verified against registry trust roots; rotation and revocation follow trust-root entries). A manifest references binary, configuration, and model revisions only; it never carries inline configuration or secrets.
- Applying a deployment is transactional at the control plane: structure, signature, desired-state group, and preflight (API version, platform, runtime version, memory/context resources, registry model revisions) must all pass before desired state advances. Any failure leaves desired state and deployment history unchanged.
- A deployment stays pending until every desired instance reports the exact revision at the applied generation; partial updates never become ready. The last ready deployment remains recorded as known-good, and rollback is an explicit transactional re-apply of that revision.
- Rolling updates are bounded by explicit surge and unavailable counts: a step never exceeds replicas+surge total instances and never drains below the availability floor. With zero unavailable, drains wait until surge replacements are ready.
- Starting a drain stops new admissions for that instance before any session is drained; placement excludes draining instances.
- Drain deadlines are explicit: on timeout the policy either fails the remaining sessions with the count recorded and audited, or aborts the drain and returns the instance to service. Sessions are never terminated silently.
- Model and KV-cache references are released only after session cleanup is confirmed (drained, or terminated-then-confirmed-clean). Earlier release attempts fail closed.
- Failure classification distinguishes crash, slow worker, network partition, unhealthy model state, and indeterminate evidence. Remote silence is classified as partition, not crash, unless a supervisor reports the process dead.
- Repeated failures escalate to quarantine after a configurable consecutive threshold. Quarantine clears only through explicit operator approval or the policy path (fresh healthy verdicts meeting the configured streak); healthy reports alone never clear it silently.
- Recovery is budgeted: permits carry attempt number, backoff, and a stable idempotency key within a sliding window, and exhausted budgets fail closed. Partitioned instances receive no recovery permit across the partition.
- Operation permits are idempotent by operation ID plus payload digest within a bounded ledger that evicts only completed operations. Transports remain at-least-once: this prevents duplicate side effects for repeated IDs; it does not claim exactly-once delivery.
- Resume checkpoints are usable only when persisted with no active sessions at capture time. Unsafe checkpoints cannot mint a recovery permit.
- The fleet control plane is a separate authenticated HTTP API (`/fleet/v1`) from inference data-plane routes. Every operation except health requires a scoped operator credential action (`fleet:inspect`, `fleet:configure`, `fleet:enroll`, `fleet:deploy`, `fleet:rollback`, `fleet:drain`, `fleet:retire`, `fleet:requalify`); rotated-out secrets are rejected, bodies are size-bounded, and unknown JSON fields are refused.
- There is no remote-shell operation: enroll, configure, deploy, drain, release, retire, rollback, and requalify are typed calls into the same fleet services, and the `fleetctl` CLI speaks only this API.

## Limitations

- Experimental: enrollment and deployment run in-process with in-memory records. Worker-side execution of rollout actions (creating processes, fetching and applying revisions) is performed by the application executor; fleet coordinates the bounds, drain state, and release gate, while the runtime layer unloads models and resets KV cache once a release is recorded. Unsigned deployment manifests are accepted only when the explicit local allow-unsigned mode is enabled. Authenticated transport (including peer certificate authentication), durable enrollment storage, deployment application, rolling rollout execution, and durable controller storage are separate layers built on top of this contract.
- Gateway capability descriptors do not yet carry dtype, runtime version, or feature fields, so an adapter that fills a fleet report from worker runtime introspection is required before fleet placement can govern gateway workers. Manifest sources backed by a durable registry are application wiring; the in-memory map source is a local reference. Fleet lifecycle state does not replace gateway model readiness or distributed collective membership.
- Classification quality depends on observer evidence (heartbeat age, reachability, latency samples, process state). The coordinator is in-memory and does not itself restart processes or fence partitioned workers in the gateway until the application executor wires it in. Serving the control handler (listener, TLS termination) is application wiring; enroll responses carry a one-time worker secret and must only traverse authenticated TLS channels.
- Local standalone operation needs no control plane at all: the same services are callable in-process, and inference serving works without any fleet controller. External schedulers (for example a container orchestrator) are optional adapters that implement the same service interfaces (desired store, manifest source, placement policy) around this contract; core lifecycle semantics do not depend on them.

## See also

- [`gateway` package](gateway.md) · [`distributed` package](distributed.md) · [`registry` package](registry.md) · [`credential` package](credential.md) · [Fleet qualification guide](../../guides/FLEET_QUALIFICATION.md)
