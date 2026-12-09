# `audit` package

> Status: `Experimental` · Import: `github.com/adhitiad/gotorch/src/audit`

## Summary

The audit package stores structured security audit records with a hash chain: authorization decisions, quota rejections, artifact access, authentication failures, and administrative actions. Retention is bounded, integrity is verifiable over the retained suffix anchored at the last evicted hash, and exports are JSON Lines snapshots.

## Usage

```go
package main

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/audit"
	"github.com/adhitiad/gotorch/src/authz"
	"github.com/adhitiad/gotorch/src/identity"
)

func main() {
	ctx := context.Background()
	store, err := audit.NewStore(audit.Config{})
	if err != nil {
		panic(err)
	}
	engine, err := authz.NewEngineWithOptions(authz.Policy{Version: 1, Rules: []authz.Rule{{
		Effect:  authz.EffectAllow,
		Actions: []authz.Action{authz.ActionDocumentRead},
	}}}, authz.EngineOptions{Recorder: store})
	if err != nil {
		panic(err)
	}
	p := identity.Principal{
		Kind:       identity.PrincipalClient,
		ID:         "key-1",
		TenantID:   "tenant-a",
		AuthMethod: identity.AuthAPIKey,
	}
	res := authz.Resource{
		Kind:  authz.ResourceDocument,
		ID:    "doc-1",
		Owner: identity.ResourceOwner{TenantID: "tenant-a"},
	}
	_ = engine.Evaluate(p, authz.ActionDocumentRead, res)
	if err := store.Verify(ctx); err != nil {
		panic(err)
	}
	fmt.Println(store.Head().Retained) // 1
}
```

## Contracts

- Every record is hash-chained to its predecessor. `Verify` detects altered content, deleted middle records, and reordering within the retained set.
- Retention is a bounded FIFO ring. The anchor hash of the last evicted record keeps the retained suffix fully verifiable; export regularly before eviction passes your retention needs.
- Appends are idempotent per event ID within the retention window when the replayed content is identical: a replay returns the stored record without duplicating it. Reusing an event ID with different content is rejected as a conflict instead of silently returning the old record.
- Decision records carry a `DecisionRef` (policy version, reason code, rule index). `ExplainDecision` renders it as one sentence using only fixed reason text, never request, resource, or principal values.
- `RecordDecision` sanitizes invalid action, resource, or actor fields so a rejection is still recorded. A cross-tenant decision is filed under the resource tenant with the actor tenant preserved in details.
- Records never contain prompts, document content, tool output, secrets, or secret hashes. Detail fields are bounded metadata only.
- Built-in recorders wire authz decisions, quota rejections, and credential lifecycle events into the store; the gateway audit sink can be bridged with `GatewayAuditSink`.

## Limitations

- Experimental: state is in-memory and bounded. Durable persistence, signing with a held key, and external anchoring of the head hash are application responsibilities through export.
- A hash chain alone cannot detect tail truncation; compare `Head` against your last exported anchor on a schedule.

## See also

- [`authz` package](authz.md) · [`quota` package](quota.md) · [`credential` package](credential.md) · [`metering` package](metering.md)
