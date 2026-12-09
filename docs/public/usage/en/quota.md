# `quota` package

> Status: `Experimental` · Import: `github.com/adhitiad/gotorch/src/quota`

## Summary

The quota package enforces per-tenant resource budgets with transactional multi-dimension reservations: requests, concurrency, tokens, queue, memory bytes, mapped bytes, KV-cache bytes, documents, and tool calls. Limits combine in-flight gauges, fixed windows, and token buckets. Tenants always come from the authenticated principal in the context.

## Usage

```go
package main

import (
	"context"
	"fmt"
	"time"

	"github.com/adhitiad/gotorch/src/identity"
	"github.com/adhitiad/gotorch/src/quota"
)

func main() {
	manager, err := quota.NewManager(quota.Config{
		Default: quota.Budget{Limits: map[quota.Dimension]quota.DimensionLimit{
			quota.DimensionRequests:    {WindowLimit: 100, Window: time.Minute},
			quota.DimensionConcurrency: {MaxInFlight: 8},
		}},
	})
	if err != nil {
		panic(err)
	}
	p := identity.Principal{
		Kind:       identity.PrincipalClient,
		ID:         "key-1",
		TenantID:   "tenant-a",
		AuthMethod: identity.AuthAPIKey,
	}
	ctx, err := identity.WithPrincipal(context.Background(), p)
	if err != nil {
		panic(err)
	}
	res, err := manager.Reserve(ctx, map[quota.Dimension]int64{
		quota.DimensionRequests:    1,
		quota.DimensionConcurrency: 1,
	}, quota.ReserveOptions{IdempotencyKey: "req-1"})
	if err != nil {
		panic(err)
	}
	defer res.Release()
	fmt.Println(manager.Usage("tenant-a").Gauge[quota.DimensionConcurrency]) // 1
}
```

## Contracts

- Reservations are atomic across dimensions: if any dimension exceeds its limit, nothing is charged for any dimension.
- Gauge costs return on `Release` or lease expiry. Window and token-bucket consumption stays recorded until the window ends, so retries cannot replay the same allowance.
- Reusing an idempotency key for the same tenant returns the same reservation without charging window or rate dimensions again; the same key with different costs or a different bypass option is rejected.
- Rejection returns `*quota.ExceededError` with the dimension, limit, and retry guidance. It matches both `quota.ErrQuotaExceeded` and `errs.ErrResourceExhausted`.
- `BypassLimits` (operator override) fails closed: it requires a configured authz engine to allow the quota override action, and bypassed costs are still recorded in `Usage`.
- `WithReservation` releases the reservation when the wrapped function returns, fails, or the context is cancelled. `ReserveMemory` composes the tenant memory-bytes budget with the global memory budget transactionally.

## Limitations

- Experimental: the inference scheduler enforces budgets when its quota manager is configured with an authenticated principal in context; gateway HTTP requests still use the gateway tenant limiter. An empty default budget means unlimited and must be chosen deliberately by the operator.
- State is in-memory per `Manager` instance. Enforcing one budget across multiple processes requires a shared backend at the integration layer.

## See also

- [`identity` package](identity.md) · [`authz` package](authz.md) · [`memory` package](memory.md)
