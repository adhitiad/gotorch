# `identity` package

> Status: `Experimental` · Import: `github.com/adhitiad/gotorch/src/identity`

## Summary

The identity package defines the trusted identity contract for multi-tenant governance : `TenantID`, `Principal`, `ServiceIdentity`, `ResourceOwner`, and `RequestContext`, plus validated propagation through `context.Context`. It performs no authentication itself; values must be minted by a trusted authentication boundary.

## Usage

```go
package main

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/identity"
)

func main() {
	ctx := context.Background()
	p := identity.Principal{
		Kind:       identity.PrincipalClient,
		ID:         "key-1",
		TenantID:   "tenant-a",
		Roles:      []identity.Role{identity.RoleReader},
		AuthMethod: identity.AuthAPIKey,
	}
	ctx, err := identity.WithPrincipal(ctx, p)
	if err != nil {
		panic(err)
	}
	got, err := identity.RequirePrincipal(ctx)
	if err != nil {
		panic(err)
	}
	fmt.Println(got.ID, got.TenantID) // key-1 tenant-a
}
```

## Contracts

- A principal is only ever created by a trusted boundary: a credential authenticator, a verified peer, or trusted in-process application code. Identity is never taken from request bodies, unauthenticated headers, document content, or model output.
- `TenantID` is required for every principal kind except `PrincipalLocal`, whose empty tenant matches no tenant resource unless a policy explicitly allows cross-tenant access.
- Identifiers are bounded (128 bytes, 256 for worker/run IDs), must be valid UTF-8, and must not contain control characters or surrounding spaces.
- `WithPrincipal` and `WithRequestContext` validate on insert and store a copy. `RequirePrincipal` returns `errs.ErrUnauthenticated` when no valid principal is present.
- `ResourceOwner` always names exactly one tenant, plus the owning principal or service when known.

## Limitations

- Experimental: gateway, registry, RAG, workflow, inference scheduler, generation, and gateway routing enforce these types when an authenticated principal is present; without one, local in-process mode keeps legacy behavior.
- No credential storage, rotation, or revocation store. Expiry fields record bounds only.

## See also

- [`authz` package](authz.md) · [`errs` package](errs.md) · [Tenant governance guide](../../guides/TENANT_GOVERNANCE.md)
