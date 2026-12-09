# `authz` package

> Status: `Experimental` · Import: `github.com/adhitiad/gotorch/src/authz`

## Summary

The authz package evaluates versioned, deny-by-default authorization policies over typed actions and resources . It combines `identity.Principal` values with `Resource` values carrying a tenant owner, applies role- and attribute-based rules, and adds a bounded decision cache with explicit invalidation.

## Usage

```go
package main

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/authz"
	"github.com/adhitiad/gotorch/src/identity"
)

func main() {
	engine, err := authz.NewEngine(authz.Policy{
		Version: 1,
		Rules: []authz.Rule{{
			Effect:  authz.EffectAllow,
			Actions: []authz.Action{authz.ActionDocumentRead},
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
	res := authz.Resource{
		Kind:  authz.ResourceDocument,
		ID:    "doc-1",
		Owner: identity.ResourceOwner{TenantID: "tenant-a"},
	}
	fmt.Println(engine.Evaluate(p, authz.ActionDocumentRead, res).Allowed) // true
}
```

## Contracts

- Deny by default: no matching allow rule means denied. A matching deny rule always wins over any allow rule.
- Cross-tenant gate: a rule never matches a principal whose tenant differs from the resource owner's tenant, unless the rule sets `CrossTenant: true` explicitly.
- Expired or unauthenticated principals are denied before any rule runs. Invalid actions and resources are denied with stable reason codes.
- `UpdatePolicy` atomically swaps the policy snapshot and clears the decision cache. `InvalidateTenant` drops cached decisions for one tenant.
- Model output cannot add capabilities: evaluation accepts no caller-supplied permissions beyond the authenticated principal, and resource attributes cannot grant a principal a role it does not hold.
- `AuthorizeContext` reads the principal from the context with `identity.RequirePrincipal`; call it before reading protected data or allocating expensive resources.

## Limitations

- Experimental: evaluation only. The quota manager consults it for operator overrides; per-endpoint HTTP policy wiring remains follow-up work.
- Policies are in-memory values. File formats, signing, and distribution of policy documents are not part of this package.
- No quotas, usage accounting, or audit sinks.

## See also

- [`identity` package](identity.md) · [`errs` package](errs.md)
