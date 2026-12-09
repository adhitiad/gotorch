# `credential` package

> Status: `Experimental` · Import: `github.com/adhitiad/gotorch/src/credential`

## Summary

The credential package provides scoped credentials and credential providers for client API keys, service/worker tokens, and tool secrets. A static in-memory provider issues, authenticates, rotates, and revokes credentials; external secret managers plug in through the `Provider` interface.

## Usage

```go
package main

import (
	"context"
	"fmt"
	"time"

	"github.com/adhitiad/gotorch/src/authz"
	"github.com/adhitiad/gotorch/src/credential"
)

func main() {
	ctx := context.Background()
	provider, err := credential.NewStaticProvider(credential.Config{})
	if err != nil {
		panic(err)
	}
	issued, err := provider.Issue(ctx, credential.IssueRequest{
		TenantID:  "tenant-a",
		SubjectID: "worker-svc",
		Kind:      credential.KindService,
		WorkerID:  "worker-1",
		Actions:   []authz.Action{authz.ActionToolInvoke},
		TTL:       time.Hour,
	})
	if err != nil {
		panic(err)
	}
	auth, err := provider.Authenticate(ctx, issued.Secret())
	if err != nil {
		panic(err)
	}
	fmt.Println(auth.Principal.ID) // worker-svc
}
```

## Contracts

- Only SHA-256 hashes of secrets are stored. Comparison is constant-time across all registered credentials, including the previous secret during a rotation overlap window.
- Revoked, expired, and not-yet-valid credentials are rejected with distinct sentinels that also wrap `errs.ErrUnauthenticated`; error messages never contain the presented secret.
- Rotation issues a new secret while the old one remains valid for the configured overlap (`ViaPreviousSecret` marks those authentications). Revoked or expired credentials cannot be rotated.
- Scopes are least-privilege: service credentials carry explicit authz actions, tool credentials are bound to one tool name and explicit secret scopes, and an empty action list grants no actions through this package.
- Issued secrets are redacted in `String`, `GoString`, and JSON encoding. Credential metadata never contains a secret or a hash and is safe to log and serialize.
- External secret managers are optional adapters behind the `Provider` interface. No vendor SDK or network call is required by this package.

## Limitations

- Experimental: the static provider is in-memory per process and has no persistence of its own.
- Gateway client-key and worker-token stores are not adopted yet; they keep their existing rotation and expiry behavior until wired to this package.

## See also

- [`identity` package](identity.md) · [`authz` package](authz.md) · [`hub` package](hub.md)
