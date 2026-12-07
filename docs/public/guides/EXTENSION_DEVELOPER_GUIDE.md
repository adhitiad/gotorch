# Extension developer guide

## Scope

This guide describes the current supported extension surface: compile-time, in-process descriptor registration via `src/extension`. It does not describe a sandboxed plugin loader for untrusted third-party code.

## Minimal starter (compile-time)

```go
package myext

import "github.com/adhitiad/gotorch/src/extension"

type Provider struct{}

func (Provider) Descriptor() extension.Descriptor {
	return extension.Descriptor{
		Name:         "myext",
		Version:      "0.1.0",
		APIVersion:  extension.APIVersion,
		Capabilities: []extension.Capability{extension.CapabilityDiagnostics},
		Description:  "Example extension descriptor",
		Metadata: map[string]string{"owner": "example"},
	}
}

func Register(r *extension.Registry) error {
	return r.Register(Provider{})
}
```

## Rules

- Validate descriptors with `Descriptor.Validate()` semantics (name/version/API version/capabilities/metadata limits).
- Declare only capabilities you actually implement.
- Do not put credentials in metadata (keys like token/secret/password/api_key/private_key are rejected).
- Incompatible API version or undeclared capability fails at registration/resolve time (`ErrIncompatibleAPI`, `ErrCapabilityNotDeclared`).
- Untrusted code requires process isolation/sandboxing; in-process registration is not a security boundary.

## Verification

```bash
go test ./src/extension -count=1
```