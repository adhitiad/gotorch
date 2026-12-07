# Extension policy

## Contract

GoTorch extensions are compile-time providers registered through `src/extension`. They advertise a descriptor and declared capabilities. An extension cannot register CLI commands, load code at runtime, open files or sockets during registration, or bypass core validation.

## Descriptor

A descriptor has a unique name, semantic version, API version, capability set, description and bounded string metadata. Registration rejects empty names, malformed versions, duplicate names, unsupported API versions, undeclared capabilities, oversized strings and credential-like metadata keys. Descriptors are cloned on registration and returned as defensive copies.

## Resolution

`Registry.Resolve(name, capability)` validates that the provider exists and that the capability was declared. Unknown names return `errs.ErrUnsupportedOperation`; undeclared capabilities return `extension.ErrCapabilityNotDeclared`; API mismatch returns `extension.ErrIncompatibleAPI`. A declaration is an advertisement, not permission to bypass `interop`, `compute`, `autograd`, `training` or CLI validation.

## Adding a capability

Adding a capability, descriptor field or API version is a compatibility change. Classify the change under the [public API compatibility policy](API_STABILITY.md), then update this policy, the architecture decision record and the tests together. A provider that needs dynamic loading, filesystem or network access at registration, or a new core hook, requires a new architecture decision record before implementation.

## Verification

```bash
go test ./src/extension -count=1
go test ./cmd/gotorch -count=1
```
## Troubleshooting

- `ErrIncompatibleAPI`: extension declares an `APIVersion` different from the current `extension.APIVersion`. Update the extension for the supported API version; do not bypass the check.
- `ErrCapabilityNotDeclared`: `Resolve` requested a capability not declared in descriptor; declare only capabilities actually implemented.
- Duplicate name/invalid descriptor: registration fails before the extension is stored. Fix descriptor fields (name/version/capabilities/metadata) and retry.
- Security boundary: in-process registration is not a sandbox. Untrusted third-party code requires process isolation/sandboxing before it can be considered safe.