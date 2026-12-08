# Extension policy

## Contract

GoTorch extensions are compile-time providers registered through `src/extension`. They advertise a descriptor and declared capabilities. An extension cannot register CLI commands, load code at runtime, open files or sockets during registration, or bypass core validation.

## Custom operators (Experimental)

An extension that declares the `operator` capability may register namespaced custom operators through `extension.OperatorRegistry`. The contract is compile-time only and follows [ADR-0018](../adr/0018-extension-operator-registration.md):

- `OperatorDescriptor` declares `<extension>.<operator>`, version, arity, a closed dtype set, declared backend kinds, and conformance examples. The reference backend is mandatory and the namespace must match the owning extension, so providers cannot shadow core operations.
- `Infer` is a pure dtype/shape hook. Registration runs it for every declared example and rejects output arity, dtype, shape, error, or panic mismatches with `ErrOperatorConformance` / `ErrOperatorInference`. Nothing is stored on failure.
- `RegisterKernel` binds a `compute.KernelIdentity` and `compute.Backend` only to a registered operator and declared backend kind. Identity, ordering, selection, and execution stay in `compute.Registry`.
- `Init`/`Close` on `OperatorLifecycle` are optional. `Init` runs in registration order and rolls back on failure; `Close` runs in reverse order. Registration is frozen after `Init`.

Registration is declaration-level conformance, not execution proof. `Infer` allocates metadata only; it must not read files, open sockets, spawn processes, or retain inputs.

## Kernel binding and lifecycle

Kernel binding accepts only backend kinds the descriptor declares; `compute.Registry` remains the single dispatch authority. Lifecycle hooks must not perform network or filesystem I/O, must honor context cancellation, and must not register operators. A panic is recovered and reported as `ErrExtensionLifecycle`, but in-process code is still trusted compile-time code.

## Compatibility matrix and conformance

`CurrentCompatibility()` publishes the extension API version, capability set, registry limits, operator/kernel/lifecycle support, `ProcessIsolation=false`, and the trust model string. `RunConformance(ext)` returns a structured report covering descriptor validation, runtime compatibility, and every operator exposed by an `OperatorProvider`; it does not call lifecycle hooks. Automation should read the report fields instead of string-matching errors.

## Descriptor

A descriptor has a unique name, semantic version, API version, capability set, description and bounded string metadata. Registration rejects empty names, malformed versions, duplicate names, unsupported API versions, undeclared capabilities, oversized strings and credential-like metadata keys. Descriptors are cloned on registration and returned as defensive copies.

## Resolution

`Registry.Resolve(name, capability)` validates that the provider exists and that the capability was declared. Unknown names return `errs.ErrUnsupportedOperation`; undeclared capabilities return `extension.ErrCapabilityNotDeclared`; API mismatch returns `extension.ErrIncompatibleAPI`. A declaration is an advertisement, not permission to bypass `interop`, `compute`, `autograd`, `training` or CLI validation.

## Adding a capability

Adding a capability, descriptor field or API version is a compatibility change. Classify the change under the [public API compatibility policy](API_STABILITY.md), then update this policy, the architecture decision record and the tests together. A provider that needs dynamic loading, filesystem or network access at registration, or a new core hook, requires a new architecture decision record before implementation. Custom operator fields, lifecycle hooks, and backend bindings are covered by [ADR-0018](../adr/0018-extension-operator-registration.md).

## Developer guide and starter template

- [Extension developer guide](EXTENSION_DEVELOPER_GUIDE.md) — workflow and reference.
- [Extension starter template](EXTENSION_STARTER.md) — minimal compile-time descriptor/operator/policy/conformance example.
- Runnable examples: `src/extension/example_test.go`, `src/extension/operator_example_test.go`.

## Verification

```bash
go test ./src/extension -count=1
go test ./cmd/gotorch -count=1
```
## Troubleshooting

- `ErrIncompatibleAPI`: extension declares an `APIVersion` different from the current `extension.APIVersion`. Update the extension for the supported API version; do not bypass the check.
- `ErrCapabilityNotDeclared`: `Resolve` requested a capability not declared in descriptor; declare only capabilities actually implemented. `RegisterOperator` also returns it when the extension does not declare `operator`.
- `ErrOperatorConformance`: the operator declaration and its inference hook disagree on output arity, dtype, shape, or conformance examples. Fix the descriptor or `Infer`; registration stores nothing on failure.
- `ErrOperatorInference`: the inference hook returned an error or panicked. Keep `Infer` pure and deterministic; do not retry registration with partial state.
- `ErrExtensionLifecycle`: an `Init`/`Close` hook returned an error or panicked. `Init` rolls back already-initialized operators; fix the hook before calling `Init` again.
- Kernel binding: `ErrUnsupportedBackend` means the descriptor does not declare that backend kind; `ErrInvalidArgument` means the operator is unknown, the kernel name is duplicated, or the registry is frozen after `Init`.
- Duplicate name/invalid descriptor: registration fails before the extension is stored. Fix descriptor fields (name/version/capabilities/metadata) and retry.
- Security boundary: in-process registration is not an OS sandbox. `CurrentCompatibility().ProcessIsolation` is `false`. For untrusted third-party code, do not load code in-process; use the process-isolated metadata boundary (`ExecRunner`, `DescribeProcess`, `ConformanceProcess`) which runs a local command without shell and exchanges bounded JSON only. OS-level isolation is still required for untrusted subprocesses. See [ADR-0019](../adr/0019-extension-process-isolation.md).
- Permission/license/dependency policy: descriptors may declare `license`, dangerous `permissions` (`filesystem|network|process|device`), and `dependencies` (name/version/license). `RegisterWithPolicy` enforces `LoadPolicy`; default policy denies declared dangerous permissions. License allow/deny checks apply to the extension and declared dependency licenses. This is a load-time policy gate, not OS enforcement or legal-compliance automation. See [ADR-0020](../adr/0020-extension-permission-license-policy.md).