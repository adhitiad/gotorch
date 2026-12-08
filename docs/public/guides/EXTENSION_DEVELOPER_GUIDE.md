# Extension developer guide

This guide covers the supported extension workflow for GoTorch. Extensions are compile-time Go code in trusted builds. Do not load untrusted third-party code in-process.

## Read first

- [Extension policy](EXTENSION_POLICY.md) — boundary, registration, policy, and troubleshooting.
- [Extension starter template](EXTENSION_STARTER.md) — minimal descriptor/operator/policy/conformance code.
- [ADR-0008](../adr/0008-extension-boundary.md), [ADR-0018](../adr/0018-extension-operator-registration.md), [ADR-0019](../adr/0019-extension-process-isolation.md), [ADR-0020](../adr/0020-extension-permission-license-policy.md).
- Usage: [en](../usage/en/extension.md), [id](../usage/id/extension.md), [jp](../usage/jp/extension.md), [zh](../usage/zh/extension.md).

## Workflow

1. Define a `Descriptor` with a stable lowercase name, semver version, `APIVersion`, capabilities, description, and optional license/permissions/dependencies.
2. Register with `Registry.RegisterWithPolicy`. Default policy denies declared dangerous permissions.
3. For custom operators (Experimental), implement `OperatorDescriptor` + `Infer` and register via `OperatorRegistry`. Names must be `<extension>.<operator>`. Provide reference backend and conformance examples.
4. Bind kernels through `RegisterKernel` using `compute.KernelIdentity`/`compute.Backend`; dispatch stays in `compute.Registry`.
5. Use `Init`/`Close` for lifecycle hooks; registration freezes after `Init`.
6. Run `RunConformance` and check `CurrentCompatibility()` before claiming compatibility.
7. For untrusted metadata exchange, use `ExecRunner` + `DescribeProcess`/`ConformanceProcess` (process boundary only, no OS sandbox).

## Reference

- Errors: `ErrIncompatibleAPI`, `ErrCapabilityNotDeclared`, `ErrPermissionDenied`, `ErrLicenseDenied`, `ErrOperatorConformance`, `ErrOperatorInference`, `ErrExtensionLifecycle`, `ErrProcessIsolation`.
- Trust model: `CurrentCompatibility().ProcessIsolation` is `false`.
- Do not claim sandboxing, dynamic loading, or untrusted in-process execution.
