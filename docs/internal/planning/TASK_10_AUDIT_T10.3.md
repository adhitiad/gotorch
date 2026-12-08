# TASK 10 Audit — T10.3 Extension/custom op ecosystem

> Date: 2026-12-08
> Scope: audit for TASK_10 / T10.3 (descriptor/API contract, custom op/backend registration, sandboxing, conformance).
> Status: audit snapshot; items 1-5 implemented with explicit OS-sandbox boundary still absent.

## 1. Existing contract (code)

- `src/extension` defines an in-process, compile-time registration contract only.
- Descriptor validation: strict name/version (`major.minor.patch`), exact `APIVersion == 1`, closed capability set (`operator|tokenizer|backend|diagnostics`), bounded description/metadata, duplicate capability rejection.
- Metadata rejects credential-like keys (`token/secret/password/credential/api_key/private_key`).
- Registry is bounded (`MaxExtensions`) and copy-on-read for descriptors.
- Errors use `ErrIncompatibleAPI` and `ErrCapabilityNotDeclared` sentinels.
- Custom operator contract (ADR-0018): `OperatorDescriptor`/`TensorType`/`Operator`/`OperatorLifecycle`/`OperatorProvider`, `OperatorRegistry` with registration-time inference conformance, kernel binding delegated to `compute.Registry`, ordered lifecycle with rollback, `CurrentCompatibility`, and `RunConformance`.

## 2. Gaps against T10.3

1. **Custom operator registration — closed.** Evidence: `src/extension/operator.go`, `operator_registry.go`, `operator_lifecycle.go`; descriptor validation, namespaced names, dtype/shape inference examples, bounded limits, duplicate rejection, no partial state on failure. Tests `TestOperator*` PASS.
2. **Kernel/backend registration — closed for custom operators.** `OperatorRegistry.RegisterKernel` accepts a `compute.KernelIdentity`/`compute.Backend` only for a registered operator and a declared backend kind; dispatch stays in `compute.Registry`.
3. **Lifecycle — closed for custom operators.** `Init` runs in registration order with rollback on failure, `Close` runs reverse and is idempotent; registration freezes after `Init`; hooks are panic-recovered as `ErrExtensionLifecycle`.
4. **Sandbox/isolation — closed for metadata boundary; OS sandbox still absent.** `ExecRunner`/`DescribeProcess`/`ConformanceProcess` provide a separate-process JSON metadata/conformance boundary (no shell, bounded argv/output, timeout, unknown-field rejection, descriptor/report validation). `CurrentCompatibility().ProcessIsolation` remains `false` and trust model/policy/ADR-0019 explicitly state: no in-process untrusted code loading; no OS sandbox claim.
5. **Permission/capability model — closed for load-time policy.** Descriptor declares dangerous permissions and dependencies/license; `LoadPolicy` + `RegisterWithPolicy` deny undeclared-allowed dangerous permissions and enforce license allow/deny for extension/dependency at load. Capability declaration remains feature advertisement (not OS permission enforcement). No runtime dependency resolver/download.
6. **Conformance suite/matrix — closed.** `CurrentCompatibility` publishes API version, capabilities, limits, operator/kernel/lifecycle support, isolation flag, and trust model; `RunConformance` returns a structured report for descriptor, compatibility, and provider operators. Tests `compatibility_test.go` PASS.
7. **Starter template/examples — closed.** `docs/public/guides/EXTENSION_STARTER.md` plus runnable `example_test.go` and `operator_example_test.go`.

## 3. Guardrail

Untrusted third-party extensions must not be treated as safe under current in-process model. Process isolation/sandbox boundary is required before claiming untrusted extension support. The custom operator contract is declaration-level conformance, not an execution guarantee.

## 4. Suggested next scoped step

- Define OS sandbox profile/hardening for untrusted subprocesses before any untrusted plugin support. Runtime dependency resolver/download remains out of scope.
- Add a starter template and minimal working example outside the test suite (item 5).
- Freeze the Experimental custom operator surface in `API_STABILITY.md` only after the conformance matrix and compatibility policy are reviewed.