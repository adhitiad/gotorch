# ADR-0018: Custom operator registration contract

- Status: Accepted
- Date: 2026-12-08

## Context

ADR-0008 defines extensions as metadata-only compile-time providers and requires a new architecture decision record before adding a new core hook. TASK_10 / T10.3 needs a concrete contract for custom operators: descriptor, validation, dtype/shape inference, kernel backend binding, and lifecycle. GoTorch already has the runtime operator schema (`compute.KernelSpec`, `compute.Registry`, `compute.Backend`), so the contract can be defined without inventing a second execution engine.

## Constraints

- Extensions remain compile-time Go code registered explicitly; no dynamic libraries, scripts, `plugin.Open`, or runtime code loading.
- In-process registration is not a sandbox. Untrusted third-party code still requires process isolation that this record does not provide.
- Custom operators must not shadow core operations or skip `compute`, `interop`, `autograd`, `training`, or CLI validation.
- Every operator must provide a Pure Go reference path and must fail during registration, not during arbitrary execution, when its declaration and inference hook disagree.
- Registration state must be bounded, deterministic, and copy-safe. Hooks must not run while registry locks are held.

## Decision

Add an Experimental custom operator surface to `src/extension`:

1. `OperatorDescriptor` declares a namespaced name (`<extension>.<operator>`), version, description, arity, closed dtype set, declared backend kinds, and conformance examples. The reference backend is mandatory. Names are validated against the owning extension at registration, so a provider cannot claim a core operation name or another extension's namespace.
2. `Operator` exposes `OperatorDescriptor()` and a pure `Infer([]TensorType) ([]TensorType, error)` hook. `TensorType` is dtype plus non-negative, overflow-checked dimensions; it carries no storage.
3. `OperatorRegistry.RegisterOperator` validates the extension capability, descriptor, namespace, and runs `Infer` for every declared example. Output arity, dtype membership, and dtype/shape equality must match the example. Hook errors and panics fail registration with `ErrOperatorConformance` / `ErrOperatorInference`; no partial state is stored.
4. `OperatorRegistry.RegisterKernel` accepts a `compute.KernelIdentity` and `compute.Backend` only for a registered operator and a declared backend kind. Identity validation, ordering, selection, and execution stay in `compute.Registry`; the extension registry does not duplicate dispatch.
5. `OperatorLifecycle` adds optional `Init`/`Close` hooks. `Init` runs in registration order with rollback of already-initialized operators on failure; `Close` runs in reverse order. Registration is frozen after `Init`, and repeated `Init`/`Close` calls are idempotent.
6. `CurrentCompatibility` publishes the extension API version, capability set, registry limits, operator/kernel/lifecycle support, `ProcessIsolation=false`, and an explicit trust model. `RunConformance` returns a structured report for descriptor, compatibility, and provider operator checks without calling lifecycle hooks.

## Alternatives

- Allow arbitrary operator names: rejected because it would let a provider shadow core operations.
- Register only metadata and never run inference: rejected because dtype/shape incompatibilities would surface during training instead of registration.
- Store executable backends only in the extension registry: rejected because it would create a second dispatch authority alongside `compute.Registry`.
- Implement a sandbox now: rejected as out of scope; the contract explicitly declares that no process isolation exists and keeps untrusted code unsupported.

## Consequences

- Extensions gain a real registration-time contract while the core operation namespace and dispatch path stay authoritative.
- Adding a backend kind, dtype, descriptor field, or lifecycle hook is an extension compatibility change requiring this record, the policy, and tests to change together.
- Registration performs bounded inference work proportional to declared examples; it allocates metadata only, never tensor payload.
- A provider that needs I/O during registration, dynamic loading, or a stronger isolation boundary still requires a new ADR.

## Security impact

Inference and lifecycle hooks execute in-process as trusted compile-time code. Panics are recovered at the registration/lifecycle boundary, but a hostile hook can still consume CPU, memory, or call process APIs. `ProcessIsolation=false` and the published trust model prevent the contract from being presented as a sandbox. Descriptor metadata remains subject to the existing credential-key denylist and size limits.

## Compatibility and migration

The change is additive: existing descriptors, capabilities, and `Registry` methods keep their behavior. New descriptors may declare `operator` capability as before; operator registration is opt-in. The extension API version remains `1`; the custom operator surface is Experimental under `docs/public/guides/API_STABILITY.md` until its conformance matrix is frozen.

## Validation evidence

`src/extension/operator_test.go`, `operator_lifecycle_test.go`, and `compatibility_test.go` cover descriptor validation, namespace rejection, inference mismatch and panic recovery, duplicate/limit handling, kernel binding, lifecycle ordering/rollback, compatibility checks, and conformance reports. `go test ./src/extension -count=1`, `go vet ./...`, and the repository cross-builds are the release gates.
