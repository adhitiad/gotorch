# TASK 10 Audit — T10.3 Extension/custom op ecosystem

> Date: 2026-12-07
> Scope: audit for TASK_10 / T10.3 (descriptor/API contract, custom op/backend registration, sandboxing, conformance).
> Status: audit snapshot.

## 1. Existing contract (code)

- `src/extension` defines an in-process, compile-time registration contract only.
- Descriptor validation: strict name/version (`major.minor.patch`), exact `APIVersion == 1`, closed capability set (`operator|tokenizer|backend|diagnostics`), bounded description/metadata, duplicate capability rejection.
- Metadata rejects credential-like keys (`token/secret/password/credential/api_key/private_key`).
- Registry is bounded (`MaxExtensions`) and copy-on-read for descriptors.
- Errors use `ErrIncompatibleAPI` and `ErrCapabilityNotDeclared` sentinels.

## 2. Gaps against T10.3

1. **Custom operator registration missing:** no operator schema/shape-dtype inference/validation hook registration API.
2. **Kernel/backend registration missing:** capability `backend` exists as label only; no runtime registration contract.
3. **Lifecycle missing:** no explicit init/start/stop/health/close lifecycle for extensions.
4. **Sandbox/isolation missing:** current model is in-process compiled-in code. This is not a sandbox for untrusted third-party code.
5. **Permission/capability model missing:** no file/network/device permission model, no dependency/license checks.
6. **Conformance suite/matrix missing:** no extension conformance tests beyond descriptor/registry unit tests.
7. **Starter template/examples:** example test exists, but no starter template/workflow.

## 3. Guardrail

Untrusted third-party extensions must not be treated as safe under current in-process model. Process isolation/sandbox boundary is required before claiming untrusted extension support.

## 4. Suggested next scoped step

- Add extension conformance tests for descriptor/registry invariants and API-version mismatch.
- Define a separate out-of-process extension boundary proposal (no code-loading claims) before any untrusted plugin support.
- Add custom-op registration design doc/contract only when runtime operator schema exists.