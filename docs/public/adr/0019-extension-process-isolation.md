# ADR-0019: Process isolation boundary for untrusted extension metadata

- Status: Accepted
- Date: 2026-12-08

## Context

ADR-0018 and the extension policy state that in-process extension loading is not a security sandbox. TASK_10 / T10.3 requires a sandbox/process isolation boundary for untrusted third-party code and forbids claiming in-process loading is safe.

## Decision

- In-process Go extension registration remains supported only for trusted compile-time code.
- Add a process-isolated metadata boundary in `src/extension`: `ExecRunner` runs a configured local command without a shell, with context timeout and bounded stdout/stderr, and exchanges only bounded JSON requests (`describe`, `conformance`).
- `DescribeProcess` and `ConformanceProcess` decode JSON with unknown-field rejection and validate the resulting descriptor/report before returning it.
- The GoTorch process does not load third-party code in-process through this boundary.

## Consequences

- Untrusted third-party extension code must not be loaded in-process. Metadata/conformance can be obtained through a separate process.
- This is a process boundary, not an OS sandbox. The command can still use OS resources unless the operator applies OS-level isolation (containers, AppContainer, namespaces/seccomp, job objects). GoTorch does not claim OS sandboxing.
- Future work may add OS sandbox profiles and a richer RPC, but that requires a new ADR and conformance tests.

## Security impact

- Limits: bounded args, path length, output bytes, timeout, JSON unknown-field rejection.
- No shell invocation (`exec.CommandContext` with argv).
- Fail-closed on invalid JSON, invalid descriptor/report, oversized output, timeout, or process failure.
- Residual risk: a malicious subprocess can consume allowed CPU/memory/time within limits and can access host resources permitted by the OS.

## Compatibility and migration

- Additive API in `src/extension` (Experimental). `CurrentCompatibility().ProcessIsolation` remains `false` because OS sandboxing is not provided.
- Existing in-process trusted registration behavior is unchanged.
