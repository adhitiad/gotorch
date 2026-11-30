# ADR-0008: Extension boundary

- Status: Accepted
- Date: 2026-11-30

## Context

GoTorch needs a way for compile-time providers to advertise optional capabilities without letting them change the core command set or weaken validation.

## Decision

Extensions are metadata-only providers registered through `src/extension`. A descriptor declares a unique name, version, API version, capabilities and bounded metadata. Registration clones descriptors and rejects credential-like metadata. Resolution checks both the provider name and the declared capability. Extensions cannot register CLI commands, load code dynamically, perform I/O during registration, or bypass `interop`, `compute`, `autograd`, `training` or CLI validation.

## Consequences

- Consumers gain a small, explicit capability lookup path with stable errors.
- Adding a capability, descriptor field or API version is a compatibility change: update this record, the policy and the tests together.
- A provider that needs dynamic loading, registration-time filesystem or network access, or a new core hook requires a new architecture decision record.
- Integration tests verify that extensions do not alter CLI help or relax model-registry validation. A separate security review covers the remaining threat model.
