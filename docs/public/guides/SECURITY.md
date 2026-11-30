# Security Model

## Threat surfaces

- Model and checkpoint parsers.
- Dataset and tensor serialization.
- Distributed worker control plane and transport.
- Custom operator and extension loading.
- Resource exhaustion through dimensions, shapes, graph depth, or oversized payloads.

## Minimum controls

- Validate untrusted input before allocation.
- Apply configurable resource limits.
- Authenticate distributed peers and authorize worker actions.
- Use TLS or a documented secure transport configuration for remote clusters.
- Bound queues, payloads, retries, and concurrent jobs.
- Avoid arbitrary code execution in model loading.
- Keep secrets out of logs.
- Fuzz parsers and graph validation.
- Security reporting and version maintenance are described in the [support policy](SUPPORT_POLICY.md).
- Dependency updates and release integrity are governed by the [supply-chain policy](SUPPLY_CHAIN.md).

See [Security review: model and distributed boundaries](SECURITY_REVIEW.md) for the enforced checks, fuzz coverage and residual risks.
