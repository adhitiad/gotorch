# ADR-0020: Extension permission, dependency, and license policy

- Status: Accepted
- Date: 2026-12-08

## Context

TASK_10 / T10.3 requires a permission/capability model beyond declaration checks and dependency/license checks at load. Descriptors already declare feature capabilities; there was no dangerous-permission declaration or license/dependency policy gate.

## Decision

- Extend `Descriptor` (additive, optional fields) with `license`, `permissions`, and `dependencies` (`name`, `version`, `license`).
- Define a closed dangerous-permission set: `filesystem`, `network`, `process`, `device`. Descriptors declaring no permissions remain valid.
- Add `LoadPolicy` for registration-time checks: allowed permissions, allowed licenses, denied licenses. Default policy denies declared dangerous permissions and does not require a license allowlist.
- `Registry.RegisterWithPolicy` validates descriptor, enforces policy, then stores the extension. `Register` uses the default policy.
- Dependency/license values are validated (`ParseVersion` for dependency versions, bounded SPDX-like license tokens). Conflicts fail registration.

## Consequences

- Extensions cannot obtain dangerous-permission approval implicitly; policy must allow it.
- License/dependency checks are declaration/policy checks at load, not legal compliance automation.
- Additive descriptor fields require synchronized policy/ADR/test updates (ADR-0008 rule).

## Security impact

- Deny-by-default for declared dangerous permissions.
- License allow/deny checks prevent loading extensions outside an operator-approved license set when policy requires it.
- No OS sandbox is provided; permission policy is not enforcement by itself.

## Compatibility and migration

- Existing descriptors without the new fields remain valid.
- New fields are Experimental/additive in extension API v1.
