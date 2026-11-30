# ADR-0009: Versioning and public API compatibility

- Status: Accepted
- Date: 2026-11-30

## Context

GoTorch publishes a Go module before a stable `v1.0.0`. Consumers need a clear rule for when exported contracts, command output or serialized formats may change. The repository documents contracts across API references, guides, usage pages and decision records, but did not state which changes require a version bump or how experimental surfaces are treated.

## Decision

Version tags follow [Semantic Versioning 2.0.0](https://semver.org/spec/v2.0.0.html) and the detailed rules in [Versioning and public API compatibility](../guides/API_STABILITY.md). Supported public API changes are source- and behavior-compatible within a patch release. Before `v1.0.0`, a minor release may introduce additive or breaking supported changes. After `v1.0.0`, breaking supported changes require a major version and a new `/vN` module path. Prereleases carry no compatibility promise.

The public API is the documented exported surface of the root package and packages under `src/`, together with the documented CLI contract, error identities, versioned formats and extension descriptors. Undocumented implementation details, unexported identifiers and capability labels that say planned, experimental or unsupported are outside the supported contract. Experimental surfaces may change without a supported-API break, but the label must remain explicit. Deprecated surfaces keep a documented removal window and a replacement.

## Alternatives

- Treating every exported identifier as permanently stable would freeze an unfinished framework and block correction of early contracts.
- Publishing untagged snapshots would make reproducible dependency resolution and proxy indexing impossible.
- Hiding all compatibility rules in maintainer notes would leave downstream consumers without a reviewable promise.

## Consequences

- Release notes must classify each public change as additive, compatible, breaking, experimental, internal or deprecated.
- Breaking supported changes require migration notes, an architecture decision record for fundamental contracts, and compatibility fixtures where a serialized or CLI format is involved.
- The current module path permits `v0.x` and `v1` only; a later major release requires a deliberate module path change.
- Security fixes may override the normal deprecation window, but must publish an advisory and the smallest safe version bump.

## Compatibility and migration

No source code changes are required by this decision. Existing `v0.1.0-alpha.1` consumers remain on a prerelease line with no backward compatibility promise. The first stable tag must satisfy this policy and the release checklist before it can be called `v1.0.0`.

## Validation

The documentation validator requires this record and the compatibility guide, verifies their relative links, and rejects planning markers in published prose. Native CI and the release checklist remain separate evidence gates for any tag.
