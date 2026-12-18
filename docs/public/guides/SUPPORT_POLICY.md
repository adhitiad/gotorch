# Support policy

This policy describes which versions, platforms and API surfaces receive fixes. It applies to immutable tags of `github.com/adhitiad/gotorch`; untagged snapshots and local forks are not supported releases.

## Version support

| Line | Support |
|---|---|
| Prerelease (`v0.x.0-alpha/beta/rc`) | Best-effort fixes in a later prerelease. No compatibility promise, no long-term maintenance line and no service-level guarantee. |
| Latest `v0.x` minor | Bug and security fixes through patch releases while it is the latest minor line. |
| Previous `v0.x` minor | Security fixes until the next minor is published, then unsupported. |
| Older `v0.x` minors | Unsupported. Upgrade to the latest minor. |
| Latest `v1.x` minor | Bug and security fixes through patch releases. |
| Previous `v1.x` minor | Security fixes for 90 days after the following minor is published. |
| Older `v1.x` minors | Unsupported. Upgrade to a supported minor. |

A supported patch release is backward compatible within its line unless a documented security exception applies; see [versioning and public API compatibility](API_STABILITY.md). Security fixes are published with the smallest safe version bump, an advisory and an explicit migration step.

## Platform support

| Platform | Role | Support rule |
|---|---|---|
| Windows AMD64 | Primary | Native build, tests, vet, examples and release verification are required before a tag. |
| Linux AMD64 | Primary production | Native build, tests, race tests, vet, examples and release verification are required before a tag. |
| Linux ARM64 | Compatibility | Native build, tests, race tests, vet, examples and release verification on an ARM64 runner are required before a tag. |

Other operating systems and architectures are not covered by the release matrix. A contribution for an unlisted target is welcome, but a local cross-build does not change the supported-platform list. Optional native libraries such as OpenBLAS are supplied by the deployment and are not part of the Go module or its release artifacts.

The supported Go toolchain window is the `go` directive in `go.mod` (currently the `1.27.x` line, verified as `1.27.x` in CI and pinned exactly by the release scripts). Raising the `go` directive is a compatibility decision: it changes the minimum consumer toolchain, must be recorded in the changelog, and must land with native CI evidence on the platform matrix above.

Retiring a supported platform or build configuration follows the deprecation rules in [API stability](API_STABILITY.md): announce it in the changelog at least one minor release before removal, state the supported replacement in migration notes, and remove it from the matrix and CI only in the first release after that window. Platforms can enter the matrix sooner than they can leave it; a target is never dropped silently in a patch release.

## API surface support

Only documented contracts in the public API references, guides, usage pages, CLI contract, versioned formats and extension descriptors are supported. Exported identifiers without a published contract are internal for compatibility purposes. Compatibility classes are defined in [API stability](API_STABILITY.md):

- `supported` contracts follow the version rules;
- `experimental` contracts may change in a prerelease or minor release;
- `deprecated` contracts keep a documented replacement window;
- `internal` details have no compatibility promise.

The optional accelerator packages (`accelerator`, `gpu`, `tpu`, `npu`) are `experimental` and opt-in. Their documented surfaces and version rules are listed in [accelerator API status](API_STABILITY.md#accelerator-api-status).

A capability labeled `planned` or `unsupported` is not supported even when a descriptor or configuration entry exists. Current gaps are listed in [known limitations](KNOWN_LIMITATIONS.md).

## Dependencies and security

The supported dependency set is the exact module graph recorded in `go.mod` and `go.sum`. Versions, licenses and verification rules are published in [dependency inventory](DEPENDENCIES.md) and [supply-chain policy](SUPPLY_CHAIN.md). Adding, removing or changing a direct dependency requires review and a release-note entry.

Report a suspected vulnerability through the repository's private security reporting channel, not in a public issue. Include the affected tag, platform, reproduction steps and the smallest test case. Public issues are for non-sensitive defects and documentation corrections.

## What is not supported

- Untagged commits, mutable tags, snapshots and modified release artifacts.
- Unsupported platforms, architectures and externally supplied native libraries that fail the documented adapter contract.
- Production distributed deployments using the no-op authenticator or in-memory transport.
- Untrusted model, graph or network inputs that exceed documented limits.
- Reliance on undocumented implementation details, backend-selection heuristics, goroutine counts or benchmark numbers.
- Assuming that a parsed Hugging Face config, ONNX file or weight index builds and executes a complete model.

## End of support

When a line reaches end of support, the release notes and [changelog](../../../CHANGELOG.md) state the last supported version and the upgrade target. Tags published under the immutable-tag ruleset remain available for audit; earlier deleted tags remain available only as Go module proxy and checksum-database records (see the historical-mismatch table in [migration notes](MIGRATION.md)). Fixes are not backported. See [upgrade and migration notes](MIGRATION.md) for the upgrade procedure.
