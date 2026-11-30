# ADR-0010: Dependency license and supply-chain policy

- Status: Accepted
- Date: 2026-11-30

## Context

GoTorch is distributed as an MIT-licensed Go module with optional accelerated compute paths. The module graph currently contains two direct dependencies. Consumers and release auditors need a reviewable record of why each dependency is present, which license applies, how integrity is checked and what is deliberately outside the release artifact.

## Constraints

- The core must build without CGo, vendor SDKs or mandatory GPU support.
- Every optimized path must retain a Pure Go reference and a documented fallback.
- Release artifacts must be tied to an immutable, clean tag and be verifiable by checksum.
- A dependency must not introduce an incompatible license or an undisclosed native library.
- Published documentation must not carry maintainer-only status material.

## Decision

The direct module allowlist is published in [dependency and license inventory](../guides/DEPENDENCIES.md): `github.com/ebitengine/purego` at `v0.11.3` under Apache-2.0 and `golang.org/x/sys` at `v0.50.0` under BSD-3-Clause. Their license texts, module hashes and purposes are recorded there and checked by `.github/scripts/verify-supply-chain.ps1`.

`replace` and `exclude` directives are not permitted in a release checkout. Both module and `/go.mod` hashes are committed in `go.sum`. `go mod verify` must pass, and `go list -deps` for the default and `gotorch_blas` builds must not introduce a module outside the allowlist. OpenBLAS is a user-supplied optional library; it is not vendored, downloaded or included in release artifacts.

License changes, dependency additions and allowlist changes require the same change to update `go.mod`, `go.sum`, the inventory, the supply-chain guide and `CHANGELOG.md`. Release verification calls the supply-chain check on every supported target before artifacts are built.

## Alternatives

- Allowing any module version at build time would make release inputs unverifiable and would hide transitive provenance.
- Vendoring a native BLAS library would violate the no-mandatory-CGo constraint and would transfer its license obligations without an explicit decision.
- Keeping license information only in maintainer notes would leave downstream consumers unable to audit the distribution.

## Consequences

- Dependency updates are deliberate, documented and verified rather than implicit consequences of `go get -u`.
- Apache-2.0 and BSD-3-Clause notices are retained alongside the MIT repository license.
- The verification script rejects an unlisted import, a modified license file or an incomplete `go.sum` entry.
- Consumers receive an artifact checksum set and source manifest; they do not receive a signed SBOM or SLSA attestation at this version.

## Security impact

The policy reduces the risk of source substitution, local overrides and accidental inclusion of an undeclared module. It does not replace trust in the Go proxy and checksum database, and it does not authenticate a deployment-supplied OpenBLAS library. Untrusted model and network inputs remain governed by the [security model](../guides/SECURITY.md) and the [boundary review](../guides/SECURITY_REVIEW.md).

## Compatibility and migration

No exported Go API changes are required by this decision. Consumers who pin exact module versions see no behavior change. A future dependency removal or replacement is published as a compatibility change under [API stability](../guides/API_STABILITY.md) with migration steps in [upgrade and migration notes](../guides/MIGRATION.md). A dependency license change that alters redistribution obligations requires a new decision record.

## Validation

`.github/scripts/verify-supply-chain.ps1` checks the allowlist, `go.mod` overrides, `go.sum` entries, `go mod verify`, license-file hashes and the default and tagged import graphs. It is called by release verification and CI. Native CI, documentation validation and the release readiness checklist remain separate evidence gates for any tag.
