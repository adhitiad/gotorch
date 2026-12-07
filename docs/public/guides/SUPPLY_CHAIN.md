# Supply-chain policy

This page describes how GoTorch reduces the risk of tampered dependencies and unverifiable release artifacts. It complements the [dependency and license inventory](DEPENDENCIES.md) and the [security model](SECURITY.md).

## Threat model

- A module version is replaced by a different or malicious source tree.
- A local module cache or `go.sum` entry is modified after review.
- An unlisted module enters the build through a transitive import or a `replace` directive.
- A release is built from a dirty checkout or an untagged commit.
- A binary is distributed without a checksum or manifest that can be tied to the source.
- An optional native library is silently downloaded or selected by the default build.

## Enforced controls

| Control | Mechanism |
|---|---|
| Exact version set | `go.mod` pins direct versions; `go list -m` must contain only the recorded modules. |
| No local overrides | `replace` and `exclude` directives are rejected by the verification script. |
| Hash integrity | `go mod verify` and the committed `go.sum` entries are checked on every verification run. |
| License integrity | Each direct module must expose the expected license text and SHA-256 hash from the inventory. |
| Import boundary | `go list -deps` for the default and `gotorch_blas` builds must not introduce a non-standard module outside the allowlist. |
| Clean release source | Release scripts refuse a dirty worktree unless `-AllowDirty` is explicitly supplied for a local dry run. |
| Reproducible build inputs | Artifacts use `CGO_ENABLED=0`, `-trimpath` and `-buildvcs=false`. |
| Artifact verification | `SHA256SUMS` covers every binary, `SOURCE_SHA256SUMS`, and `sbom.spdx.json`; `manifest.json` records tag, commit and Go version. |
| SBOM | `.github/scripts/generate-sbom.ps1` emits an SPDX 2.3 JSON inventory (`sbom.spdx.json`) from `go list -m -json all` for the tagged module graph; the release artifact script includes it in the artifact set and in `SHA256SUMS`. An SBOM is an inventory, not a signature. |
| Toolchain and action pinning | Every workflow installs Go via `go-version-file: go.mod` (the exact pinned toolchain, never a floating `1.27.x`), and every GitHub Action is pinned to a full commit SHA with the version recorded in a comment. Bumps are deliberate changes reviewed like dependency changes. |
| Artifact verification | `.github/scripts/verify-release-artifacts.ps1` re-checks a built artifact set against `manifest.json` and `SHA256SUMS` (hashes, sizes, coverage, SBOM-to-commit binding, `gotorch.Version` agreement; optionally `SOURCE_SHA256SUMS` against the checkout). The release workflow runs it fail-closed before publishing. |
| Provenance attestation | The release workflow generates a GitHub artifact attestation (SLSA-style build provenance via OIDC, `actions/attest-build-provenance`) for the command binaries and `sbom.spdx.json`. Verify with `gh attestation verify <file> --repo adhitiad/gotorch`. Attestation binds artifacts to the workflow run that built them; it does not weaken the reproducible-build inputs above. |
| Immutable tags | A repository tag ruleset (`v*`) blocks tag deletion and non-fast-forward tag updates, so published tags cannot be moved or replaced. |
| Optional native code | OpenBLAS is loaded only when a build tag and an explicit library path are supplied; it is never vendored. |

Run the check directly:

```powershell
powershell -NoProfile -File .github/scripts/verify-supply-chain.ps1
```

Or use the Makefile target:

```bash
make supply-chain-check
```

The script is also called by `.github/scripts/verify-release.ps1`, so the same gate applies to module publication and GitHub releases. CI runs it on every native target before the ordinary test and vet steps.

## Dependency change procedure

1. State the contract need and the Pure Go fallback in the change description.
2. Check the upstream repository, license text, release tag and module hash. Do not use a branch, a commit pseudoversion or a mutable tag.
3. Update `go.mod`, `go.sum`, [dependency inventory](DEPENDENCIES.md), `CHANGELOG.md` and this policy when the allowlist changes.
4. Run `go mod verify`, `go mod tidy` review, `go test ./...`, the tagged OpenBLAS build and the supply-chain script.
5. Obtain the same native platform evidence required for any release-touching change.

Security updates follow the same procedure with an advisory and the smallest safe version bump; see [support policy](SUPPORT_POLICY.md).

## Review cadence

- **Per change:** any `go.mod`/`go.sum`/`LICENSE` change runs the license check workflow and the supply-chain verification in CI before merge.
- **Weekly:** `.github/workflows/supply-chain-review.yml` re-verifies the recorded module graph, license inventory, and `go mod verify` on a clean checkout, and scans for known vulnerabilities with a pinned `govulncheck` version (bumped deliberately, never floating). A red weekly run is triaged like any other security finding.
- **Per release:** the release gate re-runs the full verification matrix (section above) on the tagged commit; a dependency changed without inventory, license, and changelog updates fails closed.

## Limits

- The Go module proxy and checksum database are trusted infrastructure. This policy verifies consistency with them; it does not replace them.
- The license hash identifies the reviewed text. It is not a legal determination or a guarantee about future upstream edits.
- An SPDX SBOM (`sbom.spdx.json`) is produced for every release artifact set, and the release workflow attests the binaries and SBOM with GitHub OIDC build provenance (verify via `gh attestation verify`). Key-based binary signing (for example GPG/minisign over the artifacts) was evaluated but is **not** enabled: the repository has no configured signing identity from the project owner, and enabling it would additionally require key custody and consumer verification procedures. Until that decision is made, checksums plus attestation are the verification material; do not present the SBOM itself as a signature.
- A dependency added without updating the allowlist and documentation fails the check rather than being silently accepted.
- A deployment that supplies its own OpenBLAS library remains responsible for that library's provenance and license.

See [release engineering](RELEASE_ENGINEERING.md), [known limitations](KNOWN_LIMITATIONS.md) and [ADR-0010](../adr/0010-dependency-license-and-supply-chain-policy.md).
