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
| Artifact verification | `SHA256SUMS` covers every binary and `SOURCE_SHA256SUMS`; `manifest.json` records tag, commit and Go version. |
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

## Limits

- The Go module proxy and checksum database are trusted infrastructure. This policy verifies consistency with them; it does not replace them.
- The license hash identifies the reviewed text. It is not a legal determination or a guarantee about future upstream edits.
- No binary signing, SLSA provenance attestation or full SBOM is produced at this version. Artifact checksums and the source manifest are the available verification material.
- A dependency added without updating the allowlist and documentation fails the check rather than being silently accepted.
- A deployment that supplies its own OpenBLAS library remains responsible for that library's provenance and license.

See [release engineering](RELEASE_ENGINEERING.md), [known limitations](KNOWN_LIMITATIONS.md) and [ADR-0010](../adr/0010-dependency-license-and-supply-chain-policy.md).
