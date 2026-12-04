# Release engineering

This guide describes how a GoTorch tag is verified, how release notes are generated and how artifacts are checksummed. It applies to the Go module and to the command binaries built from the same tagged commit.

## Verification matrix

A tag is verified on native runners before artifacts are built. A local cross-build does not replace these native checks.

| Target | Runner | Verification |
|---|---|---|
| Windows AMD64 | `windows-latest` | Toolchain match, formatting, package listing, tests, vet, `CGO_ENABLED=0` build of all packages and commands, published example smoke |
| Linux AMD64 | `ubuntu-latest` | Same checks plus race tests |
| Linux ARM64 | `ubuntu-24.04-arm` | Same checks plus race tests |

The shared script is `.github/scripts/verify-release.ps1`. It checks that the installed Go toolchain matches `go.mod`, that `gotorch.Version` is valid SemVer, that the requested target matches the runner, and that all Go files are formatted. It then runs `go list ./...`, `go test ./... -count=1`, `go vet ./...`, the [supply-chain check](SUPPLY_CHAIN.md), race tests on Linux, a `CGO_ENABLED=0 -trimpath` build, one binary build per command, and the three published examples.

For work in a development tree, the clean-worktree guard can be relaxed:

```powershell
powershell -NoProfile -File .github/scripts/verify-release.ps1 `
  -GOOS windows -GOARCH amd64 -AllowDirty
```

Use the unmodified call on a release tag. `-AllowDirty` is only for local verification and must not be used to justify a release claim.

## Release notes

`.github/scripts/generate-changelog.ps1` reads `CHANGELOG.md`. It selects the section whose heading matches the tag, falling back to the `Unreleased` section when no tagged section exists. The constant `gotorch.Version` must match the tag after removing a leading `v`; a mismatch is an error.

```powershell
powershell -NoProfile -File .github/scripts/generate-changelog.ps1 `
  -Version v1.0.0 -OutputPath RELEASE_NOTES.md
```

## Artifacts and checksums

`.github/scripts/build-release-artifacts.ps1` creates this layout:

```text
release-artifacts/
├── README.md
├── SHA256SUMS
├── SOURCE_SHA256SUMS
├── manifest.json
├── RELEASE_NOTES.md
└── bin/
    ├── windows-amd64/
    ├── linux-amd64/
    └── linux-arm64/
```

Each command under `cmd/` is built for every target with `CGO_ENABLED=0`, `-trimpath` and `-buildvcs=false`. Windows binaries carry `.exe`; other targets do not. `SOURCE_SHA256SUMS` lists SHA-256 hashes of the tracked source files at the tagged commit. `SHA256SUMS` covers every binary and `SOURCE_SHA256SUMS`. `manifest.json` records the version, tag, commit, Go version, targets, and size and hash of each binary.

```powershell
powershell -NoProfile -File .github/scripts/build-release-artifacts.ps1 `
  -OutputDir release-artifacts -Version v1.0.0 -AllowDirty
```

Consumers can verify a downloaded artifact set on Linux or macOS:

```bash
sha256sum -c SHA256SUMS
```

On Windows, compare the expected line from `SHA256SUMS` with:

```powershell
(Get-FileHash -Algorithm SHA256 .\bin\windows-amd64\gotorch.exe).Hash.ToLowerInvariant()
```

## Automation

Pushing an immutable `v*` tag starts the release workflow. Required checks run before any artifact is published: native verification matrix (`verify-release.ps1` on Windows AMD64, Linux AMD64, Linux ARM64), documentation validation, SIMD experiment tests/vet on all supported platforms, and accelerator contract/fallback tests (TPU/NPU/GPU build tags) on all supported platforms. The `release-gate` job aggregates these required checks; only after it passes does the workflow build the artifact set, generate release notes, upload the artifact bundle and create a GitHub release carrying the binaries, checksum files and manifest. The separate module publication workflow verifies the same native matrix before requesting the tag from the Go module proxy.

## Limits

- Checksums describe the tagged commit. Later changes to a mutable checkout are not covered.
- Race tests require cgo; they run on the Linux runners, not on the Windows runner.
- Workflow artifact retention is finite. The checksum files and manifest are attached to the GitHub release for longer-lived verification.
- A prerelease tag carries no backward-compatibility promise. See [versioning and public API compatibility](API_STABILITY.md).
- No release is published while a required verification job fails or the release readiness checklist is incomplete.

See [publishing on pkg.go.dev](PUBLISHING.md), [platform support](PLATFORMS.md) and [testing and benchmarks](TESTING_BENCHMARKS.md).
