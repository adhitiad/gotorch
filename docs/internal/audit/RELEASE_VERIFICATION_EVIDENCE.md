# Release Verification and Automation Evidence

- **Task IDs:** P13-006, P13-007
- **Review date:** 2026-11-30
- **Reviewed tree:** local `main` working tree containing all uncommitted P13 work through P13-007
- **Scope:** native release verification matrix, release workflow, changelog generation, artifact builds and SHA-256 checksums
- **Public counterparts:** `docs/public/guides/RELEASE_ENGINEERING.md`, `docs/public/guides/PUBLISHING.md`, `community/RELEASE_PROCESS.md`

## Result

A shared release verification script now runs the same checks on each supported native runner. Locally it passed for Windows AMD64 with Go 1.27.4: toolchain match, version validity, formatting, package listing, tests, vet, `CGO_ENABLED=0 -trimpath` package build, all six command binaries and the three published examples. Race verification is intentionally delegated to the Linux runners.

Release automation now generates notes from `CHANGELOG.md`, builds every command for Windows AMD64, Linux AMD64 and Linux ARM64, writes source and binary checksums, records a manifest, and creates a GitHub release from an immutable `v*` tag. A local dry run produced 18 binaries and 19 checksum entries; every entry was recomputed successfully.

## Implementation

| Area | Files | Contract |
|---|---|---|
| Verification | `.github/scripts/verify-release.ps1` | Fails on toolchain drift, invalid `gotorch.Version`, wrong target, unformatted Go, failed tests/vet/build, missing binaries or failing examples; runs race tests on Linux |
| Release workflow | `.github/workflows/release.yml` | Native matrix first, then artifact job, then GitHub release with notes, binaries, checksums and manifest |
| Proxy workflow | `.github/workflows/publish-go-module.yml` | Reuses the shared verification script before requesting the immutable tag from the module proxy |
| Notes | `.github/scripts/generate-changelog.ps1` | Selects the tag section from `CHANGELOG.md` or the `Unreleased` section; requires `gotorch.Version` to match the tag |
| Artifacts | `.github/scripts/build-release-artifacts.ps1` | Builds all commands for all targets with `CGO_ENABLED=0`, `-trimpath`, `-buildvcs=false`; writes `SOURCE_SHA256SUMS`, `SHA256SUMS`, `manifest.json` and artifact README |
| Developer entry points | `Makefile` | `make release-verify`, `make release-artifacts`, `make release-notes` |
| Public documentation | `docs/public/guides/RELEASE_ENGINEERING.md` | Verification matrix, local commands, artifact layout and checksum verification steps |
| Version guard | `gotorch_test.go` | Root version must be valid SemVer, not merely non-empty |

The release workflow uses `contents: read` for verification and artifact generation, and grants `contents: write` only to the final release job. Artifacts are uploaded before publication and retained for 90 days; checksum files and the manifest are attached to the GitHub release itself.

## Verification evidence

Commands were run from the repository root on Windows AMD64 with Go 1.27.4.

- `powershell -NoProfile -File .github/scripts/verify-release.ps1 -GOOS windows -GOARCH amd64 -AllowDirty` — passed. It ran `go list ./...`, `go test ./... -count=1`, `go vet ./...`, `go build -trimpath ./...`, six command builds and `go run ./cmd/examples inference|training|distributed`.
- `powershell -NoProfile -File .github/scripts/generate-changelog.ps1 -Version v0.1.0-alpha.1 -OutputPath <temp>\RELEASE_NOTES.md` — passed; extracted the current `Unreleased` section because no tagged heading exists yet.
- `powershell -NoProfile -File .github/scripts/build-release-artifacts.ps1 -OutputDir <temp>\gotorch-release-artifacts-test -Version v0.1.0-alpha.1 -AllowDirty` — passed; produced `windows-amd64`, `linux-amd64` and `linux-arm64` binaries for `dpo`, `examples`, `gotorch`, `inference`, `lora` and `sft`, plus `SOURCE_SHA256SUMS`, `SHA256SUMS`, `manifest.json` and `README.md`.
- Recomputed every line of the generated `SHA256SUMS` with `Get-FileHash` — 19 entries matched, covering 18 binaries and `SOURCE_SHA256SUMS`.
- `GOOS=windows GOARCH=amd64 go build ./...`, `GOOS=linux GOARCH=amd64 go build ./...` and `GOOS=linux GOARCH=arm64 go build ./...` — passed. These cross-builds support the artifact dry run but do not replace native Linux execution.
- Final repository checks: `gofmt -l .`, `git diff --check`, `powershell -NoProfile -File .github/scripts/validate-docs.ps1`, `go vet ./...`, `go build ./...` and `go test ./... -count=1` — passed.

Native Linux AMD64 and Linux ARM64 verification is defined in the workflow matrix but was not executed locally. The local host has no Linux Go toolchain, no running container engine and no ARM64 execution environment. No release tag was pushed and no remote workflow was started.

## Public API impact

No exported Go API changed. `gotorch.Version` remains `0.1.0-alpha.1`; the root test now enforces SemVer shape. New files are scripts, workflows and documentation. Generated release output is ignored at the repository root by `/release-artifacts/` and `/RELEASE_NOTES.md`.

## Limitations

- No commit, tag or push was made; the working tree is the unit of review.
- The release workflow and GitHub release creation have not run remotely because no tag was pushed.
- Local artifact generation used `-AllowDirty`; the workflow uses the clean-worktree guard.
- `SOURCE_SHA256SUMS` hashes tracked files from the checkout. On a release tag the checkout is clean and immutable; a dirty local run is only a dry run.
- Race tests run only on Linux runners. The Windows verification step records that skip explicitly.
- This work does not claim that a stable release is ready. The release readiness checklist still requires project lead approval and a fully verified tag; the later publication and supply-chain review is recorded in [Final Review Evidence](FINAL_REVIEW_EVIDENCE.md).
