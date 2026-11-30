# Release Process

## Release principles
Releases are evidence-based. A documented plan is not complete merely because its documentation exists. Do not publish a stable release while required checks or platform claims remain unverified.

## Readiness checklist
- [ ] Release scope and supported platforms are explicit.
- [ ] Relevant unit, integration, fuzz, race, and numerical tests pass.
- [ ] Windows AMD64 and Linux AMD64 checks pass; Linux ARM64 status is recorded.
- [ ] gofmt, go vet, static analysis and the [supply-chain check](../docs/public/guides/SUPPLY_CHAIN.md) pass.
- [ ] Benchmarks are reproducible and compared against a documented baseline.
- [ ] Security review and [known limitations](../docs/public/guides/KNOWN_LIMITATIONS.md) are documented.
- [ ] Public API compatibility impact is classified under the [compatibility policy](../docs/public/guides/API_STABILITY.md).
- [ ] CHANGELOG and [migration notes](../docs/public/guides/MIGRATION.md) are complete and the [support policy](../docs/public/guides/SUPPORT_POLICY.md) covers the target version.
- [ ] Release artifacts are reproducible and checksummed.

## Versioning
Versioning follows the [public API compatibility policy](../docs/public/guides/API_STABILITY.md) and Semantic Versioning. Before `v1.0.0`, minor releases may change supported APIs; patch releases must remain backward compatible. Prereleases carry no compatibility promise. Tag releases as `vMAJOR.MINOR.PATCH`, keep tags immutable, and use a `/vN` module path for `v2` or later.

## Workflow
1. Open a release issue and define scope.
2. Freeze scope and resolve release-blocking issues.
3. Run the complete validation matrix and record evidence.
4. Update changelog, docs, and version metadata.
5. Obtain project lead approval.
6. Tag and publish release notes with known limitations and checksums.
7. Monitor issues and prepare a patch release if required.

## Automation

Tagging an immutable `v*` version starts the shared verification and release workflows. Verification runs natively on Windows AMD64, Linux AMD64 and Linux ARM64 before artifacts are built. The release workflow generates notes from `CHANGELOG.md`, builds every command for all three targets with `CGO_ENABLED=0` and `-trimpath`, then publishes the binaries together with `SHA256SUMS`, `SOURCE_SHA256SUMS` and `manifest.json`. The module publication workflow separately requests the tag from the Go proxy. The scripts and verification commands are documented in [release engineering](../docs/public/guides/RELEASE_ENGINEERING.md).

## Rollback
If an artifact is defective, mark the release as withdrawn, publish a clear advisory, and issue a corrected version. Never silently replace immutable release artifacts.
