# Changelog

All notable changes will be documented here.

## Unreleased

- Synchronized the published version to `0.1.2` across source, build, documentation and CLI examples after the `v0.1.2-rc` tag.

## [0.1.2] - 2026-11-30

- Added initial architecture and agent-governance documentation scaffold.
- Recorded full-framework, hybrid CPU, and first-class distributed decisions.
- Defined the engineering roadmap and platform support policy.
- Defined semantic versioning and public API compatibility rules.
- Added bounded Go fuzz targets for model parsers, tensor and message serialization, shapes, graph validation and distributed boundaries.
- Hardened untrusted model, graph and distributed message boundaries: checked wire lengths before allocation, copied decoded identifiers, rejected unknown message types and malformed graphs, bounded tensor arithmetic and corrected membership rank remapping.
- Corrected graph identity so every graph receives a non-zero stable identifier; plans and memory plans now inherit that identifier.
- Updated `github.com/ebitengine/purego` to v0.11.3.
- Added bounded stress and resource leak checks for memory pools, schedulers, in-memory transports and canceled collectives under the `stress` build tag.
- Added a reproducible benchmark collector, scheduled baseline artifacts for Windows AMD64, Linux AMD64 and Linux ARM64, and published baseline methodology and recorded results.
- Added shared native release verification for Windows AMD64, Linux AMD64 and Linux ARM64, including toolchain, formatting, test, vet, race, build and example checks.
- Added release automation that generates notes from `CHANGELOG.md`, builds command binaries for all supported targets and publishes SHA-256 checksums with a source manifest.
- Published known limitations, a version support policy and upgrade/migration notes with links from the public documentation index and release procedure.
- Completed the final architecture, dependency-license and supply-chain review: recorded the two-module allowlist with license hashes, added a repeatable supply-chain check, and documented the reviewed boundaries and residual limits.
