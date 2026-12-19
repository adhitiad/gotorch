# Contributing to GoTorch

Thank you for helping improve GoTorch. Contributions include code, tests, benchmarks, documentation, architecture review, issue triage and community support.

## Before opening a pull request

1. Read the [public documentation index](docs/public/README.md), [architecture](docs/public/guides/ARCHITECTURE.md) and [core contracts](docs/public/guides/CORE_CONTRACTS.md).
2. Search existing issues and discussions. Identify the issue you are addressing and confirm that no other contributor is already implementing it.
3. For public API, numerical, concurrency, storage, compiler, platform or distributed protocol changes, read the [compatibility policy](docs/public/guides/API_STABILITY.md). Submit an architecture proposal and ADR before implementation when the change affects a fundamental contract.
4. New work targets `main`. Do not commit or push to another branch unless the repository owner explicitly instructs it in the current conversation.

## Contributor quick start

1. Open the repository root in your coding agent and load the repository instructions.
2. Read the [development and testing guide](docs/public/guides/TESTING_BENCHMARKS.md) and the [documentation index](docs/public/README.md).
3. Pick an open issue, confirm ownership with maintainers and review the relevant [usage guide](docs/public/usage/en/README.md) before editing.
4. Run the [progressive tutorials](docs/public/guides/PROGRESSIVE_TUTORIALS.md) to see the current inference, training and distributed APIs in use.

## Good first contributions

Starter issues are labelled `good first issue` on GitHub. If none are open, these entry points do not require a new public contract:

- Fix or extend one usage page under `docs/public/usage/en/`; keep fenced code blocks in sync across the language directories (`en`, `id`, `jp`, `zh`).
- Add a table-driven test for an edge case in an existing `src/<package>` test file (invalid shape, overflow, double close, cancellation).
- Add a benchmark case for an existing kernel, with hardware, Go version, CPU features and thread settings recorded.
- Improve an example under `cmd/examples/` or `cmd/inference/`.
- Verify a supported platform (Windows AMD64, Linux AMD64, Linux ARM64) and report exact commands and results.

Comment on the issue before you start so work is not duplicated. For a new operator, kernel or public API, read the [architecture](docs/public/guides/ARCHITECTURE.md) and [core contracts](docs/public/guides/CORE_CONTRACTS.md) first: every optimized kernel needs a Pure Go reference and differential tests, and every tensor-returning API must declare its ownership class.

## Documentation and API checks

Documentation is part of the implementation, not an afterthought. Before opening a pull request that touches Markdown, YAML or PowerShell, run:

```PowerShell
.github/scripts/validate-docs.ps1
```

The same command runs in the documentation validation workflow. It checks conflict markers, trailing whitespace, relative Markdown links, one usage page per `src/` package and `cmd/` executable, package doc comments, language indexes, public/private separation and the absence of planning markers in published prose.

For API changes, classify the change under the [compatibility policy](docs/public/guides/API_STABILITY.md), run `go doc ./src/<package>` and confirm that the matching page under `docs/public/usage/<language>/` still describes the shipped API. Mark planned capabilities as planned; never describe an interface or TODO as implemented.

## Repository structure

- Reusable Go packages and package tests belong under `src/<package>/`.
- Executables belong under `cmd/<name>/main.go`.
- Application composition and external adapters belong under `app/<name>/`.
- Do not add reusable framework packages at the repository root. Keep the root package facade small.
- Documentation intended for users belongs under `docs/public/`. Maintainer records are kept locally and are not part of the published tree.

## Development requirements

- Keep changes focused and reviewable.
- Add or update tests and documentation with behavior changes.
- Run `gofmt`, `go test ./...` and `go vet ./...`; run race, fuzz and benchmark checks when relevant.
- Record exact commands, environment and results. State explicitly which checks were not run.
- Report platform coverage honestly. Do not claim performance improvements without reproducible benchmark evidence.
- Do not commit secrets, local environment files, generated binaries or private data.

## Extension and model submission requirements

- Extensions must follow `docs/public/guides/EXTENSION_POLICY.md`: stable descriptor, declared capabilities, API-version compatibility, no credential-like metadata, and no bypass of core validation.
- In-process extension registration is not a sandbox. Untrusted third-party code requires process isolation/sandboxing before it can be treated as safe.
- Model/artifact submissions must include verifiable metadata (checksums/manifests as applicable), source/license/provenance notes, and supported runtime/architecture/dtype claims backed by tests or evidence. Do not treat checksums as identity authentication or signatures.
- New remote hub/provider integrations must be optional, provider-neutral at core boundaries, revision-pinned, and covered by security/compatibility tests.

## Pull request process

Use the pull request template, link related issues, describe compatibility/security impact and list verification results. Do not merge with failing required checks or unresolved blocking feedback.

## Community standards

Participation is subject to the [Code of Conduct](community/CODE_OF_CONDUCT.md). See [Governance](community/GOVERNANCE.md), [Support](community/SUPPORT.md) and [Security Policy](community/SECURITY.md).

## License

By contributing, you agree that your contributions are provided under the repository's [MIT License](LICENSE), subject to applicable law.
