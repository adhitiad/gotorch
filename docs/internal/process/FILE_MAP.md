# File Map

- `AGENTS.md`: root-level agent instructions.
- `.agent/rules/`: project, Go, tensor/memory, compute, distributed, testing, security, documentation rules.
- `.agents/skills/`: phase implementation, CPU kernel, public API, distributed feature, and review playbooks.
- `.agent/workflows/`: issue-to-implementation and release-readiness workflows.
- `.agent/templates/`: implementation plan and review checklist.
- `docs/`: architecture, contracts, versioning and compatibility, CPU, distributed, memory, roadmap, development, tests, platforms, security, glossary, ADRs, progressive tutorials.
- `docs/public/usage/{id,en,jp,zh}/`: per-package and per-executable usage guides (one file per topic plus a language index).
- `.github/`: CI, scheduled stress and baseline workflows, release workflow, issue templates, `.github/scripts/validate-docs.ps1` for documentation/API checks, `.github/scripts/collect-benchmarks.ps1` for benchmark artifacts, `.github/scripts/{verify-release,generate-changelog,build-release-artifacts}.ps1` for release verification, notes and checksums, and `.github/scripts/verify-supply-chain.ps1` for dependency, license and import checks.
- `src/{memory,scheduler,distributed}/stress_test.go`: build-tagged bounded stress and leak checks selected by `make stress`.
- `cmd/examples/`: runnable progressive inference, training and distributed tutorials; `make examples` and CI execute them.
- `cmd/gotorch/`: reference CLI with process-level contract and extension-boundary integration tests.
- `src/extension/`: compile-time descriptor registry with integration tests against model-registry validation.
- `docs/public/guides/RELEASE_ENGINEERING.md`: published verification matrix, changelog generation, artifact layout and checksum instructions.
- `docs/public/guides/{KNOWN_LIMITATIONS,SUPPORT_POLICY,MIGRATION,DEPENDENCIES,SUPPLY_CHAIN,ARCHITECTURE_REVIEW}.md`: published limits, support windows, migration rules, license inventory, supply-chain policy and reviewed architecture boundaries.
- `docs/public/guides/{GPU_BACKEND,TPU_ADAPTER,NPU_ADAPTER,ACCELERATOR_EVIDENCE}.md`: published accelerator reference paths, adapter guides and recorded parity/benchmark evidence.
- `docs/public/adr/0010-dependency-license-and-supply-chain-policy.md`: accepted decision for the recorded dependency allowlist and integrity checks.
- Root build files: `go.mod`, `Makefile`, `.gitignore`, `CONTRIBUTING.md`, `CHANGELOG.md`.

Implementation status: P0–P11 are implemented; `P12-001`, `P12-002`, `P12-003`, `P12-004`, `P12-005`, `P12-006`, `P12-007` and `P12-008` are implemented; `P13-001`/`P13-002`/`P13-003`/`P13-004`/`P13-005`/`P13-006`/`P13-007`/`P13-008`/`P13-009`/`P13-010` are implemented and none remain open. See [the canonical task list](../planning/TASK.md) for exact checkbox state. Model and distributed boundary evidence is in [Model and Distributed Boundary Security Review](../audit/MODEL_DISTRIBUTED_SECURITY_REVIEW.md); stress and baseline evidence is in [Stress and Baseline Evidence](../audit/STRESS_AND_BASELINE_EVIDENCE.md); release evidence is in [Release Verification and Automation Evidence](../audit/RELEASE_VERIFICATION_EVIDENCE.md); final publication and supply-chain evidence is in [Final Review Evidence](../audit/FINAL_REVIEW_EVIDENCE.md). `P14-001`, `P14-002`, `P14-003`, `P14-004`, `P14-005`, `P14-006` and `P14-007` are implemented and none remain open. `P15-001`, `P15-002`, `P15-003`, `P15-004`, `P15-005` and `P15-006` are implemented; `P16-001`, `P16-002`, `P16-003`, `P16-004`, `P16-005` and `P16-006` are implemented; `P17-001`, `P17-002`, `P17-003`, `P17-004`, `P17-005` and `P17-006` are implemented; none remain open for the 1.0.0 accelerator target.

- `gotorch.go` and `gotorch_test.go`: minimal root package and scaffold smoke test.
- `src/cabi/` and `cmd/gotorch-cabi/`: opt-in flat C ABI export (ADR-0024/0025) — pure-Go core behind a `gotorch_cabi`-tagged cgo shim, stable consumer header `src/cabi/gotorch.h`, C e2e harness in `src/cabi/testdata/e2e/`, and the `cabi-export` CI job; the default build graph stays zero-CGO.
