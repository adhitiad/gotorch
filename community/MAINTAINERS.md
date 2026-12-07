# Maintainers

## Current status
The repository owner is the current project lead. No additional maintainer team is declared by this document.

## Responsibilities
- Triage issues and identify duplicates.
- Review correctness, tests, API compatibility, and security implications.
- Keep roadmap status evidence-based.
- Maintain documentation, CI, and release quality.
- Communicate decisions and review feedback respectfully.

## Responsibility areas

Ownership is currently concentrated in one person; the areas below name
accountability and review gates, not separate staff. `.github/CODEOWNERS`
mirrors this mapping — update both in the same change when ownership moves.

| Area | Scope | Current owner | Review gate |
|---|---|---|---|
| Foundation contracts | `src/dtype`, `src/shape`, `src/storage`, `src/errs`, `src/platform`, `src/machine`, `src/device` | Project lead (`@adhitiad`) | ADR required for contract changes (see `docs/public/adr/`) |
| Tensor, autograd, numerics | `src/tensor`, `src/autograd`, `src/compute`, `src/linalg`, `src/ragged`, `src/sparse`, `src/rng` | Project lead (`@adhitiad`) | Pure Go reference plus differential tests for optimized paths |
| Memory, scheduling, runtime | `src/memory`, `src/scheduler`, `src/runtime` | Project lead (`@adhitiad`) | Race/leak/stress evidence for concurrency or lifetime changes |
| Compiler | `src/compiler` | Project lead (`@adhitiad`) | Graph-contract and IR-version compatibility review |
| Models and training | `src/nn`, `src/transformer`, `src/peft`, `src/optim`, `src/training`, `src/inference`, `src/generation`, `src/quantization`, `src/audio`, `src/vision`, `src/multimodal` | Project lead (`@adhitiad`) | Numerical/gradient evidence; no capability claim beyond tested subsets |
| Data and interoperability | `src/data`, `src/interop`, `src/hub`, `src/registry`, `src/extension` | Project lead (`@adhitiad`) | Untrusted-input limits and compatibility fixtures for format changes |
| Distributed and serving | `src/distributed`, `app/serving` | Project lead (`@adhitiad`) | Security review mandatory; no production claim without authenticated transport evidence |
| Accelerators (experimental) | `src/accelerator`, `src/gpu`, `src/tpu`, `src/npu` | Project lead (`@adhitiad`) | Promotion to supported requires hardware evidence per `docs/public/guides/API_STABILITY.md` |
| Tooling and diagnostics | `src/cli`, `src/inspect`, `src/profiler`, `cmd/` | Project lead (`@adhitiad`) | CLI contract and docs-validation checks |
| Governance, release, security | `community/`, `.github/`, `.agent/`, `docs/` | Project lead (`@adhitiad`) | Project-lead approval for release and security-process changes |

## Becoming a maintainer
There is no automatic promotion threshold. The project lead may invite contributors after sustained high-quality work, dependable reviews, good judgment, and constructive community participation.

## Access
Use least-privilege GitHub permissions. Enable multi-factor authentication. Never share credentials or use personal tokens in CI. Review access periodically and remove it when no longer needed.
