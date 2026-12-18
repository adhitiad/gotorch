# Workflow: Release Readiness

- Confirm all relevant task/item checklists and phase exit gates in `TASK.md` and the mapped `TASK_**.md` workstream(s) are satisfied.
- Review public API and compatibility notes/ADRs.
- Run full tests, race tests, vet, fuzz smoke tests and benchmarks as applicable.
- Validate Windows AMD64 and Linux AMD64 primary builds and Linux ARM64 compatibility tests.
- Audit dependencies and model/parser/distributed security boundaries.
- Verify documentation, changelog, examples and license status.
- Confirm no secrets, generated artifacts or temporary files are committed.
- Ensure required CI passes on `main` (the default target branch) before tagging; follow a different owner-activated workstream branch only when the repository owner explicitly instructs it in the current conversation, per `AGENTS.md`, and sync it to `main` only after review, green CI, and diff verification.
- Produce a release report with known limitations and reproducible verification evidence.
