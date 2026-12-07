# Workflow: Issue to Implementation

1. Read root `AGENTS.md`, `docs/internal/planning/TASK.md`, and the relevant `docs/internal/planning/TASK_**.md` workstream.
2. Select the issue's Task ID (P0–P28, or its mapped TASK_**.md item) and verify dependencies are complete.
3. Check existing issue/PR ownership so another agent is not implementing the same task.
4. Confirm scope, acceptance criteria, public contracts and affected `src/` packages.
5. Target `main` by default. Commit/push only when the repository owner explicitly instructs it in the current conversation, following the owner-specified branch/workstream in root `AGENTS.md` (an activated workstream may name an execution branch such as `adhitiad_gpt`; sync it to `main` only after review, green CI, and diff verification). Never force-push or rewrite history.
6. Write an implementation plan covering files, API changes, tests and risks.
7. Implement the smallest end-to-end slice.
8. Test correctness, boundary conditions, concurrency, portability and security as applicable.
9. Update published docs/ADR and the relevant canonical checklist(s) (`TASK.md` and/or the mapped `TASK_**.md`) only after verification.
10. Deliver to the target from step 5 (default `main`) only under the owner's instruction; report exact commit, tests, unverified items and next unblocked task.
