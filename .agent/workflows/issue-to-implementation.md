# Workflow: Issue to Implementation

1. Read root `AGENTS.md`, `docs/internal/planning/TASK.md`, and `docs/internal/planning/TASK_2.md`.
2. Select the issue's Task ID (P0–P17) and verify dependencies are complete.
3. Check existing issue/PR ownership so another agent is not implementing the same task.
4. Confirm scope, acceptance criteria, public contracts and affected `src/` packages.
5. Pick the branch using the routing table in `docs/internal/planning/TASK.md`: matching accelerator branch when the task names one, otherwise `adhitiad_gpt`. Do not push to `main`; root `AGENTS.md` governs commit/push authorization.
6. Write an implementation plan covering files, API changes, tests and risks.
7. Implement the smallest end-to-end slice.
8. Test correctness, boundary conditions, concurrency, portability and security as applicable.
9. Update published docs/ADR and the relevant canonical checklist(s) (`TASK.md` and/or `TASK_2.md`) only after verification.
10. Open a PR to `adhitiad_gpt`; report exact commit, tests, unverified items and next unblocked task.
