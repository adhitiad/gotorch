# GitHub Copilot instructions

Follow the same repository-wide contract as every other coding agent:

1. Read the root [`AGENTS.md`](../AGENTS.md).
2. Read `docs/internal/planning/TASK.md` and the relevant `docs/internal/planning/TASK_**.md` workstream, then select one unchecked task/item whose dependencies are complete.
3. Read the relevant rules in [`.agent/rules/`](../.agent/rules/) and skill in [`.agents/skills/`](../.agents/skills/).
4. Put reusable Go code under `src/`, executables under `cmd/`, and application composition under `app/`. Preserve the root `gotorch.go` facade.
5. Update tests, documentation and the relevant canonical checklist(s). Do not mark work complete before verification.
6. Do not commit/push until explicitly authorized by the repository owner; when instructed, push only to `main`.

`AGENTS.md`, `TASK.md`, and the mapped `TASK_**.md` workstream are the authoritative instruction and task sources; do not create a separate Copilot roadmap.
