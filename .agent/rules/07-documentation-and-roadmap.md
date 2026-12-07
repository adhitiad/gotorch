# Documentation and Roadmap Rules

- `docs/internal/planning/TASK.md` is the canonical source for P0–P28 task IDs, dependencies, status and checklists.
- `docs/internal/planning/TASK_**.md` files are the canonical detailed engineering/gap-closure checklists (e.g. `TASK_2.md` cross-subsystem, `TASK_3.md` production readiness, `TASK_13.md` production hardening). When an item maps to a TASK.md ID, keep statuses consistent; TASK_**.md items may be tracked as canonical engineering gaps even without a Pxx-yyy ID.
- Every completed task/item must have its matching checkbox ticked in the relevant canonical checklist (`TASK.md` and/or the mapped `TASK_**.md`) in the same change that implements it, and only after verification. An in-progress task remains unchecked.
- Work that has no task ID in `TASK.md` and no applicable item in any `TASK_**.md` must be recorded in `docs/internal/process/off-task.md` with date, scope, files, verification and status. That file is an event log, not a roadmap; never invent task IDs or duplicate statuses there.
- Update architecture docs when a contract or subsystem boundary changes.
- Mark planned, implemented, experimental and deprecated capabilities distinctly.
- Never describe a roadmap item as implemented until tests and acceptance criteria pass.
- Keep `README.md` concise; put detailed design in `docs/`.
- Every phase must have deliverables, dependencies, tests and exit criteria.
- Record material architecture decisions as ADRs under `docs/public/adr/`.
- Run `pwsh -NoProfile -File .github/scripts/validate-docs.ps1` before marking a documentation or API task complete; it checks links, usage-page coverage and status consistency.
