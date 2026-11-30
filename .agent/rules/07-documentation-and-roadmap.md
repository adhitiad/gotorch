# Documentation and Roadmap Rules

- the local maintainer task checklist is the canonical source for P0–P17 task IDs, dependencies, status and checklists.
- Every completed task must have its matching checkbox ticked in the local maintainer task checklist in the same change that implements it, and only after verification. An in-progress task remains unchecked.
- Work that has no task ID in the local maintainer task checklist must be recorded in the local off-task log with date, scope, files, verification and status. That file is an event log, not a second roadmap; never invent task IDs or duplicate phase statuses there.
- Update architecture docs when a contract or subsystem boundary changes.
- Mark planned, implemented, experimental and deprecated capabilities distinctly.
- Never describe a roadmap item as implemented until tests and acceptance criteria pass.
- Keep `README.md` concise; put detailed design in `docs/`.
- Every phase must have deliverables, dependencies, tests and exit criteria.
- Record material architecture decisions as ADRs under `docs/public/adr/`.
- Run `pwsh -NoProfile -File .github/scripts/validate-docs.ps1` before marking a documentation or API task complete; it checks links, usage-page coverage and status consistency.
