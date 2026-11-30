# File Map

- `AGENTS.md`: root-level agent instructions.
- `.agent/rules/`: project, Go, tensor/memory, compute, distributed, testing, security, documentation rules.
- `.agents/skills/`: phase implementation, CPU kernel, public API, distributed feature, and review playbooks.
- `.agent/workflows/`: issue-to-implementation and release-readiness workflows.
- `.agent/templates/`: implementation plan and review checklist.
- `docs/`: architecture, contracts, CPU, distributed, memory, roadmap, development, tests, platforms, security, glossary, ADRs.
- `docs/usage/{id,en,jp,zh}/`: per-package and per-executable usage guides (one file per topic plus a language index).
- `.github/`: CI and issue templates.
- Root build files: `go.mod`, `Makefile`, `.gitignore`, `CONTRIBUTING.md`, `CHANGELOG.md`.

Implementation status: P0–P10 are implemented; P11 is partial (`P11-001`–`P11-009` complete, `P11-010`–`P11-011` open); P12 and P13 remain planned. See [the canonical task list](TASK.md) for exact checkbox state.

- `gotorch.go` and `gotorch_test.go`: minimal root package and scaffold smoke test.
