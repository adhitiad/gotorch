# Agent Rules and Workflows

This directory contains GoTorch-specific engineering rules, reusable workflows and templates.

- `rules/`: mandatory engineering constraints by domain.
- `workflows/`: repeatable multi-step procedures for issue-to-implementation and release readiness.
- `templates/`: implementation-plan and review templates.

Portable reusable agent skills live in the standard project location `.agents/skills/<skill>/SKILL.md`. The root `AGENTS.md` is the common entry point; `docs/internal/planning/TASK.md` and the relevant `docs/internal/planning/TASK_**.md` workstreams are the canonical checklists.

Do not keep duplicate skill copies here. If a skill changes, update its one canonical file under `.agents/skills/`.
