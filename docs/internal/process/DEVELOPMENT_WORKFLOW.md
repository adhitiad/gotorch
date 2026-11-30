# Development Workflow

## Branch model

- `main` is the only branch authorized for commits and pushes in this repository. Do not commit or push to `adhitiad_gpt`, feature branches or any other branch unless the repository owner explicitly instructs it in the current conversation.
- Keep one task per change and report the exact task ID in the commit and pull request.
- Never force-push, rewrite history or overwrite another contributor's work. Never commit secrets or generated build outputs.

## Commit convention

Use Conventional Commits: `feat`, `fix`, `docs`, `chore`, `test`, `perf`, `refactor`, `build`, `ci` and `security`. Include the phase/task ID where appropriate, for example `feat(P01-003): add tensor constructors`. Keep each commit focused and explain why the change is needed.

## Task lifecycle

1. Select a single unchecked Task ID from [`docs/internal/planning/TASK.md`](../planning/TASK.md).
2. Confirm the task's dependencies and check for an existing issue/PR or active owner.
3. Define scope, API impact, files, tests, risks and acceptance criteria.
4. Implement the smallest reviewable vertical slice.
5. Add/update tests and documentation. Update the canonical task checklist only after verification.
6. Run `gofmt`, `go test ./...`, `go vet ./...`, `pwsh -NoProfile -File .github/scripts/validate-docs.ps1` and relevant race/fuzz/benchmark/platform checks.
7. Mark the task checkbox complete only after those checks pass; keep the status summary in `README.md`, `docs/internal/planning/TASK.md` and `docs/internal/process/FILE_MAP.md` consistent.
8. Open a PR against `main`, link the Task ID and issue, and report exact evidence.

## Review priorities

Correctness, numerical semantics, memory safety, concurrency, security, API compatibility, portability, maintainability and performance evidence—in that order.

## Change size

Prefer small, reviewable pull requests. Split broad work into independently verifiable changes. Avoid mixing architecture redesign with unrelated formatting or cleanup.
