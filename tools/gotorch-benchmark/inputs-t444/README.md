# GoTorch TASK_44 T44.4 clean-tree reproducibility artifacts

Raw evidence for T44.4. Methodology, comparisons and caveats are in
`docs/internal/audit/TASK_44_VERIFICATION_T44.4.md`. Environment, pins and
exact commands are in `environment.txt`.

Clean-tree method: all measurements below were produced from a separate
git worktree checked out at commit
`4372b786676734d28fa5ab54f5412f430b826dad` with an empty
`git status --porcelain` (collector records `git_dirty=false`). The main
working tree intentionally still carries an unrelated, owner-directed
uncommitted formatting change in `docs/internal/planning/TASK_47.md`;
it is not part of any measured code state.

| Path | Meaning |
|---|---|
| `clean-collector/purego/`, `clean-collector/simd/` | TASK_12 collector reruns with the exact T44.1 filter/name-filter from the clean worktree |
| `dispatch-{default,simd,blas,blas-nolib}.json`, `env-*.json` | Backend-selection snapshots per build variant from the clean worktree |
| `go-fullforward-1t-clean.log`, `go-incremental-1t-clean.log` | Go pinned model tests (binaries built in the worktree), `GOMAXPROCS=1` |
| `pytorch-{fullforward,incremental}-1t-clean.{log,json}` | PyTorch harnesses, `--threads 1`, clean-session repeats |
| `rss-*-clean.json` | External peak-RSS sampler verdicts (same script as T44.3) |

Native CI for the same commit: Go CI run 49202733232 (success) and
Documentation validation run 49202733200 (success) —
https://github.com/adhitiad/gotorch/actions/runs/49202733232
