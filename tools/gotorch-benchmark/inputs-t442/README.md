# GoTorch TASK_44 T44.2 staging/dispatch optimization artifacts

Raw evidence for T44.2 (typed-view staging, typed reduction accumulation,
same-shape elementwise fast path). Methodology, profile ranking, before/after
tables and caveats are in
`docs/internal/audit/TASK_44_OPTIMIZATION_T44.2.md`. Host, commands and
provenance are in `environment.txt` in this directory.

| Path | Meaning |
|---|---|
| `profiles-before/` | Focused CPU/mem profiles captured before any T44.2 code change (per-benchmark, `-benchtime=2s`) |
| `before/*.txt` | Focused before benchmarks, collector settings (200 ms × 5), one fresh process per benchmark |
| `after/*.txt` | Same commands after the changes, same host/configuration |
| `after-collector/purego/` | TASK_12 collector rerun with the T44.1 filter after the changes (Pure Go build) |
| `after-collector/simd/` | Same collector rerun with `GOEXPERIMENT=simd` after the changes |

Provenance note: during this session an external `git reset` + pull moved
HEAD from `f49796e` to `221d31b` (documentation-only delta for `src/`:
`git diff f49796e..HEAD -- src cmd` is empty) and GitHub Desktop stashed the
working tree (`stash@{0}`). The T44.2 code and artifacts were restored
selectively from that stash. One `after-collector/simd` run therefore
accidentally measured pre-change code after the reset; it was discarded and
rerun with the restored final code. The retained `after-collector/simd/`
directory is the rerun only.
