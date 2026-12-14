# TASK 48 — Baseline Freeze T48.0

> **Status:** T48.0 complete 2026-12-14. Owner approved the TASK_48 scope
> on 2026-12-14 ("ok setuju" in response to the TASK_44 T44.6 record and
> the proposal summary); implementation of T48.1+ may proceed.
> **Frozen code baseline:** `4372b786676734d28fa5ab54f5412f430b826dad`.
> `src/`/`cmd/` are byte-identical at current HEAD `04abc53`
> (`git diff 4372b78..HEAD -- src cmd` is empty; intervening commits are
> documentation/benchmark-artifact chores), so all TASK_44 measurements
> apply unchanged as the before-state for TASK_48.
> **Native CI on the baseline commit:** Go CI run 49202733232 success;
> Documentation validation run 49202733200 success.

## Frozen comparison numbers (same host, 1T, medians)

From the TASK_44 clean session (`4372b78`, `git_dirty=false`) and the
T44.1 pinned external harnesses. Full tables: TASK_44 records T44.1–T44.4.

| Workload | Go best supported | PyTorch eager | Gap to PyTorch |
|---|---:|---:|---:|
| add f32 n=65536 | 75,346 ns/op (SIMD-selected) | 11,412 | 6.6× |
| relu f32 n=65536 | 228,535 ns/op (Pure Go, interim) | 8,635 | 26× |
| reduction-sum f32 n=1048576 | 776,812 ns/op (Pure Go, typed accumulation) | 93,588 | 8.3× |
| matmul f32 64×64 | 218,191 ns/op (Pure Go) | 8,274 | 26× |
| matmul f32 256×256 | 673,803 ns/op (OpenBLAS 1T, post-T44.2 focused) | 338,508 | 2.0× |
| mlp-forward batch=1 | 47,131 ns/op | 25,516 | 1.8× |
| SmolLM2 full-forward step | 3,018.5 ms | 93.1 ms | 32× |
| SmolLM2 KV decode step | 2,261.9 ms | 41.9 ms | 54× |

Kernel-only diagnostics frozen from T44.1/T44.2: SIMD add kernel
24,379 ns/op at n=65536 (end-to-end 75–83k after T44.2); SIMD relu
kernel 548,757 ns/op (effectively scalar despite vectorized source —
per-iteration broadcast + string switch, profiled in T48.1).

No re-measurement was needed for the freeze: harness pins are unchanged
(torch 2.15.0+cpu, transformers 5.10.1, TF 2.22.0, Candle 0.11.1,
Burn 0.19.0, Python 3.14.5) and the code state is identical. Any
threshold for claiming progress in T48.1+ is the TASK_12 policy
(≥10% materiality, CV ≤20%) against these frozen medians on this host,
plus a clean-tree repeat at the end (T48.5).
