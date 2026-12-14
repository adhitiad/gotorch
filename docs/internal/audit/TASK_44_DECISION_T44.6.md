# TASK 44 — Final Competitive-Readiness Decision T44.6

> **Status:** T44.6 complete 2026-12-14. This record is the maintainer
> decision for TASK_44: per-workload/platform verdicts below, no global
> ranking, no release or version change.
> **Code under decision:** `4372b786676734d28fa5ab54f5412f430b826dad`
> (src identical at HEAD `04abc53`; native CI green, §5).
> **Owner target recorded 2026-12-14:** "at least faster than PyTorch if
> it cannot beat Burn and Candle." Verdict on that target: **not met on
> any comparable workload** (§2). The follow-up needed to pursue it is
> proposed separately as TASK_48 (drafted with this record).

Verdict definitions used below: **Pass** = GoTorch best supported
configuration matches or beats the fastest comparable external median
within materiality (CV ≤20% both sides). **Partial** = comparable
measurement exists and is reproducibly behind by the stated factor
(evidence complete, performance verdict negative). **Blocked** = cannot
be compared on this host/artifact (unsupported or not run, reason stated).

## 1. Kernel workloads W1, 1-thread stratum (Windows AMD64 host)

Go column = best supported GoTorch configuration per workload with
backend selection proven by dispatch snapshot (T44.1/T44.4 records).

| Workload | Go best (config) | PyTorch eager | Fastest external | Verdict |
|---|---|---|---|---|
| add n=65536 | 75,346 ns/op (SIMD-selected) | 11,412 | Candle 8,793 | **Partial** — 6.6× behind PyTorch, 8.6× behind fastest |
| relu n=65536 | 228,535 ns/op (Pure Go; no SIMD selection) | 8,635 | Candle 6,065 | **Partial** — 26× behind PyTorch (clean row CV-flagged, §4) |
| reduction-sum 1M | 776,812 ns/op (Pure Go) | 93,588 | Candle 39,019 | **Partial** — 8.3× behind PyTorch |
| matmul-64 | 218,191 ns/op (Pure Go) | 8,274 | Candle 5,896 | **Partial** — 26× behind PyTorch |
| matmul-256 | 673,803 ns/op (OpenBLAS 1T) | 338,508 | Burn 168,551 | **Partial** — 2.0× behind PyTorch, closest kernel gap |
| mlp-forward batch=1 | 47,131 ns/op (Pure Go) | 25,516 | Candle 2,954 | **Partial** — 1.8× behind PyTorch (pairing caveat retained) |

No workload is a Pass. Multi-thread: the only matched 4T pairs are add
(Go workers=4 99–101k vs Candle rayon-4 2,718; ≈37× behind) and
matmul-256 OpenBLAS w4/effective-3 (372–397k vs Candle 4T 111,036;
partially comparable thread composition) — both Partial. The 12T bridge
is external-only except OpenBLAS default-policy matmul-256 (597,039;
6.5× behind PyTorch 12T 92,393) — Partial for that row, Blocked for the
rest (no Go 12-worker rows exist).

## 2. PyTorch-parity target assessment (owner direction 2026-12-14)

Target: "at least faster than PyTorch" on comparable workloads.
**Not met anywhere comparable.** Distances to PyTorch eager (same
stratum): mlp 1.8×, matmul-256 2.0×, add 6.6×, sum 8.3×, matmul-64 26×,
relu 27×, model full-forward step 32×, model KV decode step 54×.
Burn/Candle remain ahead of PyTorch on most of these workloads as well,
so the stretch goal is strictly harder than the minimum target.
Closing even the minimum target requires kernel-level work (vectorized
relu/reduction with registry selection, unrolled elementwise kernels,
direct-output GEMM, per-step inference overhead removal), proposed as
TASK_48. No subset of current evidence supports a parity claim.

## 3. Real-model lanes (SmolLM2-135M pinned, 1 thread)

| Lane | GoTorch | PyTorch | Verdict |
|---|---|---|---|
| Full-forward (load / TTFT / step) | 6,283–6,971 ms / 2,676–2,805 ms / 2,895–3,019 ms | cold load 5,416 ms / 86–92 ms / 93–94 ms | **Partial** — ≈31× behind per step; cold load comparable (~1.2×, scopes differ) |
| Incremental KV (prefill / decode) | 2,555–2,678 ms / 2,169–2,262 ms, bit-parity vs full-forward | 91–100 ms / 41–42 ms | **Partial** — ≈28× prefill, ≈54× decode behind |
| GGUF incremental | unsupported (loader rejects tied-embedding artifact before assembly) | not run (no GGUF runtime on host) | **Blocked** |
| TensorFlow / Candle / Burn model lanes | — | — | **Blocked** (no matching harness/path; retained T37/T43 status) |

## 4. Attribution of T44.2 improvements and remaining gaps

- **Staging/copy/allocation removal (dominant T44.2 gain):** typed-view
  borrowing eliminated per-call decode/encode buffers — SIMD B/op −75%
  (1,048,912 → 262,480 at n=65536), reduction B/op 8,388,648 → 32,
  OpenBLAS B/op −83%. Latency followed allocation: SIMD add −75%,
  reduction −81%, reference elementwise −64…−74% (index-math removal).
- **Kernel arithmetic changed nowhere.** Remaining gaps are kernel
  throughput (scalar relu, float64-promoted reference loops, scalar
  matmul), per-step fixed overheads (tape creation/registration in the
  KV path, dispatch validation), and coverage restrictions (SIMD
  registry selection limited to add/sub/mul; no OpenBLAS n=64 size;
  compiler matmul gate). Thread coordination contributes only where
  measured (OpenBLAS effective-thread caps, worker-scaling rows) and is
  never used to merge strata.

Flagged rows carried forward (warnings, not verdicts): clean-session
relu CV 49.0% (inconclusive row); Pure Go matmul worker-scaling w4
+12.1% vs T44.1 persisting across two post-change sessions on an
untouched path (drift, §T44.4 record); OpenBLAS w4/t4 after-row CV 22.8%.

## 5. Platform verdicts and final checks

| Platform | Correctness/native CI | Comparative benchmarks |
|---|---|---|
| Windows AMD64 | **Pass** (Go CI `test` job + full local suites) | **Partial** — measured, behind (§1–§3) |
| Linux AMD64 | **Pass** (CI `test` + SIMD + OpenBLAS bench jobs) | **Blocked** — Go-only CI bench smokes; no external-framework comparison run on Linux |
| Linux ARM64 | **Pass** (CI `test` + SIMD experiment jobs) | **Blocked** — no comparative benchmarks run |
| GPU/TPU/NPU | Contract tests only (CI) | Out of scope — no claim made |
| Multi-host distributed | — | Out of scope (TASK_31) |

Final checks for this decision: native CI on the decided commit —
Go CI run 49202733232 success (all test/SIMD/OpenBLAS/accelerator/Rust
jobs; API-compat gate skipped on push by workflow design) and
Documentation validation run 49202733200 success; local `go test ./...`
pass on this source state; focused race run PASS (T44.2 record; full
race stage inside the Linux CI job); `go vet` clean (default/SIMD/BLAS),
`gofmt` clean, docs validation pass, benchmark artifacts parse and are
retained (`inputs-t44`…`inputs-t444` + records T44.0–T44.4).

## 6. Decision

TASK_44's evidence mission is complete: every proposed comparison was
either measured with backend-selection proof or explicitly classified
unsupported/not-run with reasons, optimizations were profile-driven and
re-measured clean, and documentation now matches measured behavior
(T44.5). Competitively, GoTorch's best supported CPU configurations are
**behind PyTorch eager on every comparable workload measured here**
(closest: MLP 1.8×, matmul-256 2.0×), and behind the fastest external
framework by larger margins on most. No blanket compatibility or
superiority claim is made in either direction beyond these
workload-specific, host-specific measurements. Pursuing the owner's
PyTorch-parity target requires the follow-up work proposed as TASK_48;
TASK_44 itself makes no further code changes.
