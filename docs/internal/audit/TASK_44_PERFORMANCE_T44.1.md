# TASK 44 — Performance Record T44.1: Same-Host Optimized CPU Backend Comparison

> **Status:** T44.1 interim series complete 2026-12-14 (one local session).
> T44.2–T44.6 remain open; a clean-tree second session is owned by T44.4 and
> is **not** claimed here.
> **Baseline:** `main` at `f49796ed4489beb3d671968bd07475d87ce1b9dd`, recorded
> `git_dirty=true` in every collector artifact. The dirty state is the
> uncommitted T44.0 documentation/artifact set, left uncommitted by owner
> decision for this series; no `src/`/`cmd/` file was changed by T44.1.
> **Host:** Windows AMD64, AMD Ryzen 5 5600G (6C/12T), 16,424,173,568 bytes
> usable RAM, Windows 11 Pro for Workstations 10.0.28000, "Performa tinggi"
> power scheme. Full record: `tools/gotorch-benchmark/inputs-t441/environment.txt`.
> **Scope reused:** TASK_12 collector/schema/statistics, TASK_37/TASK_43 W1
> workload definitions and isolated harnesses, TASK_28 coverage contract.
> No new benchmark system, package, dependency, or version was introduced.
> **Non-claims:** no clean-tree baseline, no second-session repeat, no
> incremental-KV timing, no comparable cross-framework memory metric, no
> GPU/TPU/NPU or multi-host claim, no aggregate ranking, no version change.

## 1. Methodology

### 1.1 Workloads and strata

W1 definitions are reused unchanged from TASK_37/TASK_43: `elementwise-add-n65536`,
`elementwise-relu-n65536`, `reduction-sum-n1048576`, `matmul-n64`, `matmul-n256`
(all float32, contiguous), plus `mlp-forward-batch1` (partially comparable,
retained pairing caveat from T37.2/T43.3). Go-side additions are labelled
Go-only diagnostics wherever no external pair exists: smaller sizes
(add/mul n=256/4096, matmul n=8), the SIMD threshold sizes, OpenBLAS n=32/128
and all float64 OpenBLAS rows.

Strata, kept separate throughout:

- **1T** — one compute thread everywhere (tightest comparison).
- **4T matched** — Go `workers=4` vs external threads/rayon = 4. Comparable
  pairs exist only where a Go 4-worker benchmark exists at the same shape
  (elementwise-add; OpenBLAS matmul-256 with its own thread composition).
- **12T bridge** — external 12-thread rows for continuity with TASK_43, plus
  the one Go row whose effective budget is 12 (OpenBLAS default policy,
  §4.2). GoTorch has no 12-worker kernel rows; none are implied.

### 1.2 Backend proof

Every GoTorch series is paired with `gotorch dispatch` snapshots for the
same operation/dtype/layout (`inputs-t441/dispatch-{default,simd,blas}.json`).
A row is called **SIMD-selected** or **OpenBLAS-selected** only when the
snapshot selects that backend for the operation. Rows that invoke a backend
object directly (`BenchmarkCPUElementwise`, `BenchmarkCPUWorkerScaling`,
`BenchmarkCPUComparativeMatMul`, …) are labelled **direct**; the snapshot is
their selection companion, per the T44.0 audit §4.3 rule. Correctness gates
ran before timing on both sides: Go benchmarks differential-check against
the Pure Go reference (`benchmarkCheckDifferential`), and each external
harness verifies against a float64 reference before timing.

### 1.3 Statistics

TASK_12 policy, unchanged: 5 samples per row (Go 200 ms benchtime × 5),
median reported with CV%. A difference is verdict-bearing only at ≥10%
materiality with CV ≤20% on both sides. Rows with CV >20% are retained,
flagged, and used for no verdict.

### 1.4 OpenBLAS provenance

No usable OpenBLAS existed locally: the environment variable was unset and
the SciPy/NumPy-bundled `libscipy_openblas*.dll` copies do not export the
plain `cblas_sgemm` symbol the Go loader resolves (verified by attempting
registration; loader error retained in session log). With owner approval, the
official `OpenBLAS-0.3.34-x64.zip` was downloaded from the OpenMathLib GitHub
release after a Foster guard exit 0 (`foster-oss` 0.9.8, "no package installs
in this command"). The zip SHA-256
(`e9cb6134541f36c27346d5fc5995652f060fba227cebbbabcbda5a5a44d7c76b`) matches
the GitHub API asset digest exactly; only then was it extracted. The DLL
(`libopenblas.dll`, SHA-256
`0486735c359a67419d8832e3c40e2837f8762baebcdf4b62d3b18c91f9ece12e`, stored
outside the repo in temp) reports `OpenBLAS 0.3.34 DYNAMIC_ARCH NO_AFFINITY
Zen MAX_THREADS=64` via `openblas_get_config`, exports all four symbols the
loader requires, registers as `openblas-cpu` (precedence 10), and passes the
focused differential tests against the reference
(`TestOpenBLASRealLibraryDifferential`, `TestOpenBLASMatMulDifferentialAgainstReference`,
zero-inner-dimension and rejection tests — all PASS this session,
`CGO_ENABLED=0`, `-tags=gotorch_blas`). The DLL itself is not committed; the
hashes above pin it.

## 2. Backend selection evidence

| Build | Registered (precedence) | add/sub/mul | relu / sum / matmul |
|---|---|---|---|
| Default | `purego-reference` (30) | reference, no fallback | reference, no fallback |
| `GOEXPERIMENT=simd` | `archsimd-cpu` (20), reference (30) | **archsimd-cpu selected** | reference, **fallback=true** |
| `-tags=gotorch_blas` + verified DLL | `openblas-cpu` (10), reference (30) | reference, fallback=true | relu/sum reference fallback=true; **matmul → openblas-cpu** |

**Finding (direct vs registry divergence).** The `archsimd-cpu` backend
object's own `Supports` accepts relu/neg/exp/log, sum/mean and matmul
(`src/compute/simd_backend.go`), so direct benchmark invocations produce
`archsimd-cpu` rows for relu and matmul. The coverage matrix declares SIMD
only for add/sub/mul (`src/compute/coverage.go`), and the registry snapshot
above confirms the registry never selects SIMD for relu/sum/matmul. Direct
`archsimd-cpu` relu/matmul rows in this record are therefore diagnostics of
the backend object's own path, never "SIMD-selected" competitive rows. No
code was changed in T44.1; reconciling `Supports` with the declared coverage
is recorded as a T44.2/T44.6 candidate, not silently fixed here.

## 3. W1 headline — 1-thread stratum (median ns/op, CV%)

| Workload | Go Pure Go | Go SIMD-selected* | Go OpenBLAS 1T† | PyTorch eager | TensorFlow eager | Candle | Burn |
|---|---:|---:|---:|---:|---:|---:|---:|
| elementwise-add n=65536 | 901,884 (0.51) | 301,328 (3.01) | — (unsupported) | 11,412 (1.72) | 37,941 (7.68) | 8,793 (0.53) | 35,721 (0.27) |
| elementwise-relu n=65536 | 726,150 (1.60) | fallback to reference‡ | — (unsupported) | 8,635 (2.75) | 19,697 (0.27) | 6,065 (0.43) | 6,623 (1.36) |
| reduction-sum n=1,048,576 | 4,148,858 (0.99) | fallback to reference‡ | — (unsupported) | 93,588 (0.61) | 104,963 (1.85) | 39,019 (0.19) | 95,171 (0.06) |
| matmul f32 64×64 | 213,501 (2.62) | fallback to reference‡ | not run (no n=64 size) | 8,274 (1.81) | 46,335 (3.88) | 5,896 (0.09) | 15,894 (1.60) |
| matmul f32 256×256 | 9,292,162 (0.47) | fallback to reference‡ | 1,265,754 (22.76)† | 338,508 (0.79) | 358,023 (0.40) | 297,185 (0.48) | 168,551 (2.77) |
| mlp-forward batch=1 (partial) | 45,934 (1.21) | n/a (reference backend) | — (unsupported) | 25,516 (0.32) | 328,938 (2.03) | 2,954 (0.35) | 7,988 (1.42) |

\* SIMD-selected add uses the `BenchmarkCPUWorkerScaling` workers=1 direct
row (CV 3.01%); dispatch snapshot proves the registry selects `archsimd-cpu`
for add. The other retained direct add row (`BenchmarkCPUElementwise`,
711,182, CV 20.17%) is flagged non-verdict-bearing — see §9.
† OpenBLAS 1T row is `go-workers=1/blas-threads=1`; CV 22.76% > 20% gate, so
ratios using it are indicative only, never verdicts.
‡ Registry fallback per dispatch snapshot. Direct archsimd rows exist for
relu (849,825, CV 11.27) and matmul but are diagnostics per §2, e.g. direct
archsimd matmul-256 8,683,981 (CV 0.17) vs Pure Go 9,292,162 in the same series.

**Per-workload 1T verdicts** (Go best supported row vs fastest comparable
external; CV ≤20% both sides unless flagged):

- **add:** Go SIMD-selected 301,328 vs Candle 8,793 → **34.3× behind**.
  Pure Go alone is 102.6× behind Candle. Optimized backend narrows the gap
  ~3× (same-series worker-scaling pair) but does not close it.
- **relu:** Go best is Pure Go 726,150 (no SIMD selection exists) vs Candle
  6,065 → **119.7× behind**. The direct archsimd relu row is slower than
  Pure Go, so no optimized Go row improves this workload.
- **reduction-sum:** Pure Go 4,148,858 vs Candle 39,019 → **106.3× behind**.
- **matmul-64:** Pure Go 213,501 vs Candle 5,896 → **36.2× behind**.
  OpenBLAS has no n=64 benchmark size; not run, not substituted with n=32/128.
- **matmul-256:** Pure Go 9,292,162 vs Burn 168,551 → **55.1× behind**.
  OpenBLAS 1T (indicative, CV-flagged) 1,265,754 → **7.5× behind** Burn;
  ~7.3× faster than Go Pure Go on this workload.
- **mlp-forward (partially comparable):** Go 45,934 vs Candle 2,954 →
  **15.6× behind**, with the retained T37/T43 pairing caveat.

**No comparable W1 workload is won by GoTorch in any backend this session.**
The optimized backends materially narrow two gaps (add, matmul-256) and
change no verdict.

## 4. Go backend-internal results

### 4.1 SIMD direct rows vs Pure Go (same session, direct invocation)

| Op (f32, contiguous) | Pure Go | archsimd-cpu direct | Speedup |
|---|---:|---:|---:|
| add n=256 | 11,319 (CV 3.1) | 13,550 (CV 3.4) | 0.84× (slower) |
| add n=4096 | 63,919 (CV 0.4) | 41,823 (CV 4.1) | 1.53× |
| add n=65536 (worker-scaling pair) | 904,172 (CV 0.5) | 301,328 (CV 3.0) | 3.00× |
| mul n=4096 | 65,029 (CV 12.4) | 40,282 (CV 4.4) | 1.61× |
| mul n=65536 | 926,445 (CV 0.8) | 537,542 (CV 14.2) | 1.72× |

Endpoint overhead dominates at small sizes: SIMD is slower at n=256. The
n=65536 elementwise-benchmark pair (1,046,277 CV 9.8 vs 711,182 CV 20.2) is
not used for any speedup claim; see §9.

### 4.2 OpenBLAS matmul rows by thread composition

Default policy is `GoWorkers=1, BLASThreads=GOMAXPROCS` (12 here), so the
`BenchmarkCPUComparativeMatMul/openblas-cpu` row (597,039, CV 5.16) is a
**12-BLAS-thread** row and belongs to the 12T bridge (§5), not 1T. In its
own series it is 15.7× faster than the Pure Go comparative row (9,390,524).

Float32, median ns/op (CV%): n=256 — w1/t1 1,265,754 (22.76†), w1/t2 864,356
(18.04), w1/t4 933,459 (21.38†), w2/t2 551,952 (6.59), w4/t2 374,168 (6.83),
w4/t4-configured 372,267 (8.66; recorded effective-blas-threads=3,
go-workers=4). n=128 rows span 202,200–529,079; n=32 rows span 28,328–59,902,
i.e. at n=32 every composition pays staging+call overhead far above the GEMM
itself (Go-only diagnostic; no external n=32 pair exists). Float64 rows are
retained in `openblas/results.json` (Go-only; external harnesses are float32).
† CV >20%: retained, not verdict-bearing.

## 5. Multi-thread strata

### 5.1 4T matched

| Workload | Go (workers=4) | PyTorch (4) | TensorFlow (4) | Candle (rayon 4) | Burn (rayon 4) |
|---|---:|---:|---:|---:|---:|
| elementwise-add n=65536 | 278,772 Pure Go (1.16); 314,979 SIMD-direct (6.51) | 8,052 (2.30) | 38,015 (1.76) | 2,718 (1.97) | 35,701 (0.29) |
| matmul-256 | 372,267 OpenBLAS w4/eff-blas-3 (8.66) | 138,655 (0.54) | 244,527 (0.22) | 111,036 (4.08) | 175,764 (1.52) |
| relu / sum / matmul-64 / mlp | not run (no Go 4-worker rows at these shapes) | recorded | recorded | recorded | recorded |

Comparable 4T pairs are narrow by benchmark construction. On add, Go Pure
Go workers=4 (278,772) trails Candle rayon-4 (2,718) by 102.6×; the direct
SIMD backend does not scale at this size (301,328 @w1 → 314,979 @w4), while
Pure Go scales 905,074 → 278,772 (3.25×) in the worker-scaling series.
OpenBLAS matmul-256 at w4/effective-blas-3 (372,267) trails the fastest
external 4T row (Candle 111,036) by 3.4×; thread composition differs
(4 Go callers × 3 BLAS threads vs a single 4-thread call), so this pair is
labelled partially comparable.

### 5.2 12T bridge (external + one Go row)

External 12T medians (CV%): add — PyTorch 12,128 (5.04), TF 38,005 (0.27),
Candle 10,869 (32.46†), Burn 35,637 (0.55); relu — 14,058 (16.96), 20,766
(0.37), 4,091 (3.08), 6,060 (1.09); sum — 34,668 (11.92), 105,743 (3.20),
38,804 (0.57), 95,081 (0.11); matmul-64 — 12,988 (11.09), 44,813 (0.60),
5,884 (0.50), 19,371 (0.70); matmul-256 — 92,393 (13.21), 241,220 (1.80),
127,167 (4.88), 300,672 (4.12); mlp — 26,401 (0.36), 328,021 (0.27), 2,727
(0.65), 25,206 (4.95). † CV >20%: Candle 12T add is not verdict-bearing
(same pattern as TASK_43). GoTorch comparison at 12T exists only for
matmul-256 via the OpenBLAS default-policy row (597,039, 12 BLAS threads,
CV 5.16) → 6.5× behind PyTorch 12T eager (92,393). Go Pure Go/SIMD 12-worker
rows: **not run** (benchmarks cap at workers=4).

## 6. Kernel-only vs end-to-end (separate diagnostics, never mixed)

| Case | Kernel-only median | End-to-end median | Ratio |
|---|---:|---:|---:|
| SIMD add f32 n=4096 | 11,551 (CV 1.15) | 41,823 direct (CV 4.07) | 3.6× |
| SIMD add f32 n=65536 | 24,379 (CV 1.91) | 301,328 direct w1 (CV 3.01) | 12.4× |
| SIMD relu f32 n=65536 | 548,757 (CV 0.71) | 849,825 direct (CV 11.27) | 1.5× |

The raw SIMD add kernel reaches ~32 GB/s, but storage staging, dispatch and
Supports checks consume most of the end-to-end time at n=65536. The relu
"kernel" is itself slow (548,757 ns/op ≈ Pure Go unary speed), i.e. that
path is not vectorized in effect. Registry-threshold diagnostic: below
`simdMinElements=32` the registry correctly falls back to scalar
(n=16/31 ≈ 11–12k ns/op); at n=32–64 SIMD selection is already slower than
the scalar fallback (~13k), confirming small-op overhead. These are T44.2
inputs; no optimization is made or claimed in T44.1.

## 7. Compile/graph strata (separate, with compile cost)

- **PyTorch `torch.compile` (1T, matmul only): succeeded this session** —
  matmul-64: 26,070 ns/op (CV 2.76), `compile_time_s=6.846`; matmul-256:
  375,528 ns/op (CV 0.95), `compile_time_s=0.437`. Both steady-states are
  slower than eager 1T on this host (8,274 / 338,508) before compile cost.
  This contrasts with TASK_43's retained Inductor failures (`cl` absent):
  `cl` is still absent, but a MinGW `gcc` is on PATH in this session and the
  compile path used it. Recorded as observed; the mechanism is not further
  claimed. Compile rows for other workloads: not run in T44.1.
- **TensorFlow graph (1T):** medians add 147,310 / relu 147,455 / sum
  214,805 / matmul-64 143,900 / matmul-256 458,850 / mlp 163,458, with
  per-workload `compile_time_s` as recorded in `tensorflow-t441-1t.json`
  (first-row tracing value 4.019 s includes graph-capture warmup as
  recorded by the harness; not interpreted further). Graph is slower than
  eager except mlp-forward.

## 8. Drift against retained TASK_43 (same host, indicative)

Most 1T medians reproduce within the ±10% materiality band (e.g. Go add
901,884 vs 903,112, −0.1%; PyTorch rows −1.9%…+3.4%; Candle/Burn mostly
±10%). Exceptions, retained as-is: Go mlp-forward −16.2% (54,808 → 45,934),
Go matmul-64 −13.2% (245,985 at CV 10.04 → 213,501), Candle mlp +11.8%,
Burn relu +10.5%, and **TensorFlow reduction-sum −48.8%** (204,994 →
104,963; within this session TF sum is flat ≈103–106k across 1T/4T/12T, so
the TASK_43 1T point looks like a session outlier — cause not established).
Within-session comparisons in §3–§5 are unaffected; cross-session deltas
above the band are warnings, not verdicts.

## 9. Flagged rows, classification, and retained failures

Rows with CV >20% (retained in artifacts, excluded from verdicts):
Go — elementwise archsimd add n=65536 (20.17), purego-in-simd-series mul
n=256 (27.17), OpenBLAS f32 n=256 w1/t1 (22.76) and w1/t4 (21.38), OpenBLAS
f64 n=256 w1/t1 (22.50), w1/t2 (24.50), w1/t4 (34.50), f64 n=128 w1/t4
(20.30); external — Candle 12T add (32.46). PyTorch 12T relu (16.96) is
inside the gate but noisy.

The two direct SIMD add measurements at n=65536 disagree (711,182 CV 20.17
in `BenchmarkCPUElementwise` vs 301,328 CV 3.01 in `BenchmarkCPUWorkerScaling`,
same backend object and workload shape, different benchmark harnesses in one
session). Only the CV-clean row is used for the §3 SIMD figure; both rows
remain in `simd/results.json`. Explaining the divergence is a T44.2 item;
it is not resolved here.

Classification summary (1T eager unless noted):

| Workload | Go Pure Go | Go SIMD-selected | Go OpenBLAS | PyTorch | TensorFlow | Candle | Burn |
|---|---|---|---|---|---|---|---|
| add | comparable | comparable (direct+dispatch proof) | unsupported | comparable | comparable | comparable | comparable |
| relu | comparable | unsupported (fallback) | unsupported | comparable | comparable | comparable | comparable |
| sum | comparable | unsupported (fallback) | unsupported | comparable | comparable | comparable | comparable |
| matmul-64 | comparable | unsupported (fallback) | not run (no n=64) | comparable | comparable | comparable | comparable |
| matmul-256 | comparable | unsupported (fallback) | comparable† (CV-flagged 1T) | comparable | comparable | comparable | comparable |
| mlp-forward | partially comparable | n/a | unsupported | partially comparable | partially comparable | partially comparable | partially comparable |

4T: add comparable (Go workers=4); matmul-256 partially comparable
(OpenBLAS composition); relu/sum/matmul-64/mlp Go-side not run.
12T: external recorded; Go not run except OpenBLAS matmul-256 (partially
comparable). No workload was substituted to fill any cell. No harness
failures occurred this session; the Candle filename incident and clean rerun
are documented in `inputs-t441/README.md`.

Memory: collector rows retain Go `peak-heap-bytes`/`bytes_per_op` (in
`results.json`); external W1 rows carry no process-RSS sample. As in
TASK_37/TASK_43, Go heap and external RSS are **not compared** here.

## 10. Artifact index

All under `tools/gotorch-benchmark/inputs-t441/` (see its `README.md`):
collector outputs `purego/`, `simd/`, `openblas/` (`results.json`,
`benchmark.txt`, `environment.txt`, `machine.json`, `summary.md`, per-package
CPU/mem profiles — retained for T44.2); `dispatch-*.json`, `env-*.json`;
`kernelonly-simd.txt`; external `pytorch-t441-*.json`,
`tensorflow-t441-*.json`, `candle-t441-*.json`, `burn-t441-*.json`.
Historical TASK_37/TASK_43 artifacts unchanged.

## 11. Limitations and T44.2 inputs

- Single session, dirty tree (`git_dirty=true`): interim evidence. T44.4
  owns the clean-tree repeat and second session before anything here is
  quoted as a publishable baseline; `PERFORMANCE_BASELINES.md` was
  deliberately not updated.
- End-to-end staging/dispatch overhead dominates SIMD add (12.4× kernel-only
  gap at n=65536) and OpenBLAS small matmul; relu has no effective optimized
  Go path. These are measured bottlenecks for T44.2 profiling, not fixes.
- Direct-backend `Supports` vs declared coverage divergence (§2) should be
  reconciled or explicitly documented by its owning task before any
  SIMD-selected claim beyond add/sub/mul.
- OpenBLAS 1T matmul-256 CV exceeds the gate; a verdict-bearing 1T OpenBLAS
  number needs a repeat (T44.4) rather than a different workload.
- TensorFlow sum cross-session drift (§8) is unexplained; no conclusion
  drawn from it.
- The OpenBLAS DLL is pinned by hash and provenance (§1.4) but not committed;
  reproducing the OpenBLAS series requires obtaining the same official zip.

## 12. T44.1 acceptance mapping

| T44.1 item | Evidence |
|---|---|
| Reuse TASK_12 collector + isolated harnesses; Pure Go/SIMD/OpenBLAS separate | §1, §3–§4; `purego/`, `simd/`, `openblas/` collector outputs |
| Compare against pinned PyTorch/TensorFlow/Candle/Burn; no silent version refresh | §3, §5, §7; same pins as TASK_43 (torch 2.15.0+cpu, TF 2.22.0, Candle 0.11.1, Burn 0.19.0) |
| Identical inputs/seed/dtype/shape/layout/semantics + output verification | §1.2 (differential checks + harness verification gates) |
| 1T and fixed multi-thread strata separate; requested/effective threads recorded | §3 (1T), §5 (4T matched, 12T bridge); recorded metrics incl. effective-blas-threads |
| Small-op, cache-sensitive and throughput sizes | n=8/16/31/32/33/64/256/4096/65536/1048576 rows in artifacts |
| Selected backend, fallback, build flags, CPU features, library identity/version, thread config | §2 dispatch snapshots; collector `environment.txt` per series; §1.4 OpenBLAS provenance |
| Kernel-only separate from end-to-end | §6 (`kernelonly-simd.txt`) |
| Classify comparable/partial/unsupported/not-run; preserve failures | §9 matrix and flagged-row list |

Acceptance as written for T44.1 ("comparable same-host workloads are
reproducible; GoTorch backends remain separate; unsupported combinations and
raw evidence are retained") is met for this interim series, with the
clean-tree repeat explicitly deferred to T44.4.
