# TASK 44 — Optimization Record T44.2: Targeted Staging and Dispatch Efficiency

> **Status:** T44.2 complete 2026-12-14 (interim, single host/session,
> `git_dirty=true`). Code changes are confined to `src/compute`; no new
> package, dependency, API, or capability declaration was introduced.
> **Baseline code:** `f49796e` `src/` state (HEAD later advanced to
> `221d31b` by documentation-only commits; `git diff f49796e..HEAD -- src cmd`
> is empty). See `tools/gotorch-benchmark/inputs-t442/environment.txt`.
> **Incident note:** an external `git reset` + GitHub Desktop stash during
> this session removed the uncommitted T44.2 work; it was restored
> selectively from `stash@{0}` and re-verified. One SIMD after-collector run
> that measured pre-change code after the reset was discarded and rerun;
> only the rerun is retained (`inputs-t442/README.md`).
> **Non-claims:** no clean-tree baseline (T44.4 owns the repeat), no
> competitive re-ranking against external frameworks, no new backend
> capability, no version/release change.

## 1. Scope decision

Profiles (§2) justify exactly three changes, each attached to its own
benchmark rows so before/after attribution stays clean:

1. **Typed direct views for SIMD and OpenBLAS staging** — stop decoding
   storage bytes into fresh typed slices (and re-encoding results into fresh
   byte buffers) on every call when the storage span can be borrowed safely.
2. **Typed reduction accumulation** — accumulate contiguous float32/float64
   reductions directly over the borrowed span instead of materializing a
   `[]float64` copy of the whole input.
3. **Same-shape typed elementwise fast path (reference)** — when every input
   has exactly the output shape, skip per-element coordinate/index math and
   decode/encode switching entirely.

Deferred after measurement (not implemented, §8): staging-buffer pooling for
the remaining result buffer, vectorizing the SIMD relu kernel itself,
float16/bfloat16 same-shape loops, and direct-to-output-span GEMM.

## 2. Profile ranking (before changes)

Focused per-benchmark profiles (2 s benchtime) are retained in
`inputs-t442/profiles-before/`. Collector-aggregate profiles from T44.1 mix
all sub-benchmarks and were used only as a cross-check.

| Profile | Dominant cost (flat/cum) | Alloc space lead |
|---|---|---|
| A purego add n=65536 | `executeElementwiseContiguous.func1` flat 29.1%, `linearToCoords` flat 20.9%, `broadcastContiguousIndex` flat 11.8%, `decodeFloat` cum 21.7% | small (640 B/op) |
| B simd elementwise add | GC/sync runtime dominates (`bgsweep` cum 55.5%, `unlock2` flat 15.1%); `readSIMDFloat32` flat 10.4%, `writeSIMDFloat32` cum 6.9%, kernel `simdBinaryFloat32` cum 2.8% | `readSIMDFloat32` 49.8% (9.0 GB), dst alloc in `Execute` 25.0%, `writeSIMDFloat32` 24.6% of 18.1 GB |
| C simd worker-scaling add w1 | `readSIMDFloat32` flat 23.8% (cum 28.6%), `writeSIMDFloat32` cum 14.1%, kernel flat 4.6% | same 4×256 KB/op pattern |
| D purego relu n=65536 | `linearToCoords` flat 26.5%, loop func1 flat 21.2%, `decodeFloat` cum 21.0% | small (448 B/op) |
| E purego sum n=1048576 | `decodeFloat` flat 29.0%, `readStageFloats` cum 64.4%, zeroing (`memclr`) flat 11.7% | `readStageFloats` 98.4% (16.4 GB, 8.39 MB/op) |
| F purego matmul-64 | `executeMatMulContiguous.func1` flat 48.8% (inner-loop arithmetic); staging cum ≈9.9% | staging minor at n=64 |
| G OpenBLAS matmul-256 w1/t1 | `runtime.cgocall` flat 58.9% (the GEMM itself); `readBLASFloat32` cum 11.9%, `writeBLASFloat32` cum 5.6% | read path cum 66.1% (bytes copy + decode allocs) |

Ranking by contribution to real (W1 headline) workload time:
(1) SIMD staging conversion/allocation — the kernel is ~3% of sampled CPU
while four 256 KB buffers per call drive GC and the T44.1 timing variance;
(2) reference elementwise index math — ~33% flat in coordinate/broadcast
computation that is the identity for same-shape inputs;
(3) reduction `[]float64` staging — 8.39 MB/op alloc + separate decode loop
around a sequential sum;
(4) OpenBLAS input copy+decode — real but secondary to GEMM time itself.

## 3. Bottleneck classification

- **Repeated conversion/copy + allocation/GC:** SIMD read/write helpers and
  OpenBLAS read helper (items 1, 4 above). Evidence: alloc_space shares and
  1,048,915 B/op (SIMD add) / 1,574,531 B/op (OpenBLAS mm256) at ~15–42
  allocs/op, plus GC runtime dominating profile B.
- **Index/dispatch overhead inside the kernel loop:** reference elementwise
  contiguous (item 2). Not scheduling: workers=1 already runs sequentially;
  the cost is `linearToCoords` div/mod and broadcast stride math per element.
- **Allocation + conversion around a sequential loop:** reference reduction
  (item 3). The sum itself is sequential by contract (bit-identical order).
- **Compute-bound, no change:** reference matmul inner loop (F), OpenBLAS
  GEMM (G, 58.9% in `cgocall`), exp/log in stdlib (collector aggregate).
  No kernel arithmetic was changed anywhere in T44.2.
- **Memory bandwidth:** after the changes, Pure Go add moves ~786 KB in
  ~234 µs (≈3.4 GB/s effective including scalar arithmetic) — still far from
  bandwidth limits, so the remaining cost is scalar loop work, not traffic.
  No bandwidth claim is made.

## 4. TASK_28 re-check

The four TASK_28 fixes are present and were not reimplemented:

- Elementwise contiguous raw staging (`readStageRaw`) — present; T44.2 adds
  the same-shape typed loop *inside* that path, keeping raw staging and the
  generic fallback. No-regression evidence: before-change focused Pure Go
  add median 909,265 ns/op vs TASK_28 post-fix 995,329 ns/op (same settings
  family), i.e. the fix still holds.
- Reduction contiguous staging (`readStageFloats`) — present; the newly
  exposed limitation is its *representation* (a full `[]float64` materialization
  per call: 8,388,648 B/op), which change 2 removes for float32/float64.
  Accumulation order and float64 accumulation are preserved bit-for-bit.
- Convolution staging and `nn.matMulData` i,k,j order — untouched; no profile
  in T44.2 indicts them (conv is not a W1 workload; matmul-256 reference row
  is unchanged within noise, §7).

TASK_28 explicitly did not modify SIMD paths ("SIMD paths were not modified"
in its T28.3 evidence). The SIMD decode-to-slice staging found here is
therefore a newly exposed limitation of that untouched area, not a TASK_28
regression. The direct-vs-registry `Supports` divergence recorded in T44.1
§2 is also unchanged by T44.2 (registry coverage still governs selection);
reconciling it is deferred to the T44.6 decision (§8).

## 5. Changes implemented

All changes are in `src/compute`. Borrowed-view contract (applies to every
change): a typed view is a loan over caller storage for one synchronous
`Execute` call only — never retained, never written while it is an input
view, and output is written only after the result is fully computed (SIMD /
OpenBLAS result buffer) or under the pre-existing direct-output aliasing
guards (reference elementwise). Any guard failure falls back to the previous
decode/encode code path with identical semantics and errors.

1. **Typed direct views** (`direct_stage.go`): `float32DirectView` /
   `float64DirectView` return a borrowed `[]float32`/`[]float64` over
   `directSpan` storage only when the span fits, is naturally aligned
   (4/8 bytes), the host is little-endian (cached `hostLittleEndianCached`,
   computed once — calling the probe per view was itself measurable
   overhead on small ops), and counts cannot overflow. `copyFloat32Direct` /
   `copyFloat64Direct` write a completed result slice straight into the
   output span.
2. **SIMD staging** (`simd_backend.go`, `simd_backend_part2.go`):
   `readSIMDFloat32/64` try the view first, then the old decode loop;
   `writeSIMDFloat32/64` try the direct copy first, then the old encode
   path. The result buffer (`dst`) is still allocated per call so a failed
   kernel never partially writes output storage.
3. **OpenBLAS staging** (`blas_backend_openblas.go`): `readBLASFloat32/64`
   try the view first (the SGEMM/DGEMM pointer then borrows storage during
   the synchronous, mutex-serialized `runBLAS` call — same `KeepAlive`
   discipline as before); `writeBLASFloat32/64` try the direct copy first.
   GEMM output still goes through the `dst` slice, never direct-to-span.
4. **Reduction accumulation** (`cpu_reference_ops.go`, `staged_reference.go`):
   contiguous float32/float64 inputs with n ≥ 1024 accumulate over the view
   in the same sequential row-major float64 order (bit-identical values);
   everything else keeps `readStageFloats` / generic paths.
5. **Same-shape elementwise** (`staged_elementwise_typed.go`, hooked in
   `executeElementwiseContiguous`): when the caller has already established
   direct non-aliased output, count ≥ 1024, contiguous inputs, and input
   dims equal to output dims (using dims slices the caller already computed
   — recomputing them cost an extra alloc/op and was removed), the loop runs
   over typed views with the same `elementwiseFloat` arithmetic. All other
   cases (broadcast, f16/bf16, strided, misaligned, non-direct, aliased,
   count < 1024) keep the previous loop.

Documented trade-off: typed-engaged elementwise rows allocate 752 B/op
instead of 640 B/op (+1 alloc/op, +112 B) while running ~4× faster; the
extra allocation was traced to the new call shape and accepted explicitly
rather than hidden. The 1024-element gate exists because the typed dispatch
overhead measured +13.6% at n=256 (collector context) before gating; after
gating, n=256 matches the pre-change allocation profile exactly (640 B/op)
and latency returns to noise (§7).

## 6. Correctness evidence

New tests (all in `src/compute`):

- `t442_typed_staging_test.go` — reference reduction and elementwise
  bit-identical across aligned offset, misaligned offset (2 bytes),
  non-direct storage (`hideDirect`), empty/tail/chunk-boundary sizes
  (0/1/37/1025 and 37/4096), broadcast regression case, and workers=4
  determinism vs workers=1.
- `simd_t442_typed_test.go` (SIMD build) — add/sub/mul differential vs
  Pure Go within tolerance and bit-equal across view/decode paths;
  reduction and matmul typed-offset parity; concurrent shared-backend use
  (8 goroutines × 10 iterations, workers=4) bit-equal to a single run.

Suites run this session (final code):

- `go test ./src/compute ./src/nn ./src/autograd -count=1` — PASS
- `GOEXPERIMENT=simd go test ./src/compute -count=1` — PASS
- `go test ./src/compute -tags gotorch_blas -count=1` with the verified
  OpenBLAS 0.3.34 DLL — PASS (includes real-library differentials)
- Race: `go test ./src/compute -race -run TestT442` with `CC=gcc`
  (MinGW) under `GOEXPERIMENT=simd` — PASS. The default zig `cc` link fails
  on this host (`unable to find dynamic system library "synchronization"`),
  the same environment limitation recorded in T43; Linux CI race remains
  the full-suite gate.
- `go vet` clean for default, SIMD, and `gotorch_blas` builds; `gofmt` clean.

## 7. Before/after evidence

All pairs share this host and configuration (200 ms × 5 samples; focused
runs are fresh processes per benchmark; collector runs reuse the exact
T44.1 filter/name-filter). Medians below; full samples and CVs are in the
retained artifacts (§10). Focused CVs use sample stdev, collector CVs use
the TASK_12 collector definition — verdicts rest on the collector rows
where both exist.

### 7.1 Focused before/after (median ns/op)

| Benchmark | Before | After | Delta | B/op before → after |
|---|---:|---:|---:|---:|
| purego add f32 n=65536 | 909,265 | 242,935 | −73.3% | 640 → 752 |
| purego relu f32 n=65536 | 724,112 | 235,203 | −67.5% | 448 → 560 |
| purego sum f32 n=1048576 | 4,175,512 | 764,531 | −81.7% | 8,388,648 → 32 |
| purego mean f64 n=65536 | 674,255 (CV 21.1†) | 53,725 | −92.0% | 524,324 → 32 |
| simd add elementwise f32 n=65536 | 1,167,617 (CV 50.9†) | 188,259 | −83.9%† | 1,048,917 → 262,482 |
| simd add worker-scaling w1 | 268,975 | 118,759 | −55.8% | 1,048,912 → 262,482 |
| simd relu direct f32 n=65536 | 1,664,829 | 790,365 | −52.5% | 786,704 → 262,416 |
| OpenBLAS mm256 f32 w1/t1 | 825,946 | 673,803 | −18.4% | 1,574,958 → 263,110 |
| OpenBLAS mm256 f32 w4/t4 | 677,146 | 396,806 (CV 22.8†) | −41.4%† | 1,574,406 → 263,125 |

† CV >20% on the flagged side: retained and reported, used for no verdict.
All other reduction rows (sum/mean × f32/f64 × n=65536/1048576) fall in
−79.6%…−92.0% with B/op dropping to 32.

### 7.2 Collector comparison (T44.1 series → T44.2 after-collector)

Representative rows (full 16-row Pure Go and 43-row SIMD tables are the
retained `results.json` pairs):

| Series / row | T44.1 median | After median | Delta |
|---|---:|---:|---:|
| purego add f32 n=65536 | 901,884 | 237,355* | −73.7% |
| purego mul f32 n=65536 | 917,857 | 250,217* | −72.7% |
| purego relu f32 n=65536 | 726,150 | 228,535* | −68.5% |
| purego add f32 n=256 | 10,978 | 11,179 | +1.8% (gated path, §7.3) |
| purego sum f32 n=1048576 | 4,148,858 | 777,983* | −81.2% |
| purego workerscaling add w4 | 278,772 | 99,219* | −64.4% |
| simd add elementwise n=65536 | 711,182 (CV 20.2†) | 78,127 | −89.0%† |
| simd add workerscaling w1 | 301,328 | 74,276 | −75.4% |
| simd add workerscaling w4 | 314,979 | 76,067 | −75.9% |
| simd relu direct n=65536 | 849,825 | 607,721 | −28.5% |
| simd-series sum f32 n=1048576 | 4,172,259 | 770,340* | −81.5% |

\* Pure Go collector B/op on typed rows is 752 (vs 640 before; §5 trade-off).
SIMD B/op drops ~75% on engaged rows (1,048,912 → 262,480 at n=65536);
reduction B/op drops 8,388,648 → 32.

### 7.3 Regression gate discussion (TASK_28 thresholds)

- **n=256 elementwise (found and fixed during T44.2):** the first typed
  implementation regressed add n=256 by +13.6% in collector context
  (CV ≤20% both sides — a hard-gate failure). Root cause: fixed typed-view
  dispatch overhead dominating a 256-element op. Fix: the ≥1024 gate plus
  cached endianness and caller-side dims reuse. Final evidence:
  collector +1.8% (11,179 vs 10,978), focused-vs-baseline-worktree +1.2%
  median (11,490 vs 11,355 ns/op), B/op restored to exactly 640
  (28 allocs/op) at n=256. No verdict row regresses after the fix.
- **Pure Go matmul worker-scaling w4 +12.0% flagged** (595,545 → 666,991,
  CV 5.9→4.1) in the Pure Go collector. The matmul kernel path was not
  touched by T44.2; corroborating rows are flat (matmul-64 +2.8%,
  comparative matmul-256 +2.2%, worker-scaling w1 +4.1%; SIMD-series same
  row +10.0%). Recorded as a flagged cross-session drift row for the T44.4
  clean repeat to adjudicate — not hidden, and not attributable to any
  T44.2 diff hunk (the diff touches no matmul code).
- **Allocation warning band:** typed-engaged elementwise rows carry
  +112 B/op (+17.5% relative, 752 vs 640 B) at −64…−74% latency. Per the
  TASK_28 gate interpretation this is warning-band, with latency as the
  hard criterion; recorded here rather than tuned away speculatively.
- **Threshold rows (n=16/31)** move +3…+9.5% (below gate, B/op back to
  baseline after gating) — noise-band, retained in artifacts.
- OpenBLAS w4/t4 after-row CV 22.8% and the pre-change SIMD elementwise
  rows (CV 20.2–50.9%) are flagged † above; verdicts rest on CV-clean rows.

Every representative workload clears the ≥10% materiality improvement gate
with CV ≤20% on both sides, except where flagged †. No competitive claim
against external frameworks is made from these numbers; T44.4 owns the
clean-tree repeat.

## 8. Limitations and deferred candidates

- **Result-buffer pooling not implemented.** SIMD/BLAS still allocate one
  `dst` per call (262,144 B at n=65536 f32). Pooling was not needed to clear
  the materiality bar and adds lifetime/retention reasoning; deferred with
  the profile evidence above if T44.4 repeats show residual GC variance.
- **SIMD relu kernel itself is slow** (kernel-only 548,757 ns/op in T44.1).
  Staging removal improves direct relu end-to-end, but the kernel loop is
  the remaining cost — vectorizing it is kernel work, not staging work.
- **Supports-vs-coverage divergence unchanged.** Direct `archsimd-cpu`
  invocation still accepts ops the coverage matrix does not declare;
  registry selection is unaffected. Reconcile or explicitly document under
  T44.6 before promoting any direct-row claim.
- **Small-op overhead remains by design.** Reference fallback below SIMD
  thresholds and typed gates (<1024 elements) keep previous paths; tiny-op
  latency is dominated by fixed dispatch/validation, measured in T44.1
  threshold rows and unchanged here.
- **Single-session interim evidence.** All before/after pairs share this
  host and settings, but the tree was dirty and no second session was run;
  T44.4 owns clean-tree repetition before any number is quoted as a
  publishable baseline. `PERFORMANCE_BASELINES.md` was not updated.

## 9. T44.2 acceptance mapping

| T44.2 item | Evidence |
|---|---|
| Rank bottlenecks from T44.1 CPU/allocation profiles | §2 (focused profiles A–G + T44.1 aggregate cross-check) |
| Classify each bottleneck type | §3 |
| Re-check TASK_28 fixes before proposing changes | §4 |
| Select only high-impact justified changes | §1, §5 (three changes; deferred list §8) |
| Preserve ownership/borrow/retain/drop semantics | §5 contract + §6 offset/concurrent tests |
| Preserve CPU-feature detection, dtype/layout gates, Pure Go fallback | §5 guards/fallbacks; §6 suites (default/SIMD/BLAS) |
| Differential-test optimized changes vs Pure Go (boundaries, tails, fallback, concurrent) | §6 new tests + existing t28_4 bit-identical suite |
| Retain before/after artifacts, same host/configuration | §7, §10 (`inputs-t442/`) |

## 10. Artifact index

- `tools/gotorch-benchmark/inputs-t442/profiles-before/` — focused
  before-change CPU/mem profiles (A–G).
- `tools/gotorch-benchmark/inputs-t442/before/`, `after/` — focused
  before/after benchmark texts (collector settings, fresh processes).
- `tools/gotorch-benchmark/inputs-t442/after-collector/{purego,simd}/` —
  TASK_12 collector reruns with the T44.1 filter/name-filter (compare
  against `inputs-t441/{purego,simd}/results.json`).
- Historical T44.1 artifacts unchanged.
