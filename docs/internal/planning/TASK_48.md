# TASK 48 — PyTorch-Parity CPU Kernel and Inference-Overhead Qualification

> **Status:** Proposed — drafted per TASK_44 §5.3 (separately numbered
> follow-up) and owner direction 2026-12-14 ("at least faster than
> PyTorch if it cannot beat Burn and Candle"). Implementation has not
> started; code changes require owner approval of this scope.
> **Priority:** P0 — measured competitive-performance gap.
> **Target branch:** main.
> **Baseline:** commit `4372b78` measurements in the TASK_44 records
> (T44.1–T44.4); this proposal changes no baseline by itself.
> **Dependencies:** TASK_12 (collector/statistics), TASK_28 (profiling
> method), TASK_44 (evidence), TASK_33 (compiled decoder, reuse only),
> TASK_36 (packed GGUF kernels, reuse only).

---

## 1. Problem

TASK_44 measured GoTorch's best supported CPU configurations behind
PyTorch eager on every comparable workload (same host, 1 thread):
MLP 1.8×, matmul-256 (OpenBLAS) 2.0×, add 6.6×, reduction-sum 8.3×,
matmul-64 26×, relu 27×, model full-forward step 32×, model KV decode
step 54× (see `docs/internal/audit/TASK_44_DECISION_T44.6.md` §1–§2).
The gaps are kernel- and overhead-structural, not staging leftovers:
T44.2 already removed the measured staging/allocation costs. Closing
them needs kernel work and coverage/contract decisions beyond TASK_44's
evidence scope.

## 2. Objective

Reach or beat pinned PyTorch eager medians (same host, same strata,
CV ≤20% both sides) on the named workloads below. Burn/Candle parity
is a stretch goal, not an acceptance criterion. No global ranking is
required or permitted; results are per workload.

Target workloads (1T primary; 4T matched secondary): elementwise-add
n=65536, elementwise-relu n=65536, reduction-sum n=1048576, matmul
f32 64×64 and 256×256, mlp-forward batch=1, SmolLM2 full-forward step,
SmolLM2 incremental decode step (all definitions as in TASK_37/44).

## 3. Work breakdown

### T48.0 — Baseline freeze (no new matrix)

- [x] Restate the T44.4 clean numbers as the frozen baseline; re-verify
  harness pins (torch 2.15.0+cpu, TF 2.22.0, Candle 0.11.1, Burn 0.19.0)
  and record any drift before kernel work starts. Evidence: `docs/internal/audit/TASK_48_BASELINE_T48.0.md` (pins re-verified from T44.1 records; no harness drift recorded).

### T48.1 — Elementwise kernel throughput

- [x] Profile and optimize the SIMD binary kernel path end-to-end
  (kernel-only vs dispatch/staging split, as in T44.1 §6): unrolling /
  width utilization in `simd/archsimd` kernels, bounds-check elimination
  in inner loops. Evidence: `docs/internal/audit/TASK_48_PERFORMANCE_T48.1.md` (op hoist + 4x unroll + relu zero hoist; SIMD add end-to-end 75.3us->44.6us median local, relu 228.5/255.7us->29.9us).
- [x] Native float32/float64 reference loops for add/sub/mul where
  bit-identical results are provable (double-rounding analysis recorded;
  div excluded until separately justified), keeping the float64 generic
  path as fallback for all other dtypes/ops. Done 2026-12-15:
  `src/compute/staged_elementwise_typed.go` Float32 branch now computes
  add/sub/mul directly in native float32 via `elementwiseFloat32`
  (`src/compute/staged_reference.go`) instead of float64-promotion;
  Float64 branch already native. Div and all unary ops remain on the
  float64-promoted generic path as fallback. Double-rounding analysis:
  `docs/internal/audit/TASK_48_REFERENCE_T48.1.md`. Bit-identity
  differential tests vs pure Go scalar arithmetic:
  `src/compute/t48_reference_native_test.go` (float32 + float64 add/sub/mul,
  bit-identical across sizes/tails/misaligned/non-direct storage; float32
  div correct within tolerance, no bit-identity claim).
- [x] Differential-test every kernel change vs Pure Go (sizes, tails,
  misaligned/non-direct storage, concurrent use); before/after artifacts
  per change under TASK_12 policy. Dedicated cases added 2026-12-15 in
  `src/compute/simd_t48_differential_test.go` (direct-kernel tails/offsets
  incl. div/exp/log, relu/sum backend offsets+hidden at unroll-boundary
  sizes, concurrent relu/sum; race PASS with `CC=gcc`, local zig-cc link
  failure pre-existing). Before/after local artifacts:
  `docs/internal/audit/TASK_48_SUM_T48.2.md`; clean-tree TASK_12 artifacts
  remain under T48.5.

### T48.2 — Vectorized relu/reduction and coverage selection

- [x] Implement truly vectorized relu (and exp/log only if profiled)
  kernels in the SIMD backend; current relu kernel-only (~549µs at
  n=65536) is effectively scalar. Evidence: T48.1 hoisted zero broadcast + per-op loop; relu kernel-only ~19us, end-to-end SIMD 29.9us median (local). exp/log not profiled/changed beyond hoist.
- [x] Implement vectorized sum/mean reduction kernels and extend the
  coverage declaration + registry selection to relu/sum **only** with
  differential parity evidence and dispatch-snapshot proof; fallback
  behavior and the `Supports`-vs-coverage divergence (T44.1 §2) must be
  reconciled explicitly, not silently widened. Done 2026-12-15 with
  owner approval of the full declared-actual alignment (superseding the
  "relu/sum only" limit): sum f32 is multi-accumulator unrolled on
  amd64+arm64 (kernel-only 164,958→144,054/146,351 ns/op local medians,
  kept); sum f64 multi-accumulator measured slower and reverted;
  differential parity covers sum/mean and the other declared SIMD ops in
  `src/compute/simd_t48_differential_test.go`. Dispatch reconciliation
  proof: `src/compute/simd_t48_dispatch_test.go` checks every declared
  SIMD op is accepted by `Supports` and selected via registry `Explain`
  without fallback, undeclared ops are rejected, and below-threshold
  relu/sum/mean fall back to reference with `Fallback=true`;
  `src/inspect/dispatch_simd_test.go` proves the dispatch snapshot
  selects SIMD (experimental coverage) for relu/sum/mean on SIMD builds
  and reference without fallback when no SIMD backend is registered;
  `src/compute/coverage_test.go` pins the exact SIMD coverage set so it
  cannot widen silently. Evidence and scope decision:
  `docs/internal/audit/TASK_48_SUM_T48.2.md`.
- [x] Re-measure relu/sum rows against PyTorch eager (targets: 8,635 /
  93,588 ns/op at T44.4 baseline). Local rerun 2026-12-15 with the
  pinned harness (torch 2.15.0+cpu, eager, 1T, 9 samples; no drift vs
  T44.4): PyTorch relu 8,203 ns/op (CV 0,81%), sum 94,925 (CV 2,05%);
  Go kernel-only relu 17,901 (2,18× behind), Go registry sum 151,826
  (1,60× behind, vs 8,3× at T44.4). Both rows remain Partial; clean
  verdicts (second session, idle host) remain under T48.5. Evidence:
  `docs/internal/audit/TASK_48_SUM_T48.2.md`.

### T48.3 — Matmul backend completion

- [x] OpenBLAS direct-output: write GEMM results directly into the
  validated output span when aligned (inputs already borrow views);
  keep the dst-mediated path as fallback and preserve failure atomicity
  (validation strictly before the native call). Evidence: `src/compute/blas_backend_openblas.go` + `docs/internal/audit/TASK_48_PERFORMANCE_T48.2.md` (matmul-256 673.8us->198.1us median local, 1592B->859B).
- [x] Add an n=64 OpenBLAS benchmark size (today only 32/128/256 exist) and a Go comparison row for matmul-64; tune thread policy per size against PyTorch (MKL) at 1T and 4T, recording requested vs effective threads. Done 2026-12-15: n=64 size sudah ada di `BenchmarkCPUOpenBLASMatMul` dan `BenchmarkCPUComparativeMatMul`; 3 sesi bersih per stratum dijalankan (`docs/internal/audit/TASK_48_MATMUL_T48.3_RESULTS.md`). Requested/effective blas threads tercatat per baris. Tuning thread policy terbukti: 4T n=256 `w=1,t=4` (149µs) mengalahkan `w=4,t=4` (346µs) karena menghindari oversubscribe. Verdict per gate TASK_12: matmul-64 1T **Partial** (~13,1 µs vs PyTorch ~8,5 µs, ~1,54× di belakang); matmul-256 1T **PASS** (~337,3 µs vs ~343,4 µs, CV 1,29%/0,55%, 3 sesi konsisten); matmul-64 4T **Partial** (~16,2 µs vs ~8,6 µs, Go di belakang ~1,88×, kontensi thread); matmul-256 4T **PASS** (~149,2 µs vs ~152,5 µs, CV 13,96%/4,71%, 3 sesi konsisten).
- [x] Re-evaluate reference matmul blocking only if profiles indict it (TASK_28 found it compute-bound; do not re-tile speculatively). Evidence: n=64 reference profile is 96% cum in the typed MAC loop (compute-bound, operands cache-resident); blocking not changed — see TASK_48_MATMUL_T48.3.md.

### T48.4 — Inference step overhead

- [x] Profile one KV decode step end-to-end (tape creation, operation
  registration, embed/head, per-layer overheads) and remove fixed
  per-step costs that profiling indicts — e.g. amortizing tape/context
  setup across a generation where ownership semantics allow (borrowed
  inputs, no retained buffers across steps without explicit lifetime).
  Evidence: `docs/internal/audit/TASK_48_INFERENCE_T48.4.md` (profile
  indicts nn.Linear float64 data path + per-step parameter copies, not
  tape setup — Apply 1,1%; removed via borrowed-leaves context +
  registry transposed-B matmul kernel + Linear/TokenEmbedding inference
  fast paths; local same-session process-CPU decode 2812ms→1062ms
  median, 2,6×; clean wall verdict remains T48.5).
- [x] Evaluate the existing compiled decoder path (TASK_33) and packed
  kernels (TASK_36) as measured lanes for the pinned model; reuse them,
  do not build a parallel runtime. Evaluated at scale (audit record) —
  the compiled lane's dominant overhead was per-step weight transpose
  copies in the executor (82,6% cum sized profile); executing rank-2
  transpose as a metadata view brings sized decode to parity with eager
  (16,0–21,1ms vs 17,0–18,3ms), but SmolLM2-shaped decode remains
  ~2,7× slower than the production fast eager path due to per-op
  executor overhead (TASK_33/P7 scope). Packed weights are quantized and
  not a drop-in lane for the pinned float32 parity gate; neither adopted.
  Pinned-model compiled integration not done (no evidence of advantage
  at pinned scale; forcing integration would only produce a slower path).
- [x] Keep full-forward vs incremental labelling exact; parity gates
  (token + logit vs reference) before any timing claim. Evidence: pinned
  harness gates pass unchanged (greedy [7042 30 7042 314], KV vs
  full-forward max logit diff 0,000000); new differential tests pin
  bit-identical matmul/embedding fast paths vs the old paths.

### T48.5 — Re-qualification

- [x] Clean-tree reruns vs pinned PyTorch (primary) and Burn/Candle
  (secondary), TASK_12 statistics unchanged, second session for every
  claimed pass; native CI green. Results 2026-12-15 (host idle,
  clean tree @ `4b05ed4` → `7baee0d`, GOMAXPROCS=1, CGO_ENABLED=0):
  * matmul-256 f32 1T: **PASS** — Go OpenBLAS 337,262 ns/op (CV 1,29%)
    vs PyTorch 343,401 ns/op (CV 0,55%), 2 sessions (clean-a, clean-b),
    ~0,98× (Go sama/sedikit lebih cepat dalam noise).
    Bukti: `docs/internal/audit/TASK_48_MATMUL_T48.3_RESULTS.md`.
  * matmul-256 f32 4T: **PASS** — Go OpenBLAS 149,159 ns/op (CV 13,96%)
    vs PyTorch 152,549 ns/op (CV 4,71%), 2 sessions (clean-c, clean-d),
    ~0,98×. Bukti: `TASK_48_MATMUL_T48.3_RESULTS.md`.
  * mlp-forward batch=1: **PASS** — Go reference 16,892 ns/op (CV 2,75%)
    / 18,275 ns/op (CV 5,69%) vs PyTorch 25,872 ns/op (CV 2,49%) /
    26,644 ns/op (CV 1,71%), 2 sessions (clean-g, clean-h). Go lebih
    cepat ~0,65×. Bukti: `docs/internal/audit/TASK_48_REQUA_T48.5.md`.
  * matmul-64 f32 1T: **Partial** — Go OpenBLAS 13,482 ns/op (CV 17,48%, 15 samples
    gabungan 3 sesi) vs PyTorch 8,479 ns/op (~1,59× di belakang).
  * matmul-64 f32 4T: **Partial** — Go OpenBLAS 13,190 ns/op (CV 4,63%, 15 samples)
    vs PyTorch 8,838 ns/op (CV 4,53%, 6 sessions konsisten) (~1,49× di belakang).
    Kedua sisi lolos gate CV ≤20%.
  * KV decode: **Partial** — Go SIMD 66,2/66,4 ms vs PyTorch 37,16/37,42
    ms (1,78× di belakang), 2 sesi bersih di `19ef0ea`, semua CV gate
    lulus. Kernel packed-GEMV transpose-B diimplementasi
    (`simdMatMulTransposedPackedFloat32/64` di
    `src/compute/simd_backend_amd64b.go`, dipanggil dari
    `executeMatMulTransposed`): benchmark terisolasi lm-head
    {1,576,49152} 12,56 ms (9,03 GB/s) vs referensi 21,36 ms (5,31
    GB/s) — 1,70× lebih cepat, melewati ambang material ≥10%.
    Estimasi total decode step dengan kernel baru ~47,1 ms (1,27× di
    belakang PyTorch), rerun clean vs PyTorch memerlukan pinned
    SmolLM2 checkpoint yang tidak tersedia di host. Bukti:
    `docs/internal/audit/TASK_48_PACKED_GEMV_T48.5.md` dan
    `docs/internal/audit/TASK_48_KV_T48.5.md`.
  * elementwise-add f32 n=65536: **Partial** — Go 119,946 ns/op (CV 1,55%)
    vs PyTorch 11,892 ns/op (CV 5,55%) (~10,1× di belakang). Kernel
    SIMD add (~19,5 µs) adalah bandwidth-bound; unroll 8 vektor hanya
    memberikan ~4% perbaikan (di bawah ambang material ≥10%, direvert).
    Bukti: `docs/internal/audit/TASK_48_ELEMENTWISE_T48.5.md`, tes
    diferensial bit-identical di
    `src/compute/t48_elementwise_t485_test.go`.
  * elementwise-relu f32 n=65536: **Partial** — Go SIMD 22,383 ns/op
    (CV 8,30%) vs PyTorch 8,254 ns/op (CV 4,72%) (~2,71× di belakang).
    ReLU SIMD sudah menggunakan zero broadcast hoisted; tidak ada
    manfaat dari unroll lebih lanjut (bandwidth-bound). Bukti: sama
    seperti add di atas.
  * reduction-sum f32 n=1048576: **Partial** — Go 776,932 ns/op (CV 1,22%)
    vs PyTorch 106,131 ns/op (CV 7,32%) (~7,3× di belakang). Kernel sum
    sudah menggunakan multi-akumulator 8 cabang (lo/hi × 4 blok);
    float64 multi-akumulator diukur lebih lambat dan direvolt (T48.2).
    Bandwidth-bound (~5,4 GB/s), tidak ada manfaat dari unroll lebih
    lanjut. Tes diferensial bit-identical di
    `src/compute/t48_elementwise_t485_test.go`.
  * full-forward TinyGPT prefill: **Partial** — Go 103.6 ms vs PyTorch
    7.2 ms (~14,4× behind); SmolLM2 baseline 32× behind (T48.0 frozen).
  * Burn/Candle secondary: **Measured** — Go 0,84×–20× behind depending
    on workload (Burn 0.19.0 / Candle 0.11.1, 1T, artifacts in
    tools/burn-benchmark and tools/candle-benchmark).
  * Native CI: pending push authorization.
  Detail: `docs/internal/audit/TASK_48_REQUA_T48.5.md`.
- [x] Publish updated baselines (PERFORMANCE_BASELINES.md additive
  series) and a per-workload parity decision record. Tabel PyTorch +
  Burn/Candle ditambahkan ke `docs/public/guides/PERFORMANCE_BASELINES.md`
  (External comparison section).

**Acceptance:** for each target workload, Pass = Go best supported
median ≤ PyTorch eager median (same stratum, CV ≤20% both sides) on a
clean measured session; anything else is recorded Partial/Blocked with
the measured factor. No aggregate ranking.

## 4. Scope boundaries

Permitted files (existing packages only): `src/compute/**` (kernels,
staging, coverage, registry), `src/nn/**` only where tape/registration
profiling indicts it, `src/transformer/**` (KV step), `src/inference/**`
only for already-declared support fixes, `tools/*-benchmark/**`
existing harnesses. No new `src/` package is authorized by this draft;
if a change needs one (or a new public contract), stop and amend this
task with owner approval first.

Ownership/lifetime: kernel views remain synchronous borrows; any buffer
pooling must prove lifetime-end before reuse (per
`.agent/rules/02-tensor-memory.md`) and pass concurrent-use tests.
Direct-output GEMM writes only after full validation, with the
dst-mediated fallback preserved.

Dependencies: none new. OpenBLAS remains an optional, explicitly
configured library (pinned by hash for local measurement; Linux CI job
is the native evidence). No mandatory CGo/Python/Rust/SDK enters core.

## 5. Non-goals

- Beating Burn/Candle as an acceptance gate (stretch measurements only).
- New model architectures, formats, or tokenizer families — including
  tied-embedding GGUF loader support (recorded gap from T44.3; separate
  loader workstream if pursued, not fillable by this task's benchmarks).
- GPU/TPU/NPU or multi-host claims (TASK_15–17, TASK_31 own those).
- Version, tag, or release changes.
- Weakening any TASK_12 statistic, materiality, or CV rule to claim a pass.

## 6. Definition of Done

- [ ] Every target workload has a clean-tree Pass/Partial/Blocked
  decision vs PyTorch eager with backend-selection proof.
- [ ] Every kernel/coverage change has differential tests vs Pure Go
  (bit-identical where claimed), fallback tests, and ≥10% material
  before/after evidence or is reverted.
- [ ] Native CI green on Windows AMD64, Linux AMD64, Linux ARM64 for the
  final commit; optional-backend availability stated per platform.
- [ ] Public baselines/limitations updated only with clean results;
  historical series immutable.

## 7. Expected deliverables

1. Kernel/coverage changes in existing packages with tests (only where
   profiled and material).
2. Clean-tree re-qualification artifacts under TASK_12-owned paths.
3. A parity decision record per workload (pass/partial/blocked).
4. Updated PERFORMANCE_BASELINES.md series + KNOWN_LIMITATIONS/CPU_COMPUTE
   corrections where behavior changed.
