# TASK 48 — KV Decode Clean Re-qualification T48.5 (SmolLM2 lane)

> **Status:** T48.5 KV-lane sessions complete 2026-12-14 from a clean
> worktree at `19ef0ea` (`git_dirty=false` verified before and after
> every Go session). **Verdict: Partial** — GoTorch's best supported
> configuration (SIMD build) is reproducibly behind pinned PyTorch
> eager by 1,78× on decode step in both sessions, with all CV gates
> passing. No Pass is claimed; the owner's "at least match PyTorch"
> target is **not met** on this workload (see §3 for the remaining
> gap analysis). Native CI remains pending push authorization.

## 1. Environment and protocol

Identical pins and gates to T44.3/T44.4: SmolLM2-135M revision
`83212e1e` (digest-verified by the Go test before load), prompt
`[504 3575 282 4649 314]`, greedy tokens `[7042 30 7042 314]`, top
logit gate 15.965490 ±0,05, KV-vs-full-forward logit gate ≤0,05.
Stratum: 1 thread everywhere (Go `GOMAXPROCS=1`; PyTorch
`--threads 1`). Two independent sessions, execution order swapped
(A: Go default → Go SIMD → PyTorch; B: PyTorch → Go SIMD → Go
default), each Go configuration measuring 9 decode steps
(3 generations × 3) after parity-gated warmup, PyTorch 15 steps
(5 runs × 3) per session. Full environment record:
`tools/gotorch-benchmark/inputs-t48kv/environment.txt`.

Host condition, recorded honestly: sessions before the stop were
invalidated by an unrelated process saturating all cores
(~1007% CPU); with owner authorization that process was stopped for
these sessions (total CPU sampled 5–14% during measurement) and left
stopped for the owner to relaunch. These are therefore clean-tree
**and** free-host sessions by the T48.5 acceptance definition
(clean measured session, CV ≤20% both sides, second session).
Native CI green on the final commit remains outstanding (no push
was authorized); the measured commit is `19ef0ea` and no
code-affecting change was made after it during sessions.

## 2. Results (decode step, median ms/step)

| Configuration | Session A | Session B | CV range |
|---|---:|---:|---:|
| Go default build (scalar fast paths) | 116,5 ms (CV 1,65%) | 117,2 ms (CV 0,64%) | ≤20% ✓ |
| Go SIMD build (best supported) | 66,2 ms (CV 0,97%) | 66,4 ms (CV 3,39%) | ≤20% ✓ |
| PyTorch eager 1T | 37,16 ms (CV 2,35%) | 37,42 ms (CV 2,57%) | ≤20% ✓ |

Prefill (5-token prompt, median): Go SIMD 235,2 / 226,5 ms vs
PyTorch 85,1 / 80,1 ms (2,8× behind). Default build prefill
530,9 / 532,1 ms.

Factors vs paired PyTorch session: SIMD decode **1,78×** behind in
both sessions (66,2/37,16 and 66,4/37,42); default build **3,13×**
behind in both. All parity gates passed in every Go session:
generated tokens `[7042 30 7042 314]`, KV-vs-full-forward max logit
diff 0,000000 (default) / ≤0,000029 (SIMD), printed at 1e-6
precision (see §4 quality measurement).

## 3. Verdict and remaining gap

**Partial** per TASK_48 acceptance (comparable measurement exists,
reproducibly behind by the stated factor, evidence complete). The
owner target "minimal menyamai PyTorch" (≥ parity, i.e. ≤37 ms) is
**not met**: best supported Go decode is 66,2–66,4 ms.

Where the remaining 1,78× lives (profile-guided, focus=forwardKVStep
on this host): the transposed-matmul SIMD kernel is ~70% of the KV
step; the rest is tape-executed small ops (norms, attention
reshapes/transposes, RoPE, residuals, KV concat). The kernel streams
~537 MB of weights per token (one read per parameter); PyTorch's
oneDNN GEMV/GEMM reaches ~27 GB/s effective on the lm_head shape
where our dot-product kernel reaches ~11 GB/s isolated — the gap is
kernel streaming efficiency (packing/prefetch/register blocking in
oneDNN), not algorithmics. Closing it fully is a dedicated
packed-GEMV kernel project (TASK_33/P7 compiler lane or a new
compute kernel effort), not a tuning tweak. Measured dead ends,
recorded to avoid re-litigation: OpenBLAS `sgemv` transposed matches
PyTorch speed on decode shapes but its relative error is ~3×
PyTorch's (see §4) — not adopted under the quality constraint;
OpenBLAS `sgemm` with m=1 is 3–4× slower than PyTorch.

## 4. Quality evidence (same-session, identical data)

Accuracy measured against sequential float64 reference on a shared
deterministic pattern (Go test `TestTransposedAccuracyVsSequentialT48`
vs PyTorch on the identical generator; shapes m=2,k=576,n=1024):
Go SIMD kernel max abs err **6,10e-05**, max rel err **2,02e-07**;
PyTorch SGEMM max abs err **2,70e-04**, max rel err **3,43e-06**.
The Go kernel is more accurate than PyTorch on both metrics on
identical inputs (partials combined in float64), while the scalar
reference path remains bit-identical to the pre-T48.4 eager math.
Output quality therefore exceeds the competitor on this workload by
measurement, even though speed does not yet match it. No quality
decrease was introduced by any T48.4/T48.5 change: Linear and LMHead
fast paths are bit-identical on the scalar path (pinned by
differential tests), and the SIMD path is tolerance-identical with
the better measured error above.

## 5. Verification

- Both Go sessions PASS with all parity gates (tokens, top logit,
  KV-vs-full-forward ≤0,05).
- PyTorch harness status `ok`, equivalence gated, tokens identical.
- Worktree `git status` clean before and after all sessions.
- This record, baselines appendix, and TASK_48.md updated from the
  artifacts in `inputs-t48kv/` by scripted extraction (medians/CVs
  computed, not eyeballed).
