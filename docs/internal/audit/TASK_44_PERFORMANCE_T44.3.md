# TASK 44 — Performance Record T44.3: Real Model Inference Path Qualification

> **Status:** T44.3 interim series complete 2026-12-14 (one host, dirty tree;
> clean-tree repeat owned by T44.4). Lanes A (full-forward) and B
> (incremental KV) measured on both sides with identical correctness gates;
> Lane C (GGUF) is unsupported on this artifact — see §5.
> **Model:** SmolLM2-135M pinned at revision
> `83212e1e2b3cfd6958f3707877bb878945dea8ee`, digest-verified in-test
> (model.safetensors SHA-256 `5af571cb…`, tokenizer.json `9ca9acdd…`).
> **Non-claims:** no incremental claim for Lane A, no GGUF timing claim, no
> comparable-memory claim beyond the stated sampler method, no version or
> release change.

## 1. Path audit (what each lane actually runs)

- **SafeTensors loader:** `LoadExecutableHuggingFaceCheckpoint` produces a
  `LoadedCheckpointModel` whose `Model` is a plain
  `*transformer.DecoderOnlyModel` (30 layers, vocab 49152, tied weights,
  272 tensors). The retained T37 harness drives it with `Forward` per
  generation step (full-forward: the growing sequence is recomputed every
  step, KV state always nil).
- **Incremental path exists at the model level:** `DecoderOnlyModel.
  ForwardWithKV` (`src/transformer/model_kv.go`) processes only the fed
  tokens against a `KVState` (created via `transformer.NewKVState`), with
  absolute positions from `state.Len()` and commit only on success. The
  production GGUF bundle path (`forwardBundleModelKV`) already drives it
  with a fresh tape per step. T44.3 adds the missing SafeTensors-pinned
  harness around the same call (`src/interop/hf_incremental_bench_t44_test.go`)
  — no loader or model change was needed, and parity vs full-forward is
  bit-identical (§3), so this lane is correctness-qualified, not assumed.
- **GGUF loader:** llama/mistral/qwen2 assembly with packed Q6_K support
  exists, but `validateTensors` requires a separate `output.weight`
  (3 global tensors + 9/layer) and every descriptor declares
  `tiedWeights=false`. The pinned community GGUF below omits
  `output.weight` (tied embeddings, llama.cpp convention) and is rejected
  before assembly. Supporting tied GGUF would be loader feature work
  outside this task's permitted scope (no new model support merely to fill
  a benchmark table); Lane C is therefore recorded unsupported with a
  characterization test pinning the rejection.

## 2. Lane A — full-forward generation (comparable, both sides)

Prompt "The capital of France is" (ids `[504 3575 282 4649 314]`), greedy,
4 tokens, float32 after BF16→F32 conversion on both sides, 1 thread
(Go `GOMAXPROCS=1`). Go: two fresh processes, each 1 warmup + 3 timed runs
of the retained `TestSmolLM2PinnedInferenceTimingT37`.

| Metric (ms, median) | Go run1 | Go run2 | PyTorch eager |
|---|---:|---:|---:|
| Load (wall / harness) | 6,846.4 | 6,283.0 | cold first load 5,415.6; median of 3 warm reloads 176.9* |
| Go load phases: shard_reads / conversion / binding | 1,743.9 / 2,210.4 / 842.5 | 1,423.3 / 2,328.9 / 778.3 | (conversion inside load) |
| TTFT (first forward) | 2,704.1 (range 2,693.5–2,821.1) | 2,675.9 (2,647.3–2,726.3) | 86.4 (85.0–118.2) |
| Generate step (full-forward) | 2,934.6 (2,782.1–3,026.1) | 2,895.0 (2,765.9–3,015.6) | 94.3 (86.0–112.2) |
| Peak process RSS (external sampler, whole run) | 4,524,032,000 B | 4,267,298,816 B | 1,893,736,448 B |

\* PyTorch `load_ms_median` follows the retained harness convention
(median of 3 in-process loads; loads 2–3 hit warm caches). The comparable
cold-load figure is the first run, 5,415.6 ms. Go `load_wall` starts at
`LoadExecutableHuggingFaceCheckpoint` (digest verification and config/
tokenizer reading precede it and are not in the 6.3–6.8 s). Go heap after
load (separate metric, never compared to RSS): 3.45 GB / 3.24 GB.

Verdict Lane A: semantics identical (gated tokens `[7042 30 7042 314]`,
top logit 15.965490 on both sides). Go is ≈31× slower per forward step
(2,917 ms overall median vs 94.3 ms) and ≈31× on TTFT; cold load is
comparable within ~1.2× (Go 6.3–6.8 s vs PyTorch first load 5.4 s, scopes
differ as noted). Repeatability across the two Go processes: TTFT −1.0%,
step −1.3%, load −8.2% (OS cache warm on run 2).

## 3. Lane B — incremental KV decode (comparable, both sides)

Same pin, prompt, precision and gates. Go parity gate (before any timing):
incremental logits vs full-forward logits at every step — **max abs diff
0.000000 at all 4 steps** (bit-identical), tokens `[7042 30 7042 314]`.
PyTorch gate: same tokens and top-logit bar via `past_key_values`.

| Metric (ms, median) | Go run1 | Go run2 | PyTorch |
|---|---:|---:|---:|
| Load wall / harness | 5,804.0 | 5,816.9 | cold 507.2; median reload 170.2* |
| Prefill (prompt → first token) | 2,555.5 (2,533.7–2,620.8) | 2,618.2 (2,553.9–2,662.1) | 91.1 (84.2–95.6) |
| Decode step (single fed token) | 2,169.0 (2,143.6–2,220.8) | 2,196.9 (2,169.2–2,223.9) | 41.3 (39.2–47.6) |
| Peak process RSS (external sampler) | 4,323,975,168 B | 4,311,949,312 B | 1,810,243,584 B |

\* Same warm-reload median caveat as Lane A; PyTorch incremental first
load was 507.2 ms because the OS cache was warm from Lane A minutes earlier.

Derived decode throughput: Go ≈0.46 tok/s/stream (1,000/2,179 overall
median), PyTorch ≈24.2 tok/s. Incremental vs full-forward within each
framework: Go decode 2,179 ms vs 2,917 ms full-forward steps (**−25%**);
PyTorch decode 41.3 ms vs 94.3 ms (**−56%, 2.28×**). Prefill ≈ TTFT on
both sides (same prompt work, cache aside). Go per-step cost remains
dominated by fixed overheads (fresh tape + operation registration per
step, scalar head/matmul work at 1 thread); the KV path removes sequence
recomputation but not those fixed costs at seq len 5–8. Go repeatability:
prefill +2.5%, decode +1.3% run-to-run.

Batch = 1, one stream, no concurrency, context ≤ 8 tokens for generation
(model context 8,192 per config; only 8 positions exercised — no long-context
claim). Cache: Go `KVState` per generation (closed after); PyTorch
`DynamicCache` via `past_key_values`.

## 4. Memory methodology

One external sampler (parent psutil polling of the process tree every
20 ms) wrapped the Go test binary and both PyTorch harness processes, so
peak RSS figures are like-for-like as whole-process peaks over
load+generation. PyTorch harness-internal load-peak figures
(1,920,507,904 B full-forward; 1,914,220,544 B incremental, baselines
≈358 MB) are retained in its JSON and are consistent with the external
peaks. Go `heap_alloc_after_load` (3.2–3.4 GB) is a Go-heap quantity and
is never compared with RSS anywhere in this record.

## 5. Lane C — GGUF (unsupported on this artifact, with evidence)

Artifact: `bartowski/SmolLM2-135M-Instruct-GGUF` @
`09816acd5d99df7be770d85ea30822623dab342c`,
`SmolLM2-135M-Instruct-Q6_K.gguf`, SHA-256
`012e83bc3f8ae14bdead7abdd577bdb0b8ad5a3a913ac1a843a6a3a8d7d5d8a5`
(verified after download; community quantization of the same base
checkpoint revision — no official HuggingFaceTB GGUF repo was found).

Inventory (`inputs-t443/gguf-inventory.txt`): GGUF v3, `llama` arch,
30 blocks, 272 tensors = 30×9 per-layer + `token_embd.weight` +
`output_norm.weight`; **`output.weight` absent (tied embeddings)**.

Result: `ParseGGUFFile` succeeds; `GGUFModelLoader.Load` rejects with
`ErrMissingWeights: GGUF artifact has 272 tensors but descriptor
layers=30 requires at least 9 tensors per layer plus 3 global tensors`.
No timing was run and no numbers are claimed for this lane. The rejection
is pinned by `TestGGUFRealCheckpointTiedRejectionT44`
(`src/inference/gguf_real_t44_test.go`, env-gated, digest-verified; log in
`inputs-t443/gguf-tied-rejection.log`). External GGUF comparison is also
not run: no llama.cpp binary exists on this host. The synthetic-fixture
GGUF incremental tests (TASK_30) remain the qualified evidence for the
GGUF code path itself; exercising it on a real tied file requires loader
tied-output support owned outside T44.3.

## 6. Comparable / not-run matrix

| Lane | GoTorch | PyTorch | TensorFlow | Candle | Burn |
|---|---|---|---|---|---|
| A full-forward 1T | comparable (measured ×2) | comparable (measured) | not run (no HF checkpoint path, retained T37/T43 status) | not run (no such harness) | not run (no such harness) |
| B incremental 1T | comparable (measured ×2, bit-parity vs full-forward) | comparable (measured, new harness) | not run | not run | not run |
| C GGUF incremental | unsupported (loader tied rejection) | not run (no GGUF runtime here) | not run | not run | not run |

No workload was substituted to fill a cell. Multi-thread strata for model
inference were not run in T44.3 (1T only, matching the retained W3
protocol's primary stratum); that gap is T44.4's to close or explicitly
defer.

## 7. Limitations

- Single session, dirty tree (`git_dirty=true` in spirit; T44.0–T44.3 all
  uncommitted pending owner instruction). T44.4 owns the clean-tree repeat;
  nothing here is a publishable baseline yet.
- Load timings are process-cold but OS-cache-state dependent (snapshot
  files were already cached from earlier sessions; PyTorch warm-reload
  medians are flagged wherever used).
- Latency "percentiles" are min/median/max over 5–18 samples per harness
  convention; no p95+ claim is made from samples this small.
- Go decode timings include per-step tape creation and operation
  registration (retained production pattern from the GGUF bundle path);
  they measure the path as-is, not a hypothetical fused runtime.
- Sequence lengths are tiny (5-token prompt, 4 generated). No claim is
  made about long-context or batched behavior.

## 8. T44.3 acceptance mapping

| T44.3 item | Evidence |
|---|---|
| Reuse pinned SmolLM2 + GGUF as separate lanes | §1 pin table; Lane C attempted and evidenced unsupported (§5) |
| Audit exact checkpoint incremental support | §1 (ForwardWithKV wiring; GGUF loader rejection) |
| Measure prefill/decode separately with parity before timing (where supported) | §3 (Go bit-parity 0.000000; PyTorch token/logit gates) |
| Mark unsupported instead of relabeling full-forward | §5 Lane C; Lane A always labelled full-forward |
| Separate download vs load; separate phases | §2 load phases + digest-before-load; models were pre-existing local snapshots (no download in timing) |
| Record counts/batch/concurrency/context/dtype/quantization/tokenizer/digest/cache | §1–§3 headers, `inputs-t443/environment.txt` |
| Report TTFT/prefill/ITL/tok-s/percentile ranges/correctness/resources, cold vs warm | §2–§4 (medians + min/max ranges, derived tok/s; cold first loads flagged) |
| RSS consistently; Go heap separate | §4 (one external sampler for both processes) |
| External comparisons only on matching paths/semantics | §6 matrix |

Acceptance ("at least one real-model path has clean, pinned and repeatable
GoTorch measurements with correct output and separated load/prefill/decode
phases") is met by Lanes A and B subject to the interim/dirty-tree caveat
above, with the clean repeat owned by T44.4.

## 9. Artifact index

All under `tools/gotorch-benchmark/inputs-t443/` (see its `README.md`):
Go logs (`go-fullforward-1t-run*.log`, `go-incremental-1t-run*.log`),
PyTorch logs/JSON (`pytorch-{fullforward,incremental}-1t.*`), RSS sampler
verdicts (`rss-*.json`), GGUF inventory and rejection log
(`gguf-inventory.txt`, `gguf-tied-rejection.log`). New code:
`src/interop/hf_incremental_bench_t44_test.go`,
`src/inference/gguf_real_t44_test.go`,
`tools/pytorch-benchmark/smollm2_incremental_benchmark.py`.
Historical T37/T43 artifacts unchanged.
