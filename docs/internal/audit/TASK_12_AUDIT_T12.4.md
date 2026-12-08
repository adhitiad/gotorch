# TASK 12 Audit — T12.4 LLM and Multimodal Inference Benchmarks

> Date: 2026-12-07
> Scope: TASK_12 / T12.4 inference benchmarks: model load, prefill, decode, time-to-first-token, tokens/sec, latency percentiles, peak memory, batch throughput; prompt/generation lengths, concurrency, KV-cache and quantization settings; quality/fidelity under quantization; image/audio/video preprocessing separately from model execution; supported reproducible artifacts only.
> Status: T12.4 complete. The supported serving path measured here is full-recompute; there is no KV-cache incremental decode for the transformer model today (section 1), and decode numbers below must be read with that qualifier.

Classification: Kanonik TASK.md: TASK_12 workstream row / TASK_12.md: T12.4 / Off-task: none. Protocol follows [TASK_12_AUDIT_T12.0.md](TASK_12_AUDIT_T12.0.md) section 3.

## 1. Supported inference surface (what actually exists to benchmark)

- **Real serving path (measured):** `interop.ExportDecoderOnlyModel` writes a bundle; `inference.LoadTextModelBundle` loads it (manifest/plan/tokenizer/strict weights, optional post-load weight-only quantization) and wires a `TextGenerator` whose forward is `bundleForward`: a **full recompute** of the whole token history on every step (fresh autograd tape per forward). The `generation.KVCache` argument is used only for context limits/stream detection — no KV state is kept in the transformer, and evict-oldest policies are rejected on this path. Per-token cost therefore grows with total context length.
- **KV-cache machinery (measured as machinery):** `generation.Generator` implements the autoregressive loop with sampling, cache policies, and prefix cache against a `ForwardFn` protocol. The only KV-consuming forwards in the tree are test fixtures (`fakeLM.cacheForward`). `DecoderOnlyModel.Forward` has no KV-cache input; cached decode with the real model does not exist yet, so no cached-decode latency number is claimed anywhere in this audit.
- **Pre-existing transformer series:** `BenchmarkDecoderOnlyPrefill` (seq 16/64/256), `BenchmarkDecoderOnlyBatch` (batch 1/8/32), `BenchmarkDecoderOnlyDecodeFullRecompute`, quantized regimes/formats timing. Their forward helper creates tape+variable inside the timed loop (kept for series comparability; documented here as part of measured per-forward cost), and they record no allocations/peak metrics — the new T12.4 benchmarks do.
- **Queueing:** `inference.RequestScheduler` (bounded FIFO, configurable workers) in front of an `InferFunc`; `TextGenerator` additionally serializes all calls on its own mutex. Both layers are exercised below.
- **Preprocessing (all supported, benchmarked separately in section 5):** vision resize/normalize/CHW + PNG decode, audio resample + mel spectrogram, video frame sampling.
- **Artifacts:** every model used is constructed in-test with fixed RNG seeds and exported/loaded through the supported bundle path. No trained checkpoint exists in the repo, so "quality" under quantization is measured as **fidelity to the dense reference logits** of the identical seeded model (section 4), explicitly not task quality/perplexity.

## 2. Load / preprocess / runtime / queue breakdown

| Stage | Benchmark | Median (this host) |
|---|---|---|
| Model load (bundle, quantize=none) | `BenchmarkTextBundleLoad/quantize=none` | 7,102,444 ns/op (5.46 MB/op, 6744 allocs/op) |
| Model load + int8 weight-only quantize | `BenchmarkTextBundleLoad/quantize=int8` | 7,102,444→6,972,353 ns/op range across samples; median 6,972,353 (6.34 MB/op, 9336 allocs/op) — quantize adds allocations, time within noise of load |
| Model construction (transformer, hidden256/4-layer fixture) | `BenchmarkDecoderOnlyConstruction/construction` | 100,671,400 ns/op (185 MB/op) |
| Quantize conversion alone (int8) | `BenchmarkDecoderOnlyConstruction/quantize-int8` | 115,002,700 ns/op (construction untimed) |
| Preprocess (vision/audio/video) | section 5 | 0.36–13.2 ms depending on stage |
| Runtime (generate, full-recompute) | section 3 | TTFT 3.5 ms (prompt16) → 44.6 ms (prompt256); total p50 37 ms → 760 ms |
| Queue | section 3 scheduler | workers=1: queue-p50 ≈17.1 ms of total-p50 ≈22.6 ms; workers=4: queue-p50 ≈0 but total-p50 ≈74.6 ms (serialization moves inside service) |

Peak memory: no GPU/VRAM path is exercised (CPU-only host; the GPU package remains a host-memory reference path). `peak-heap-bytes` is sampled process heap-in-use at operation boundaries; per-step tape transients inside a generation are captured in B/op/allocs/op (e.g. ≈1.16 GB/op for 10 generations at prompt256/new16) rather than in the sampled peak (≈10.5 MB), and must not be read as peak RSS.

## 3. Generate latency, TTFT, tokens/sec, and queue decomposition

`BenchmarkTextGenerateLatency` (bundle hidden32/2-layer fixture, greedy, byte-tokenizer prompt strings; 10 generations per operation, percentiles over per-generation durations; count=1 evidence run because a single operation at the largest case already takes ≈7.7 s):

| prompt-chars | new-tokens | total p50 | total p95 | TTFT p50 | tokens/s (aggregate) |
|---:|---:|---:|---:|---:|---:|
| 16 | 8 | 37.1 ms | 50.2 ms | 3.5 ms | 211.9 |
| 16 | 16 | 68.9 ms | 81.7 ms | 3.6 ms | 226.8 |
| 64 | 8 | 81.1 ms | 86.0 ms | 9.5 ms | 98.2 |
| 64 | 16 | 176.2 ms | 223.2 ms | 10.0 ms | 85.8 |
| 256 | 8 | 377.1 ms | 387.6 ms | 45.9 ms | 21.1 |
| 256 | 16 | 759.7 ms | 843.1 ms | 44.6 ms | 20.7 |

Reading: TTFT (first full forward over the prompt) grows ≈linearly with prompt length (3.5→45.9 ms for 16→256 chars); decode steps cost one full forward each, so total latency grows with prompt × generated tokens (≈47 ms/token at prompt256 vs ≈4.3 ms/token at prompt16). This quadratic-ish growth is the defining cost of the full-recompute serving path; it is the baseline a future KV-cache forward must beat, measured with the mock-forward loop overhead in section 4 as the machinery-only floor.

Queue decomposition (`BenchmarkRequestSchedulerQueueLatency`, 8 concurrent submitters, service = bundle generate prompt8/new2; medians over 3 count samples). With 1 scheduler worker, queue-p50 ≈17.1 ms against total-p50 ≈22.6 ms. With 2 workers queue-p50 ≈11.5 ms, total-p50 ≈24.6 ms. With 4 workers queue-p50 ≈0 but total-p50 rises to ≈74.6 ms: requests enter service immediately, then serialize on the `TextGenerator` mutex inside the service measurement, with worse total latency under contention. No requests were rejected (queue 256). The same benchmark under `-race` (built with `CC=gcc`; the host default zig CC cannot link race binaries) passes with no data races detected.

Batch throughput: `TextGenerator.GenerateBatch` processes requests sequentially under the same lock (no parallel batching), and the pre-existing `BenchmarkDecoderOnlyBatch` (batch 1/8/32 forward) remains the batch-forward record; it was not re-run this session (a single batch-1 seq64 forward on the hidden256 fixture already costs ≈0.4–1.0 s in the fidelity series).

## 4. KV-cache machinery, generator loop, and quantization fidelity

KV append cost by context length (`BenchmarkKVCacheAppendByLength`, head-dim 8, fresh prefilled cache per iteration): length 16 → 23,902 ns/op; 256 → 139,651 ns/op; 1024 → 1,132,124 ns/op (96 allocs/op throughout). Append concatenates the full sequence, so per-token decode cache maintenance grows ≈linearly with context — the cost a future incremental-attention forward would still pay on top of its cache reads if it reuses this cache implementation.

Generator loop overhead with trivial identical mock compute (`BenchmarkGeneratorLoopForwardKind`, greedy, 32 tokens): cache-forward path ≈550,603 ns/op (≈58k tokens/s loop overhead) vs full-recompute mock ≈149,679 ns/op (≈214k tokens/s). The cache path is slower here because the mock cache forward allocates K/V tensors and concatenates per token, while the mock full-recompute forward is O(1) in the fixture; this isolates Generator+cache machinery cost and must not be read as model decode speed.

Quantization fidelity vs dense (`BenchmarkDecoderOnlyQuantizedFidelity`, batch1/seq64, identical seeded weights; diffs are deterministic constants across repeats, forward ns/op medians are noisy at N=1 per count):

| format | mean-abs-logit-diff | max-abs-logit-diff | forward median ns/op |
|---|---:|---:|---:|
| dense (reference) | 0 | 0 | 1,010,079,600 |
| int8 | 0.03039 | 0.1917 | 931,488,200 |
| int4 | 0.5217 | 2.980 | 425,636,000 |
| nf4 | 0.7057 | 4.684 | 411,967,300 |
| fp4 | 1.166 | 6.274 | 407,795,000 |

Annotation required by the checklist: int8 is the only format whose logits stay close to dense on this fixture; int4/nf4/fp4 fidelity errors are 17–38× larger in mean abs diff. Forward-time ordering at N=1 is not a reliable speed ranking (dense/int8 medians overlap within variance); the timing series that already existed (`BenchmarkDecoderOnlyQuantizedFormats`) remains the timing record, and this benchmark's contribution is the quality annotation every timing claim must carry.

## 5. Preprocessing (separate from model execution)

Fresh medians (count 3, 100 ms):

| Stage | Benchmark | ns/op | B/op | allocs/op |
|---|---|---:|---:|---:|
| Vision pipeline resize128²→224² + normalize + HWC→CHW | `BenchmarkVisionPreprocessPipeline` | 13,175,939 | — | — |
| Vision PNG decode 64×64 | `BenchmarkVisionDecodeImage` | 355,603 | — | — |
| Audio mel spectrogram 1 s @16 kHz (frame400/hop160/40 mel) | `BenchmarkAudioMelSpectrogram` | 6,575,664 | — | — |
| Audio resample 16 kHz→8 kHz (1 s) | `BenchmarkAudioResampleLinear` | 619,954 | — | — |
| Video frame sampling 64→22 frames (32×32×3) | `BenchmarkSampleVideoFrames` | 8,400,088 | — | — |

Latency-percentile note: preprocessors above report ns/op means via the standard benchmark loop; percentile reporting is implemented where serving latency matters (generate/queue, section 3), per the T12.0 protocol that percentiles are collected from per-iteration durations when the claim is about serving latency.

## 6. Commands run and raw evidence

Host: Windows AMD64, AMD Ryzen 5 5600G (12 logical), Go 1.27.4 windows/amd64, local default environment (count=3 at 100 ms except generate latency count=1 at 200 ms as noted). Raw outputs retained locally for this session: `t12_4_transformer.txt`, `t12_4_generation.txt`, `t12_4_kv.txt`, `t12_4_preprocess.txt`, `t12_4_inference_loadqueue.txt`, `t12_4_inference_latency.txt` under the session temp directory.

```powershell
go test ./src/transformer -run '^$' -bench 'BenchmarkDecoderOnlyQuantizedFidelity|BenchmarkDecoderOnlyConstruction' -benchtime=100ms -count=3 -benchmem
go test ./src/generation -run '^$' -bench 'BenchmarkKVCacheAppendByLength|BenchmarkGeneratorLoopForwardKind' -benchtime=100ms -count=3 -benchmem
go test ./src/vision ./src/audio ./src/multimodal -run '^$' -bench 'Benchmark(VisionPreprocessPipeline|VisionDecodeImage|AudioMelSpectrogram|AudioResampleLinear|SampleVideoFrames)' -benchtime=100ms -count=3 -benchmem
go test ./src/inference -run '^$' -bench 'BenchmarkTextBundleLoad|BenchmarkRequestSchedulerQueueLatency' -benchtime=100ms -count=3 -benchmem
go test ./src/inference -run '^$' -bench 'BenchmarkTextGenerateLatency' -benchtime=200ms -count=1 -benchmem
$env:CC='gcc'; go test -race ./src/inference -run '^$' -bench 'BenchmarkRequestSchedulerQueueLatency' -benchtime=10ms -count=1
go vet ./src/transformer ./src/generation ./src/vision ./src/audio ./src/multimodal ./src/inference
```

## 7. T12.4 checklist status

- [x] Benchmark model load, prefill, decode, time-to-first-token, tokens/sec, latency percentiles, peak RAM/VRAM, batch throughput. (Load: bundle + construction/quantize split. Prefill/TTFT and decode: generate-latency percentiles over prompt/generation lengths on the supported bundle path, explicitly full-recompute. Peak RAM: sampled peak-heap with transient caveat; VRAM: not applicable CPU-only, declared. Batch: pre-existing forward-batch series cited, sequential GenerateBatch documented.)
- [x] Include prompt lengths, generation lengths, concurrency, KV-cache settings, and quantization settings. (Prompt 16/64/256 chars × new 8/16; scheduler workers 1/2/4 × 8 submitters plus generator serialization finding; KV append by context length and loop forward kinds; quantization formats none/int8/int4/nf4/fp4.)
- [x] Compare quality/perplexity or task metrics when precision/quantization differs. (Fidelity-to-dense logit metrics per format in section 4; true perplexity/task quality is not measurable on the only reproducible artifacts available — seeded construction models — and is declared as such rather than fabricated.)
- [x] Benchmark image/audio/video preprocessing separately from model execution. (Section 5.)
- [x] Use only model artifacts that are supported and reproducible. (In-test seeded construction + supported bundle export/load path only.)

Acceptance met: serving results include load/preprocess/runtime/queue breakdowns (section 2) and quality/precision annotations (section 4) for every inference number reported.
