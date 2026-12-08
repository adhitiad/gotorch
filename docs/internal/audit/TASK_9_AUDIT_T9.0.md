# TASK_9_AUDIT_T9.0 — Inference Runtime Audit (2026-12-07)

> Scope: `T9.0` audit only. No production-serving implementation claimed.
> Method: code/test inspection + focused execution on Windows AMD64 host.
> Evidence levels: `E1` = code inspection, `E2` = local test/benchmark executed, `E3` = runnable workflow/example confirmed.

## 1. Ringkasan eksekusi bukti

- `go test ./src/inference ./src/generation ./src/runtime -count=1` -> PASS (`0.793s`, `0.368s`, `0.323s`). `E2`
- `go test ./src/transformer -run Golden -count=1` -> PASS (`0.560s`). `E2`
- `go test ./src/interop -run "TestWorkflow|TestBuildAndLoadDecoderOnly|TestExportLoadBundle" -count=1` -> PASS (`0.953s`). `E2`
- `go test ./cmd/examples -count=1` -> PASS (`0.875s`). `E2`
- Benchmark (`go test ./src/generation -run '^$' -bench Benchmark -benchmem -count=1`, windows/amd64, AMD Ryzen 5 5600G): `BenchmarkKVCacheAppendStep-12 10000 912606 ns/op 1357950 B/op 136 allocs/op`; `BenchmarkKVCacheSliceRange-12 4012 343118 ns/op 722792 B/op 76 allocs/op`. `E2`

## 2. Inventaris paket (status aktual)

| Paket | Apa yang ada (bukti) | Kelas kemampuan | Gap utama terhadap serving produksi |
|---|---|---|---|
| `src/inference` (`session.go`, `batch.go`, tests) | `Session` worker-pool tetap + antrean bounded + cancellation + stats dasar; `BatchSession` micro-batch by count/timer. Input/output generik `any`. `E1/E2/E3` | Primitive execution/session scheduler (generic), bukan model server | Tidak ada model handle/load/validate/warmup/ready/draining/unload; tidak ada tokenizer/model binding; tidak ada auth/rate limit/payload limit/metrics latency percentile/streaming HTTP; `BatchSession` tanpa stats/limit policy yang setara; tidak ada isolasi request/model-level resource accounting. |
| `src/generation` (`generate.go`, `kv_cache.go`, `sampling.go`, tests/bench) | `Generator.Generate/GenerateStream` dengan `ForwardFn` callback; stop condition; sampling greedy/temp/top-k/top-p/repetition penalty; `KVCache` capacity/append/slice/reset/close. Single-sequence (`batch product == 1`). `E1/E2` | Primitive autoregressive decode loop (callback-driven) | Bukan full model serving path: butuh `ForwardFn` eksternal, tidak ada tokenizer/prompt assembly/output decode terintegrasi; tidak ada batch decode; logits diambil via loop `tensor.At` skalar; KV cache ownership/layout contract ada tapi bukan scheduler cache multi-request. |
| `src/runtime` (`manager.go`, tests) | `Manager` lifecycle start/stop ordered, reverse cleanup, idempotent close. `E1/E2` | Generic component lifecycle | Bukan runtime model/inference server; tidak ada registry model, health/readiness, drain request, reload, capability snapshot. |
| `src/transformer` (model/architecture/quantized/bench tests) | Konstruksi model decoder-only + forward eager di tape; golden forward ada. `model_bench_test.go` mencatat decode diukur sebagai full recompute (`[batch, seq+1]` forward), bukan incremental KV decode. `E1/E2` | Full model forward (eager) untuk arsitektur yang didukung; bukan serving runtime | Tidak ada jalur decode incremental KV-cache di model; tidak ada API inference level model bundle; tidak ada continuous batching/paged KV integration. |
| `src/interop` (config/plan/load/export/manifest/matrix tests) | Parse HF config/generation (subset tertutup), plan resolution, build+strict-load decoder-only dari Safetensors shard untuk layout llama/mistral/qwen2 (`experimental`, parity checkpoint sintetis), export/load bundle (+adapter path), ONNX import/export graph (bukan eksekusi), native/Safetensors bounded IO, compatibility/manifest matriks. `E1/E2/E3` | Model artifact parsing/loading/building (terbatas) | Dukungan arsitektur terbatas (decoder-only layout tertentu); klaim experimental; tidak ada loader generik semua HF; ONNX tidak executable; tidak ada verifikasi signature/deployable serving bundle policy. |
| `src/quantization` (package hadir, tests ada) | Paket quantization ada dan dipakai oleh interop/transformer (konversi bobot, quantized path). `E1` (audit paket, bukan rerun penuh di T9.0) | Primitive quantization/kernel/storage support | Integrasi serving policy/backend-aware quantized inference belum diaudit sebagai end-to-end serving path di T9.0. |
| `cmd/inference` (`main.go`) | Contoh MLP Linear/ReLU/Linear forward manual; tanpa tokenizer, tanpa load checkpoint, tanpa generation, tanpa server. `E1` | Toy primitive forward example | Bukan workflow model inference produksi. |
| `cmd/examples` (`inference.go`, `interop.go`, tests) | Contoh session scorer generik dan contoh ONNX marshal/parse graph; `go test` lulus. `E1/E2` | Contoh primitif | Tidak ada contoh end-to-end load bundle + tokenize + generate + decode + serve. |

## 3. Pemetaan kemampuan (T9.0 item 2)

- **Primitive forward execution:** ada (`cmd/inference` MLP forward; `transformer` model forward eager; `nn`/tensor path). `E1/E2`
- **Full model inference (model nyata + weights + input kontrak):** sebagian. Ada jalur `interop.BuildAndLoadDecoderOnlyModel` + forward model (terbatas arsitektur/layout, experimental, checkpoint sintetis). Tidak ada CLI/workflow produksi terpadu yang memuat bundle lalu infer dari input pengguna end-to-end. `E1/E2`
- **Generation (autoregressive decode):** ada sebagai primitive (`src/generation` + tests) dan golden generation berbasis full-recompute forward; bukan jalur serving streaming model+tokenizer terintegrasi. `E1/E2`
- **Batch inference:** ada primitive batching generik (`inference.BatchSession`, tests) dan batch forward tensor dimungkinkan di model; tidak ada request batching untuk generation/model API. `E1/E2`
- **Serving API:** tidak ada. Tidak ditemukan paket/server HTTP/gRPC model-serving, endpoint health/readiness/model/infer, auth/rate limit middleware. `E1`

## 4. Inventaris format/arsitektur (T9.0 item 3)

Sumber: `docs/public/guides/MODEL_INTEROP.md` + kode `src/interop`.

- **Safetensors:** reader/writer bounded, loader strict, shard index (`experimental`/bounded). `E1`
- **Native GoTorch container/state:** versioned + integrity metadata (`experimental`/bounded). `E1`
- **ONNX:** import/export `ModelProto` graph terbatas operator/dtype; tidak mengeksekusi model. `E1`
- **HF config/generation metadata:** subset tertutup versioned (`HuggingFaceMetadataVersion=1`); `llama/mistral/qwen2` mapping experimental, `bert/gpt2` planned. `E1`
- **Model build/load executable:** decoder-only layout llama/mistral/qwen2 via `BuildAndLoadDecoderOnlyModel` (experimental, synthetic parity; bukan parity checkpoint nyata). `E1/E2`
- **Bundle export/load:** `ExportDecoderOnlyModel`/`LoadModelBundle` (experimental) termasuk adapter path; tidak ada signing/encryption/deployment verification policy. `E1/E2`

## 5. Baseline terukur (T9.0 item 4)

| Metrik | Bukti | Nilai/status |
|---|---|---|
| Concurrency session | `TestSessionConcurrentSubmit` PASS; package inference tests PASS. | Lulus; belum ada load/stress latency percentile. `E2` |
| KV cache append steady-state microbench | `BenchmarkKVCacheAppendStep-12` | `912606 ns/op`, `1357950 B/op`, `136 allocs/op`. `E2` |
| KV cache slice/range | `BenchmarkKVCacheSliceRange-12` | `343118 ns/op`, `722792 B/op`, `76 allocs/op`. `E2` |
| Model prefill/forward bench | `src/transformer/model_bench_test.go` ada (`BenchmarkDecoderOnlyPrefill/Batch/DecodeFullRecompute`) | Ada tapi tidak dijalankan penuh di audit ini (biaya/waktu); decode dicatat sebagai full recompute, bukan cached decode. `E1` |
| Startup/load/first inference end-to-end | Tidak ada benchmark/CLI terintegrasi | **Gap:** belum terukur sebagai workflow model-serving. Perlu workflow load bundle -> first token/output -> steady-state. `E1` |
| Memory end-to-end serving | Tidak ada metrik runtime serving | **Gap:** baru ada alokasi microbench KV cache; tidak ada RSS/workspace/request-memory bound. `E1/E2` |

## 6. Gap audit terhadap T9.0 acceptance

T9.0 acceptance: "documented status is based on runnable model workflows."

- Status saat ini terdokumentasi dan didukung workflow runnable yang ada (unit/golden/interop workflow/examples). `E2/E3`
- Namun workflow runnable yang ada masih level primitive/terbatas (toy inference, graph interop, callback generation, decoder-only synthetic checkpoint build/load). **Belum ada workflow serving produksi end-to-end** (load bundle + tokenizer + generate + API/stream + lifecycle + metrics). Ini sesuai guardrail TASK_9.

## 7. Gap awal untuk T9.1+ (input backlog)

- Definisikan kontrak model handle/session terikat model+tokenizer+weights+config (bukan `InferFunc any`).
- Tambah jalur decode incremental KV-cache nyata di model decoder-only sebelum klaim generation performan.
- Tambah benchmark end-to-end terukur: load, first token, steady-state tokens/sec, p95 latency, alloc/RSS.
- Pisahkan API serving opsional (`app/` atau `cmd/`/layer terpisah) dari paket core.
- Tambah manifest/deployment bundle verification policy dan auth/rate/size limits untuk network path.
- Jangan klaim OpenAI-compatible sampai semantik generation stabil dan diuji.

## 8. Keputusan audit

- `T9.0` dapat ditandai selesai sebagai audit/dokumentasi bukti.
- `T9.1`–`T9.8` tetap belum dimulai/implemented; tidak ada klaim produksi.
