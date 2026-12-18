# TASK 9 — Production Inference & Deployment

> **Status:** In progress — T9.0 audit complete (2026-12-07); T9.1 runtime lifecycle complete (2026-12-07); T9.2 complete for declared decoder-only bundle path with explicit full-recompute/KV-policy caveats (2026-12-07); T9.3 scheduler/batching partial (prefix/KV cache primitive done; grouping continuous batching + mode iteration-level scheduler implemented without batched kernel or production model-stepper wiring — see T9.3 continuous-batching item) (2026-12-07; diperbarui 2026-12-18); T9.4 policy/diagnostics/quality comparison + post-load quantized bundle serving + compiled-graph cache primitive done; end-to-end pre-quantized artifact loading still pending (2026-12-07); T9.5 HTTP API done including OpenAI-shaped chat/completions subset on app/serving with published exact scope (owner scope decision 2026-12-18; core /v1/infer remains GoTorch-specific) (2026-12-07; diperbarui 2026-12-18); T9.6+ pending
> **Target branch:** `main`
> **Related published contracts:** `docs/public/guides/ARCHITECTURE.md`, `COMPILER.md`, `MODEL_INTEROP.md`, `KNOWN_LIMITATIONS.md`, `SERVING_API.md`, `API_STABILITY.md`
> **Dependencies:** TASK_4, TASK_5, TASK_6, TASK_8; selected training/checkpoint artifacts from TASK_7.

## 1. Objective

Turn supported GoTorch models into reliable inference applications and services. Provide offline and online execution, model lifecycle, scheduling, batching, observability, and deployment artifacts while preserving a dependency-light Go-native runtime.

The main branch has inference/runtime packages and model execution primitives, but model metadata parsing, a model artifact reader, a reference accelerator adapter, and a model API are not equivalent to a production model-serving system. The actual serving matrix must be audited before any feature is marked implemented.

## 2. Design constraints

- CPU/Pure Go inference remains the mandatory portable fallback.
- Accelerator use requires an executable backend; reference/host-memory paths are never presented as hardware acceleration.
- Model loading and requests are untrusted; enforce limits before allocation.
- Offline inference, in-process inference, and network serving are separate capabilities.
- Runtime concurrency, queues, batching, memory, and cancellation are bounded.
- Deployment binaries should remain compatible with the main platform and release policies.

## 3. Work breakdown

### T9.0 — Inference runtime audit

- [x] Audit `src/inference`, `src/generation`, `src/runtime`, `src/transformer`, `src/interop`, `src/quantization`, CLI, and current examples. Evidence: [`TASK_9_AUDIT_T9.0.md`](TASK_9_AUDIT_T9.0.md) §2 (inventaris paket/API/tes), §1 (eksekusi tes terfokus).
- [x] Distinguish primitive forward execution, full model inference, generation, batch inference, and serving API. Evidence: audit §3 (pemetaan kemampuan berbasis kode + workflow runnable).
- [x] Inventory model formats and architecture support from compatibility matrices. Evidence: audit §4 + `docs/public/guides/MODEL_INTEROP.md` (Safetensors/native/ONNX/HF subset, decoder-only build/load experimental, bundle export/load).
- [x] Record startup, load, first inference, steady-state latency, memory, and concurrency baselines. Evidence: audit §5 (KV cache bench nyata, session concurrent pass, model bench ada tapi full-recompute/tidak dijalankan penuh; gap end-to-end load/first-token/steady-state/RSS dicatat eksplisit).

**Acceptance:** documented status is based on runnable model workflows. Evidence: `TASK_9_AUDIT_T9.0.md` §1/§6.

### T9.1 — Unified model runtime and lifecycle

- [x] Define load, validate, prepare, warm-up, ready, draining, failed, and closed states. Evidence: `src/inference/model_runtime.go` (`RuntimeState`, transisi `Load` load->validate->prepare->warmup->ready, `Drain`, `Close`, `Failed` saat load gagal).
- [x] Add explicit model handle/session ownership and safe concurrent calls. Evidence: `ModelRuntime` memiliki backend+identity+limits; `Run` aman dipanggil konkuren dengan slot in-flight/queue dan lock.
- [x] Define memory limits, workspace reservation, and model unload. Evidence: `ModelLimits{MaxInFlight,MaxQueue,MemoryLimitBytes,WorkspaceBytesPerRun}` + reservasi workspace per-run (accounting boundary) + `Unload/Close`; tes `TestModelRuntimeWorkspaceLimit`.
- [x] Support context cancellation and bounded execution. Evidence: cek `ctx` saat load/run/wait queue; antrean bounded dan penolakan `ErrResourceExhausted`; tes `TestModelRuntimeCancellationAndBoundedQueue`.
- [x] Define model version/revision identity and runtime capability snapshot. Evidence: `ModelIdentity`, `CapabilitySnapshot`, `Snapshot()`; tes `TestModelRuntimeSnapshotAndIdentity`.
- [x] Add clean shutdown and in-flight request behavior. Evidence: `Drain/Close` menutup jalur masuk, membangunkan waiter antrean (`drainCh`), menunggu in-flight (`WaitGroup`), close backend; tes lifecycle/close-waits-inflight/unblocks-queued-waiter.

**Acceptance:** lifecycle, concurrent execution, cancellation, and unload tests pass without resource leaks. Evidence: `go test ./src/inference -count=1` PASS (termasuk tes baru T9.1). Catatan: limit memori/workspace saat ini adalah accounting runtime (bukan integrasi allocator nyata).

### T9.2 — Offline inference and generation

- [x] Complete batch and sequence inference APIs for declared models. Evidence: `src/inference/text_bundle.go` menambah `LoadTextModelBundle` yang memuat bundle `interop.ExportDecoderOnlyModel` end-to-end (`ReadModelBundlePlan` + `interop.LoadModelBundle` + tokenizer dari `data.FromDirectory`/`NewTokenizerFromConfig`) dan mengembalikan `TextGenerator` siap pakai; batch/sequence prompt didukung lewat `Generate/GenerateBatch/GenerateStream`. Tes end-to-end sintetis: `TestLoadTextModelBundleEndToEnd` (`src/inference/text_bundle_test.go`) memuat bundle decoder-only kecil, memetakan plan, lalu menghasilkan token. Catatan: cakupan model mengikuti subset decoder-only yang didukung interop; belum ada bukti fixture model HF nyata.
- [x] Integrate TASK_6 tokenization and generation configuration. Evidence: `ApplyHuggingFacePlan` (`src/inference/text_config.go`) memetakan `HuggingFacePlan.SamplingConfig`, `DoSample` (false => greedy), EOS stop token, `MaxNewTokens`, `MaxLength`/`MaxPositionEmbeddings` ke `TextGenerator`; tokenizer dimuat dari aset bundle. Tes: `TestApplyHuggingFacePlanSampled/Greedy/Validation`, `TestReadModelBundlePlan` (`src/interop/model_bundle_plan_test.go`).
- [x] Add KV cache integration and clear/reset/eviction policy. Evidence: `generation.CachePolicy`/`CacheEvictionPolicy` (`src/generation/cache_policy.go`) + `KVCache` capacity/reset/`EvictOldest`/`PositionOffset` (`src/generation/kv_cache.go`) + `Generator.CachePolicy` enforcement (`src/generation/generate.go`); `TextGenerator.CachePolicy` diteruskan ke generation. Tes: `src/generation/cache_policy_test.go` (`TestCachePolicyValidate`, `TestKVCacheEvictOldest*`, `TestGeneratorCachePolicyReject/EvictOldest/DefaultUnbounded`, `TestKVCachePolicyStored`) dan `TestTextBundleCachePolicy` (`src/inference/text_bundle_test.go`). Catatan: jalur bundle decoder-only saat ini menjalankan forward penuh atas riwayat token (tanpa KV state internal transformer) sehingga menolak `evict-oldest` dan membatasi konteks dengan kapasitas/`max_position_embeddings`; ini bukan klaim KV-cache produksi per-layer pada forward transformer.
- [x] Add batch-size/sequence-length limits and explicit output ownership. Evidence: `TextLimits` (MaxBatchSize/MaxPromptTokens/MaxNewTokens/MaxTotalTokens) divalidasi; output slice disalin; tes `TestTextGeneratorBatchAndLimits`.
- [x] Add streaming token generation for interactive use. Evidence: `GenerateStream` meneruskan emit per token; tes `TestTextGeneratorGenerateAndStream`.
- [x] Ensure inference can run without training-only dependencies. Evidence: paket inferensi/generation tidak bergantung pada paket training; path bundle memakai `interop`, `data`, `generation`, `tensor`, `nn`, `autograd`.

**Acceptance:** clean examples load and run supported models, and output matches reference fixtures. (Terpenuhi parsial secara lokal: bundle decoder-only sintetis kecil dapat dimuat dan di-generate end-to-end dengan tokenizer byte + plan HF tervalidasi; belum ada fixture model HF nyata/benchmark kualitas output model besar. Tetap jujur: forward bundle adalah full-recompute, bukan KV-cached transformer produksi.)

### T9.3 — Request scheduler and dynamic batching

- [x] Define request queues, admission control, concurrency, deadlines, and fair scheduling. Evidence: `src/inference/scheduler.go` (`RequestScheduler`, FIFO queue bounded, `SchedulerConfig{Workers,QueueSize,MaxWait}`, deadline/konteks).
- [x] Implement micro-batching for compatible requests. Evidence: `src/inference/batch.go` (`BatchSession`, count/timer batching) + tes `src/inference/batch_test.go` existing PASS.
- [ ] Add continuous batching only when model/runtime execution supports safe interleaving. Progress: dua mekanisme scheduler ada — grouping whole-request (`EnableContinuousBatching`, `src/inference/scheduler_batch.go`: sekuensial atau goroutine konkuren per request, tanpa kernel batched/padded; setiap request tetap forward batch-efektif-1) dan mode iteration-level opt-in (`EnableIterationSteps`/`StepInferFunc`, `src/inference/scheduler_iteration.go` dari T49.10; satu step per request aktif per iteration, admission hanya di batas iteration, `Workers==1`, saling eksklusif dengan grouping; tes `TestIterationSteps*` hijau). Yang masih terbuka: belum ada adapter produksi yang memasang model stepper nyata ke `StepInferFunc` (hanya dipakai tes dengan fungsi palsu), belum ada kernel batched/padded (`src/inference/gguf_batch.go` menyatakan batching sebagai eksekusi sekuensial per stream), dan `TextGenerator.GenerateStream`/`GenerateBatch` tetap menyerialkan per instance lewat `g.mu` (`src/inference/text_generate.go`). Item tetap `[ ]` sampai eksekusi model nyata terinterleaving aman terbukti, bukan hanya mekanisme scheduler-nya.
- [x] Add per-request cancellation, queue timeout, backpressure, and overload rejection. Evidence: `RequestScheduler.Submit` menangani `ctx.Done`, `MaxWait`, antrean penuh, stopping; tes `TestRequestSchedulerOverloadAndCancellation`/`TestRequestSchedulerQueueTimeoutMaxWait`.
- [x] Define priority/fairness policy and maximum wait. Evidence: policy FIFO eksplisit (nama/implementasi channel queue), `MaxWait` di config; belum ada prioritas multi-level.
- [x] Add prefix/KV cache only with bounded capacity and isolation rules. Evidence: `src/generation/prefix_cache.go` (`PrefixCache`, `PrefixCacheConfig`) menyimpan snapshot KV per prefix token dengan batas `MaxEntries`/`MaxTokens`, exact-match token key (hash + compare), retain tensor pada Put/Get untuk isolasi handle, FIFO eviction, penolakan state dengan eviction offset, dan `Close` untuk cleanup; `Generator.PrefixCache`/`TextGenerator.PrefixCache` (opt-in) memakai `GetLongest` + menyimpan prompt prefix setelah prefill. Tes: `src/generation/prefix_cache_test.go` (`PutGetIsolation`, `ExactMatchAndBounds`, `RejectsOffsetAndBadLength`, `TokenBudget`, `CanSeedGeneratorForward`, `GeneratorPrefixCacheReuse`). Catatan: opt-in saja; aman hanya untuk ForwardFn yang benar-benar memakai/memperbarui KV cache. Jalur bundle decoder-only saat ini full-recompute sehingga tidak boleh mengaktifkannya.

**Acceptance:** load tests prove queue and memory bounds and no request cross-contamination. Evidence: `TestRequestSchedulerLoadNoCrossContamination` (200 request, FIFO queue bounded, tidak ada cross-contamination, active=0). Batas memori dibuktikan secara tidak langsung lewat bound queue/worker (bukan metrik byte RSS).

### T9.4 — Quantized and backend-aware serving

- [x] Integrate TASK_4 quantized tensor semantics and TASK_5 kernel dispatch. Evidence: `LoadTextModelBundle` menerima `TextBundleOptions.Quantize` (`*transformer.QuantizedLinearConfig`) dan menjalankan `transformer.QuantizeDecoderOnlyModel` post-load sehingga proyektor Linear diganti `QuantizedLinear` (fused dequant+matmul kernel path). Tes: `TestLoadTextModelBundleQuantizedEndToEnd` (`src/inference/text_bundle_test.go`) memuat bundle decoder-only sintetis, mengkuantisasi int8, memverifikasi report byte-shrink, lalu generate. Catatan: ini kuantisasi weight-only in-memory setelah load float; bukan pemuatan artefak terkuantisasi terpisah dan bukan klaim akselerasi backend/hardware.
- [x] Define runtime policy for backend choice, explicit fallback, and unsupported ops. Evidence: `BackendPolicy`/`ResolveBackend`/`ResolveServingPlan` (`src/inference/backend_policy.go`, `src/inference/serving_plan.go`) memvalidasi seluruh operasi terhadap `UnsupportedOps`, mencatat fallback beserta cause, dan menolak backend yang tidak tersedia; tes `TestResolveServingPlan*`, `TestResolveBackend*`, `TestBackendPolicyCheckOperation`. Catatan: policy dipakai saat komposisi plan, belum dipanggil langsung dari `ModelRuntime.Run`.
- [x] Cache compiled artifacts by model/shape/backend fingerprint. Evidence: `ArtifactFingerprint`, `ArtifactCache`, `ServingPlanCache`, dan `CompiledGraphCache` (`src/inference/artifact_cache.go`, `serving_plan.go`, `compiled_cache.go`) menyimpan plan/artefak kompilasi secara in-memory bounded dengan kunci fingerprint; tes `TestArtifactFingerprintDeterministic`, `TestArtifactCache*`, `TestServingPlanCache*`, `TestCompiledGraphCacheByFingerprint/Validation`. Catatan: cache artefak compiler adalah primitive in-memory read-only; belum di-wire ke sesi compile/serving end-to-end.
- [x] Separate CPU, GPU-reference, and real-device behavior in diagnostics. Evidence: `ClassifyBackend` memisahkan `cpu_reference`/`cpu_simd`/`cpu_blas`/`gpu_reference`/`real_device`/`unknown`, dan `gpu-reference` tidak dilaporkan sebagai hardware-accelerated; tes `TestClassifyBackendSeparatesExecutionClasses`; `/v1/model` mengekspos `BackendInfo` (`TestServerModelReportsBackendDiagnostics`). Deteksi real-device masih berbasis nama backend; belum ada device nyata yang diuji.
- [x] Add model-quality/performance comparison for quantized variants. Evidence: `TestQuantizedVariantLogitSimilarity` (logit cosine terhadap model dense pada model konstruksi deterministik: int8 0.999852, int4 0.974298, nf4 0.939514, fp4 0.883718) dan `BenchmarkDecoderOnlyQuantizedFormats` (dense/int8/int4/nf4/fp4, batch 1 seq 64). Ini proxy model kecil pada satu host, bukan perplexity produksi; angka benchmark adalah pengukuran mentah, bukan klaim speedup.

**Acceptance:** no backend or quantization speedup is claimed without actual dispatch and end-to-end evidence. (Sebagian: `TestServingPlanSelectedBackendDispatches` membuktikan backend hasil policy menjalankan kernel nyata lewat `compute.Run`; integrasi model terkuantisasi ke serving end-to-end belum ada, sehingga acceptance belum terpenuhi dan tidak ada klaim speedup.)

### T9.5 — Network API and model server

- [x] Define versioned HTTP/gRPC or other transport API as a separate optional server layer. Evidence: HTTP `/v1` di `app/serving` (stdlib `net/http`), kontrak publik di `docs/public/guides/SERVING_API.md`; layer terpisah dari core tensor/kernel. gRPC belum disediakan dan tidak diklaim.
- [x] Add health, readiness, model list, metadata, and inference endpoints. Evidence: `/healthz`, `/readyz`, `/v1/models`, `/v1/model`, `/v1/models/{model_id}`, `/v1/infer`, `/v1/infer/stream`; tes `TestServerModelsAndMetadata`, `TestServerSetModelsValidation`.
- [x] Add request schema validation, payload/response size limits, auth middleware hooks, and rate limiting. Evidence: JSON ketat + penolakan trailing value (`TestServerRejectsOversizedAndTrailingJSON`), `MaxBodyBytes` → 413, `MaxResponseBytes` → 500 (`TestServerResponseSizeLimit`), `Auth` → 401, `RateLimiter` token bucket konkret → 429 (`TestRateLimiterTokenBucket`, `TestServerRateLimit`), timeout request. Auth/rate limit hanya untuk `/v1/*`; health/readiness tetap publik (`TestServerAuthDoesNotBlockHealth`).
- [x] Support streaming responses with disconnect cancellation. Evidence: `StreamInferencer` + NDJSON `/v1/infer/stream`, flush awal, error event, dan pembatalan context saat klien disconnect (`TestServerStreaming`, `TestServerStreamingNotImplemented`, `TestServerStreamingDisconnectCancels`).
- [x] Add structured logging and request correlation IDs. Evidence: `Config.Logger` (`slog`) mencatat `http_request` dengan request_id/method/path/status/bytes/duration_ms; `X-Request-ID` disanitasi (ASCII terlihat, maks 128) dan digenerate bila tidak valid (`TestServerStructuredLogging`, `TestRequestIDSanitization`, `TestServerRequestIDRoundTrip`).
- [x] Keep transport and service wiring outside core tensor/kernel packages. Evidence: implementasi di `app/serving` (stdlib net/http), tidak di `src/tensor`/`src/compute`.
- [x] Add OpenAI-compatible chat/completions subset only after generation semantics are stable; publish exact compatibility scope. Evidence: keputusan scope owner 2026-12-18 — subset diimplementasikan juga di permukaan TASK_9. `POST /v1/chat/completions` kini ada di `app/serving` (`chat.go`, `chat_stream.go`): skema messages/max_tokens/stream/sampling yang sama bentuknya dengan subset gateway TASK_17, prompt dirakit sebagai baris `role: content`, input inferencer `{"prompt", "messages", "max_tokens"?}` (kompatibel dengan adapter existing), respons `chat.completion`/`chat.completion.chunk` + SSE `[DONE]`, envelope error OpenAI `{error:{message,type,code}}`, strict decode, auth/rate-limit `/v1/*` berlaku seperti route lain. Tes: `TestChatCompletionsNonStream|StringOutput|Validation|UnknownModelAndStrictDecode|MethodNotAllowed|Stream|StreamUnsupported` (`app/serving/chat_test.go`). Scope persis terpublikasi di `docs/public/guides/SERVING_API.md` §Chat completions + §Compatibility scope: ini subset berbentuk OpenAI, **bukan** kompatibilitas OpenAI penuh — content hanya string, tanpa chat template, sampling divalidasi lalu diabaikan, usage hanya dari `generated_tokens` yang dilaporkan inferencer (`prompt_tokens` tidak diukur lapisan ini). Permukaan inti `/v1/infer` tetap GoTorch-specific apa adanya.

**Acceptance:** API contract, security, resource limits, streaming, and compatibility tests pass. (Terpenuhi: kontrak `/v1` termasuk subset chat/completions dengan scope terpublikasi, security/limits/streaming tests lulus, suite `app/serving` penuh hijau.)

### T9.6 — Packaging and deployment

- [x] Define model bundle layout: model manifest, weights, tokenizer, versioned config, checksums, and optional compiled cache. Evidence: bundle export/load memakai `model-manifest.json`, `config.json`, `generation_config.json`, bobot safetensors, aset tokenizer opsional, dan adapter opsional (`src/interop/model_export.go`, `model_build.go`); manifest memuat `checksums` SHA-256 per berkas dan `ReadModelBundlePlan`/load memverifikasi checksum bila ada (`TestReadModelBundlePlan`, `TestReadModelBundlePlanChecksumMismatch`, `TestExportLoadBundleRoundTripWithAdapter`). Compiled cache opsional kini didefinisikan di `compiled/` (`compiled-index.json` + artefak IR): `WriteCompiledCache`/`LoadCompiledCache` (`src/interop/model_bundle_compiled.go`) mengikat setiap entri ke versi IR, fingerprint graf dan digest SHA-256; cache tidak ada = hasil kosong bukan error, indeks invalid ditolak, entri rusak/tidak cocok diabaikan dengan alasan stabil (`checksum_mismatch`, `invalid_ir`, `ir_version_mismatch`, `fingerprint_mismatch`, `missing_artifact`) — bukan menggagalkan bundle. Tes: `TestCompiledCache*` (round-trip, direktori tidak ada, artefak diubah, fingerprint tidak cocok, indeks invalid/traversal/duplikat/kind asing, nama tulis invalid). Batas yang dinyatakan: hanya graf IR yang di-cache (`ExecutionPlan` belum punya format serialisasi), jadi tidak ada plan siap-eksekusi yang dimuat dari bundle atau dipercaya untuk eksekusi; aplikasi mengompilasi ulang secara lokal (`MODEL_INTEROP.md`).
- [ ] Add offline packaging and local deployment with no network required after staging. Progress: `gotorch model --dir <bundle> --verify` (`cmd/gotorch`, `src/inspect.Bundle`) memverifikasi manifest/checksum bundle secara offline tanpa memuat bobot; `ReadModelBundlePlan` menolak checksum mismatch. Belum ada perintah packaging penuh, image container, atau alur deployment lokal end-to-end.
- [ ] Provide container images only if reproducible and supported; do not make Docker mandatory for library consumers.
- [ ] Add Windows service/process and Linux service/container deployment guidance.
- [ ] Define environment/config validation and secret handling.
- [ ] Add deployment smoke tests on native platforms. Progress: ada smoke/integration test lokal untuk load+generate bundle sintetis (`TestLoadTextModelBundleEndToEnd`, `TestLoadTextModelBundleQuantizedEndToEnd`), verifikasi checksum bundle, dan smoke verify offline CLI path (`TestBundleVerifyOfflineSmoke` di `src/inspect`); belum ada smoke test deployment native/CI target bersih.

**Acceptance:** packaged model can be verified and loaded on a clean supported target.

### T9.7 — Observability and operations

- [ ] Expose request count, success/error, queue time, load time, tokens/sec, latency percentiles, memory, and backend dispatch. Progress: `ModelRuntimeStats` (`src/inference/model_runtime.go`) sekarang mencatat request count/success/error/rejected/in-flight/queue depth/reserved workspace plus `QueueWaitNS`/`RunNS`/`LastRunNS`; diekspos lewat `RuntimeSnapshot`. Belum ada load time, tokens/sec, latency percentiles, dan backend dispatch counters.
- [x] Add traces for tokenize, prefill, decode, transfer, kernel, and response stages. Evidence: tokenize/prefill/decode spans in `src/inference/text_generate.go`, `src/inference/gguf_generate_text.go`, dan `src/generation/stepper.go` (`TestTextGeneratorTracedTokenizePrefillDecode`); span `kernel` per dispatch bila `compute.Registry.Tracer` diisi (`src/compute/registry.go`, `registry_tracer_test.go`: sukses, error seleksi, konteks batal tanpa span); span `response`+`transfer` di `app/serving` bila `Config.Tracer` diisi (`TestServerTracedResponseAndTransferSpans`, `TestServerTracedHealthOnlyResponseSpan`). Stage baru `kernel`/`transfer`/`response` masuk himpunan tertutup `observability` (T9.7); `transfer` bermakna payload melintasi batas layanan pada jalur CPU — transfer host-device tidak ada dan tidak diklaim. Semua opt-in: tracer nil = tanpa span dan perilaku tidak berubah.
- [x] Ensure logs exclude prompt/output/model secrets by default. Evidence: `app/serving/server.go` log `http_request` hanya mencatat `request_id`, method, path, status, bytes, duration; tidak mencatat body prompt/output/model secrets.
- [ ] Add health-based drain/restart behavior.
- [x] Document SLO-like operational metrics without inventing guarantees unsupported by tests. Evidence: `docs/public/guides/SERVING_API.md` §SLO-like operational metrics memetakan sinyal yang benar-benar dipancarkan server (`http_request` slog: status/bytes/duration_ms; `X-Request-ID`; probe `/healthz`+`/readyz`) ke indikator gaya SLO (availability, error rate dengan pemisahan 5xx vs 4xx, latency dari duration_ms tanpa histogram bawaan, backpressure 429 karena tidak ada antrean, payload 413/500) tanpa satu pun angka target atau jaminan; jenis `observability.ReferenceSLOs` yang tidak berlaku di layer ini (`queue_saturation`, `worker_availability`, `memory_budget`) dinyatakan eksplisit. Kelas status 503/502/504 yang sebelumnya belum bertes kini dipin (`app/serving/operations_test.go`: `TestServerNotReadyReturns503`, `TestServerInferenceFailureReturns502`, `TestServerInferenceTimeoutReturns504`).

**Acceptance:** runtime behavior is diagnosable and sensitive model/request data is not logged inadvertently.

### T9.8 — Security, compatibility, and release

- [ ] Audit model bundle parsing, path traversal, decompression, file limits, and malicious metadata. Progress: export/load bundle memvalidasi nama berkas shard/asset, membatasi ukuran baca file (`maxBundleFileBytes`), memverifikasi checksum SHA-256 manifest bila ada, dan menolak traversal/corruption. Evidence: `src/interop/bundle_checksum.go`, `ReadModelBundlePlan` checksum verify, tes `TestReadModelBundlePlanChecksumMismatch`, `TestReadModelBundlePlanRejectsMaliciousMetadata` (traversal key + invalid checksum format), serta tes traversal/corruption shard yang sudah ada (`TestLoadModelBundleRoundTrip`/golden traversal cases). Catatan: tidak ada jalur dekompresi arsip di bundle path saat ini; audit masih perlu diperluas untuk metadata/format lain.
- [ ] Test request flood, oversized input, concurrent close/reload, memory exhaustion, and worker failure. Progress: ada tes rate limit/oversized body (`app/serving/ratelimit_test.go`, `middleware_test.go`) dan scheduler overload/cancel/queue timeout (`src/inference/scheduler_test.go`). Belum ada cakupan lengkap concurrent close/reload, memory exhaustion, dan worker failure.
- [ ] Update support matrix and deployment documentation.
- [ ] Include serving examples and smoke tests in release verification when applicable.

**Acceptance:** deployable paths pass platform, security, stress, and release checks.

## 4. Dependencies and downstream mapping

TASK_9 depends on TASK_4 numerical operations, TASK_5 compiler/runtime plans, TASK_6 complete model workflows, and TASK_8 input pipeline. It produces deployable examples and services for TASK_10 ecosystem and TASK_12 benchmarks.

## 5. Definition of Done

- [ ] At least one complete supported model is packaged and served end-to-end.
- [ ] Request lifecycle, concurrency, cancellation, queue, memory, and unload are tested.
- [ ] API authentication/rate/resource protections are documented and tested.
- [ ] Metrics distinguish model runtime from transport/data overhead.
- [ ] Deployment targets pass native smoke tests.
- [ ] Hardware support statements match physical execution evidence.

## 6. Progress

| Area               | Main baseline (T9.0 audit)                                                       | Required gap closure                                             |
| ------------------ | -------------------------------------------------------------------------------- | ---------------------------------------------------------------- |
| Inference package  | `Session`/`BatchSession` generik ada; tanpa model lifecycle/server API (`E1/E2`) | Complete model workflow + runtime lifecycle                      |
| Generation         | `Generator` callback + KV cache + sampling/stream ada; single-sequence (`E1/E2`) | Full supported decode path terintegrasi tokenizer/model          |
| KV cache           | Bounded capacity/append/slice/reset ada; microbench tercatat (`E2`)              | Parity/integrasi decode incremental model + policy multi-request |
| Batching/scheduler | `BatchSession` mikro-batch generik ada; belum scheduler serving (`E1/E2`)        | Admission control and dynamic batching                           |
| Model packaging    | Safetensors/native/ONNX/HF subset + bundle export/load experimental (`E1/E2`)    | Signed/verified deployable bundle                                |
| API server         | Tidak ada (`E1`)                                                                 | Optional production serving layer                                |
| Observability      | Tidak ada metrik/trace serving (`E1`)                                            | Request-level service metrics/traces                             |

**Guardrail:** an inference library package or model metadata parser is not a production model-serving deployment.
