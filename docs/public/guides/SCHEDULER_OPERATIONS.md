# Panduan Operasional Scheduler Inference (TASK_20)

Dokumen ini merangkum status nyata scheduler/admission T20 per 2026-12-08.

## Status
- T20.0 baseline parsial: inventaris + baseline awal tercatat.
- T20.1/T20.2 selesai di level scheduler: `RequestMeta`/`AdmissionConfig`/`CompatibilityKey`.
- T20.3 dasar selesai: fair queue priority+aging+deadline, per-class active limit, stress test anti-starvation.
- T20.4 parsial: `PrefillChunkSize` (KV-cache-aware path), fallback batch sequential; continuous batching kernel GGUF belum.
- T20.5 parsial: semantic prefix-cache key + isolasi tenant/revisi model; belum block/page allocator COW.
- T20.6 parsial: cancellation/drain release reservation, adaptive limit helper; preemption/retry-idempotency end-to-end belum.
- T20.7 parsial: test fokus lulus; race/long-duration/native cross-platform belum lengkap.

## Trade-off
- Default aman: non-batched path.
- Chunked prefill hanya untuk `ForwardFn` yang memperbarui KV cache. Path GGUF/bundle kini inkremental berstate KV (T30.1) dan chunking terhubung lewat opsi `PrefillChunkSize` pada `GGUFGeneratorOptions`/`TextGenerator` (T30.3; hasil token identik dengan prefill sekaligus, overhead single-stream terukur).
- Prefix cache reuse hanya saat semantic key terbukti (model revision/tokenizer/posisi/attention; tenant/policy memisahkan).
- Admission menolak saat budget queue/token/KV/memory penuh (fail-fast) atau menunggu sampai `MaxWait`/deadline.

## Batas/Belum Didukung
- Continuous batching terhubung ke eksekusi nyata lewat adapter `InferFunc` (`GGUFGenerator.InferFunc`/`TextGenerator.InferFunc`) dengan grouping kompatibilitas; eksekusi anggota batch sekuensial secara default dan dapat dibuat bersamaan antar-stream lewat `ContinuousBatchConfig.ExecuteConcurrent` (T30.3). Kernel batched/padded paralel belum ada; `TextGenerator` tetap menserialisasi secara internal.
- Belum ada preemption prefill/decode nyata.
- Block allocator tensor (T30.2) tersedia opt-in untuk KVCache mode blok: lease tensor dari `KVBlockAllocator`, reuse pool terbatas `MaxBlocks`, snapshot prefix berbagi lease (blok ekor ditulis ulang/COW). Kernel attention paged per blok belum ada.
- Belum ada bukti race/long-duration/Linux AMD64+ARM64 untuk path T20 baru.

## Verifikasi Fokus
- `go test ./src/inference -run "TestRequestScheduler|TestFairQueue|TestGroupCompatible|TestAdaptiveLimits|TestRunBatchSequentialPreservesOrderAndCancellation" -count=1`
- `go test ./src/generation -run "TestPrefixCache|TestGeneratorChunkedPrefill" -count=1`
- `go vet ./src/inference/... ./src/generation/...`
