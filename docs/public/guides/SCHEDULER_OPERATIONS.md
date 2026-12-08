# Panduan Operasional Scheduler Inference (TASK_20)

Dokumen ini merangkum status nyata scheduler/admission T20 (P24) per 2026-12-08.

## Status
- T20.0 baseline parsial: inventaris + baseline awal tercatat (`docs/internal/audit/TASK_20_BASELINE_T20.0.md`).
- T20.1/T20.2 selesai di level scheduler: `RequestMeta`/`AdmissionConfig`/`CompatibilityKey`.
- T20.3 dasar selesai: fair queue priority+aging+deadline, per-class active limit, stress test anti-starvation.
- T20.4 parsial: `PrefillChunkSize` (KV-cache-aware path), fallback batch sequential; continuous batching kernel GGUF belum.
- T20.5 parsial: semantic prefix-cache key + isolasi tenant/revisi model; belum block/page allocator COW.
- T20.6 parsial: cancellation/drain release reservation, adaptive limit helper; preemption/retry-idempotency end-to-end belum.
- T20.7 parsial: test fokus lulus; race/long-duration/native cross-platform belum lengkap.

## Trade-off
- Default aman: non-batched path.
- Chunked prefill hanya untuk `ForwardFn` yang memperbarui KV cache; path full-recompute GGUF tidak boleh menganggap chunking memberi manfaat KV.
- Prefix cache reuse hanya saat semantic key terbukti (model revision/tokenizer/posisi/attention; tenant/policy memisahkan).
- Admission menolak saat budget queue/token/KV/memory penuh (fail-fast) atau menunggu sampai `MaxWait`/deadline.

## Batas/Belum Didukung
- Belum ada continuous batching kernel untuk GGUF full-recompute.
- Belum ada preemption prefill/decode nyata.
- Belum ada paged KV block allocator/COW sharing.
- Belum ada bukti race/long-duration/Linux AMD64+ARM64 untuk path T20 baru.

## Verifikasi Fokus
- `go test ./src/inference -run "TestRequestScheduler|TestFairQueue|TestGroupCompatible|TestAdaptiveLimits|TestRunBatchSequentialPreservesOrderAndCancellation" -count=1`
- `go test ./src/generation -run "TestPrefixCache|TestGeneratorChunkedPrefill" -count=1`
- `go vet ./src/inference/... ./src/generation/...`
