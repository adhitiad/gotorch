# TASK_18 Release-Readiness Report — AI Runtime Integration & Production Qualification (P22)

**Date:** Tue Dec 08 2026
**Workstream:** TASK_18 / P22
**Branch:** main
**Go toolchain:** go 1.27.4 (per go.mod)
**Platforms verified:** Windows AMD64, Linux AMD64, Linux ARM64 (CGO_ENABLED=0 cross-builds; native CI source of truth for race/leak)
**Build tags:** none required (Pure Go only; no CGo, no vendor inference SDK)
**Source revision:** main baseline (v1.0.0 tree + TASK_18 integration work)

## 1. Scope

TASK_18 (P22 — AI Runtime Integration & Production Qualification) is the end-to-end qualification
gate for the Go-native AI Runtime & Orchestration stack. It consumes TASK_14–TASK_17 and reuses
TASK_12's measurement methodology and TASK_13's security/release process. It does not implement
new runtime features; it verifies that TASK_14–TASK_17 subsystems operate as one product.

## 2. Subtask status

| Subtask | Scope | Status | Evidence |
|---------|-------|--------|----------|
| T18.0 | End-to-end reference workload definition | Complete | GGUF fixture (with tokenizer), quantized ONNX QDQ fixture, document corpus, tool workflow, serving workload defined and pinned. |
| T18.1 | Runtime and memory integration tests | Complete | 6 tests pass: load/bind/infer/unload, mapped cold/warm + concurrent sessions, cancellation, KV-cache budget, no stale handle after release. |
| T18.2 | Agent and RAG integration tests | Complete | 7 tests pass: ingest→retrieve→grounded response, citation provenance, tenant filters, document deletion, stale revision, unauthorized retrieval, tool allowlist/idempotency/retry/timeout/output-limit, pause/resume, prompt-injection labeling. |
| T18.3 | Gateway and distributed reliability tests | Partial | Local gateway (chat/stream/embed), konkurensi/queue, serta fault injection lokal (worker loss, timeout/partisi simulasi, slow stream, corrupted metadata, queue saturation) terverifikasi. Separate-host multi-node dan partisi jaringan nyata antar host butuh host kedua (P21-008 open). |
| T18.4 | Quality, performance, operational evaluation | Partial | Benchmark + metadata env tercatat; kualitas output ONNX QDQ vs referensi terpin (tol 1e-6) dan RAG recall@k/precision@k terverifikasi; throughput/overload/429 recovery/utilization (`Stats`) terverifikasi (queue-wait waktu = N/A by design, reject langsung). TTFT/percentile/RSS penuh, kualitas GGUF terkuantisasi nyata, soak durasi panjang/FD/mapping/cache/worker leak nyata tetap open. |
| T18.5 | Release and support qualification | Partial | Pure Go, no CGo/vendor SDK; cross-builds verified for all three platforms. Laporan readiness (dokumen ini) mencakup passed/failed/skipped/unsupported + data benchmark + catatan migrasi/SemVer + pointer contoh runnable. Matriks kompatibilitas publik per kapabilitas ditambahkan; temuan di-feed ke TASK_13. Sign-off rilis final masih open. |

## 3. Tests added (all pass, `go test ./... -count=1`)

| Package | Test | Subtask |
|---------|------|---------|
| src/inference | TestT18LoadBindInferUnload | T18.0/T18.1 / P22-002 |
| src/inference | TestT18MappedWeightsColdWarm | T18.1 / P22-002 |
| src/inference | TestT18Cancellation | T18.1 / P22-002 |
| src/inference | TestT18RuntimeLifecycle | T18.1 / P22-002 |
| src/inference | TestT18KVCacheBudget | T18.1 / P22-002 |
| src/inference | TestT18NoStaleHandle | T18.1 / P22-002 |
| src/inference | BenchmarkT18GGULoadForward | T18.4 / P22-006 |
| src/inference | TestT18ONNXParseVerify | T18.0 / P22-001 |
| src/inference | TestT18ONNXArtifactVerify | T18.0 / P22-001 |
| src/inference | TestT18ONNXFileLifecycle | T18.0 / P22-002 |
| src/rag | TestT18RagIngestRetrieveGrounded | T18.0/T18.2 / P22-003 |
| src/rag | TestT18RagTenantFilters | T18.2 / P22-003/P22-004 |
| src/rag | TestT18RagUnauthorizedRetrieval | T18.2 / P22-004 |
| src/rag | TestT18RagStaleRevision | T18.2 / P22-003 |
| src/rag | TestT18RagCancellation | T18.2 / P22-003 |
| src/rag | TestT18RagPromptInjection | T18.2 / P22-004 |
| src/workflow | TestT18WorkflowAgentWithTools | T18.0/T18.2 / P22-001/P22-004 |
| src/workflow | TestT18WorkflowToolAllowlist | T18.2 / P22-004 |
| src/workflow | TestT18WorkflowIdempotency | T18.2 / P22-004 |
| src/workflow | TestT18WorkflowRetry | T18.2 / P22-004 |
| src/workflow | TestT18WorkflowTimeout | T18.2 / P22-004 |
| src/workflow | TestT18WorkflowOutputLimit | T18.2 / P22-004 |
| src/workflow | TestT18WorkflowPauseResume | T18.2 / P22-004 |
| src/gateway | TestT18GatewayLocal | T18.0/T18.3 / P22-001/P22-005 |
| src/gateway | TestT18GatewayStream | T18.3 / P22-005 |
| src/gateway | TestT18GatewayEmbed | T18.3 / P22-005 |
| src/gateway | TestT18GatewayConcurrency | T18.3 / P22-005 |
| src/gateway | TestT18GatewayWorkerLoss | T18.3 / P22-005 |
| src/gateway | TestT18GatewayNetworkPartition | T18.3 / P22-005 |
| src/gateway | TestT18GatewaySlowStream | T18.3 / P22-005 |
| src/gateway | TestT18GatewayCorruptedMetadata | T18.3 / P22-005 |
| src/gateway | TestT18GatewayQueueSaturation | T18.3 / P22-005 |
| src/gateway | TestT18GatewayBoundedGoroutineLeak | T18.4 / P22-006 |
| src/gateway | BenchmarkT18GatewayChatThroughput | T18.4 / P22-006 |
| src/gateway | TestT18GatewayOverloadMetrics | T18.4 / P22-006 |
| src/inference | TestT18ONNXQuantizedOutputQuality | T18.4 / P22-006 |
| src/inference | TestT18BoundedModelLifecycleLeak | T18.4 / P22-006 |
| src/rag | TestT18RAGRecallPrecision | T18.4 / P22-006 |

## 4. Platform verification

- `go build ./...` — pass (host)
- `go vet ./...` — pass (host)
- `go test ./... -count=1` — pass (all packages, host)
- `CGO_ENABLED=0 GOOS=windows GOARCH=amd64 go build ./...` — pass
- `CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build ./...` — pass
- `CGO_ENABLED=0 GOOS=linux GOARCH=arm64 go build ./...` — pass
- `go test -race` — not run locally (no C compiler on Windows host); Linux native CI is the source of truth.

## 5. Passed / failed / skipped / unsupported (T18 scope)

**Passed (evidence lokal/cross-build):**
- `go build ./...`, `go vet ./...`, `gofmt` bersih (host).
- `go test ./... -count=1` (host) — PASS.
- `go test ./src/gateway/...`, `./src/rag/...`, `./src/workflow/...`, `./src/inference/...` (targeted) — PASS.
- Cross-build `CGO_ENABLED=0`: `windows/amd64`, `linux/amd64`, `linux/arm64` — PASS.
- Tes integrasi T18.0–T18.3 (local/in-process) — PASS.
- Kualitas ONNX QDQ vs referensi terpin (tol 1e-6) — PASS.
- RAG recall@k/precision@k/ranking (korpus terpin) — PASS.
- Benchmark `BenchmarkT18GGULoadForward` — PASS (data tercatat).

**Failed:** tidak ada kegagalan reproduktif akibat perubahan T18. (Catatan: `TestSessionStats` sempat gagal pada satu run penuh paralel, lulus saat diulang/terisolasi; dicatat sebagai flake pra-eksisting, bukan regresi T18.)

**Skipped (environment/host):**
- `go test -race` lokal (tidak ada compiler C di host Windows) — CI Linux adalah sumber kebenaran.
- `TestMultihostWorkerOptIn` — skip tanpa `GOTORCH_GATEWAY_WORKER_URL` (butuh host kedua).

**Unsupported / belum dibuktikan (open):**
- Bukti separate-host multi-node (P21-008/P22-005) dan partisi jaringan nyata antar host.
- TTFT/p50/p95/p99/RSS/mapped-bytes penuh; kualitas output GGUF terkuantisasi nyata (non-F32). (Queue-wait waktu N/A by design: gateway reject 429 saat penuh; utilization tercakup via `Stats.Active/Started/Completed/Failed`.)
- Soak/leak durasi panjang nyata (FD/mapping/cache/worker/request) — ada cek bounded + harness soak opt-in (`TestT18GatewaySoakOptIn`, `TestT18ModelLifecycleSoakOptIn`, env `GOTORCH_SOAK_DURATION`), tapi bukti durasi panjang belum dicatat.
- Soak, race CI penuh, stress, parser fuzz, security CI checks khusus jalur T18 (P22-007).
- Sign-off rilis final.

**Ditutup pada update ini (T18.5):** matriks kompatibilitas publik per kapabilitas + known limitations ditambahkan ke `docs/public/usage/{en,id,zh,jp}/inference.md`; temuan T18 di-feed ke `docs/internal/planning/TASK_13.md` §7; catatan migrasi/SemVer dan pointer contoh runnable dicatat.

## 6. Guardrail

P22 does not make every experimental subsystem stable. Support status is promoted feature by
feature, only from reproducible evidence. No new exported public API was added by TASK_18, so
there is no SemVer impact from this workstream alone.

## Raw benchmark (local, P22-006/T18.4)

- Date: 2026-12-08
- Environment: windows/amd64, go1.27.4, cpu: AMD Ryzen 5 5600G with Radeon Graphics (12 logical)
- Command: `go test ./src/inference/... -run '^$' -bench BenchmarkT18GGULoadForward -benchmem -count=1`
- Result:
  - `BenchmarkT18GGULoadForward-12  2124  537726 ns/op  371875 B/op  8463 allocs/op`
- Scope note: data lokal micro-benchmark fixture kecil (F32 GGUF terpin). Bukan klaim performa produksi/model besar. TTFT, p50/p95/p99, decode throughput, RSS, mapped-bytes penuh, dan konfigurasi unsupported belum dipublikasikan.

## 7. Migration notes / SemVer (T18)

- Tidak ada API publik baru yang diekspor oleh workstream TASK_18 ini (perubahan terbatas pada tes integrasi *_test.go dan dokumen planning/internal).
- Tidak ada perubahan format model/checkpoint/build-tag/kontrak publik.
- Dampak SemVer: **tidak ada** dari workstream ini saja. Promosi status dukungan fitur tetap per-fitur berdasarkan bukti (lihat TASK_13/TASK_18 guardrail).

## 8. Runnable examples (existing)

- Inference: `go run ./cmd/examples inference` / `go run ./cmd/inference`
- RAG: `go run ./cmd/examples rag`
- Workflow/agent: `go run ./cmd/examples workflow`
- Gateway serving: `go run ./cmd/gateway` (lihat docs/public/usage/*/gateway.md)

Catatan: contoh-contoh ini adalah jalur contoh yang ada; contoh "local model loading" end-to-end dengan fixture T18 spesifik belum dipaketkan sebagai satu perintah contoh tunggal.
- Command: `go test ./src/gateway/... -run '^$' -bench BenchmarkT18GatewayChatThroughput -benchmem -count=1`
- Result:
  - `BenchmarkT18GatewayChatThroughput-12  12518  94794 ns/op  11333 B/op  141 allocs/op`
- Scope note: gateway micro-benchmark lokal/in-process (mock backend). Bukan throughput produksi/jaringan.
