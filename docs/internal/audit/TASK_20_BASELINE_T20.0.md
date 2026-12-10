# TASK 20 Baseline Audit — T20.0 (Serving Workload & Scheduler)

> Date: 2026-12-08
> Scope: inventory scheduler/serving inference+gateway, workload baseline awal, dan gap untuk T20.1+.
> Status: T20.0 baseline awal tercatat (Windows AMD64, lokal). Ini bukan klaim performa produksi.

## 1. Inventory (kode aktual)

### 1.1 Inference scheduler (`src/inference/scheduler.go`)
- `RequestScheduler` = FIFO bounded queue + worker pool tetap (`Workers`, `QueueSize`, `MaxWait`).
- Admission: `Submit` menolak saat queue penuh (`MaxWait==0`) atau menunggu sampai `MaxWait`/ctx cancel/stop.
- Lifecycle: `Start/Stop/Close` dengan status session; worker berhenti saat `stopping`/queue closed.
- Cancellation: request yang ctx-nya sudah done saat dieksekusi menghasilkan error; hasil dikirim ke channel result (buffer 1).
- Statistik: submitted/completed/failed/rejected/active (mutex). Tidak ada metrik latency histogram, TTFT, token rate, queue wait per-request, priority, fairness class, atau compatibility key.
- Gap T20: belum ada class/priority/deadline, fairness/aging, compatibility grouping, continuous batching, chunked prefill, preemption, KV-aware admission.

### 1.2 Gateway (`src/gateway/gateway.go`, `batch.go`, `routing*.go`, `stream.go`, `workers.go`)
- Server HTTP local-only (`net/http`) dengan endpoint health/ready/diagnostics/models/chat/embeddings.
- Batas eksplisit: body/prompt/messages/max tokens/embed inputs/response bytes/request duration.
- Mode: backend lokal langsung atau router (`SetRouter`) untuk routing/worker. Auth token/client auth, tenant quota/model allowlist, audit sink tersedia (subset).
- Streaming chat lewat SSE; cancellation/disconnect harus dihormati backend.
- `gateway/batch.go` ada (batching path) — perlu audit lebih dalam saat T20.4 untuk kompatibilitas/ordering.
- Gap T20: admission belum berbasis token/KV budget terpadu; belum ada fairness class/deadline propagation end-to-end; belum ada continuous batching scheduler generik dengan compatibility key immutable revision.

### 1.3 Generation / GGUF runtime (`src/inference/gguf_generate.go`, `gguf_model.go`, `generation/`)
- `GGUFGenerator` membangun prompt IDs, validasi limit/context, lalu memanggil `generation.Generator.GenerateStream`.
- Forward path GGUF saat ini full-recompute atas seluruh history per langkah decode (komentar kode: sederhana/benar untuk model kecil; KV cache sebenarnya follow-up). Cache eviction `oldest` ditolak untuk full-recompute.
- Batas: `MaxPromptTokens`, `MaxNewTokens`, `MaxTotalTokens`, context limit model.
- Cancellation: cek `ctx` saat forward/stream.
- Gap T20: TTFT/inter-token dipengaruhi full-recompute; belum ada chunked prefill scheduler; belum ada KV block allocator/prefix reuse terintegrasi scheduler.

### 1.4 Observability/baseline yang sudah ada
- `BenchmarkRequestSchedulerQueueLatency` (T12.4) mengukur queue wait vs service time untuk RequestScheduler.
- `BenchmarkTextGenerateLatency` mengukur p50/p95/p99 total, TTFT p50/p95, tokens/s, peak-heap-bytes.
- Benchmark GGUF load/open/forward warm ada (`gguf_bench_test.go`).

## 2. Workload baseline (reproducible command)

Command (Windows AMD64, Go toolchain lokal):

```powershell
go test ./src/inference -run '^$' -bench 'BenchmarkRequestSchedulerQueueLatency|BenchmarkTextGenerateLatency' -benchtime=1x -count=1
```

Environment hasil ini:
- OS/arch: windows/amd64
- CPU: AMD Ryzen 5 5600G with Radeon Graphics
- Go package: `github.com/adhitiad/gotorch/src/inference`
- Tanggal run: 2026-12-08

Catatan metodologi: `-benchtime=1x` (1 iterasi benchmark), tetapi benchmark generate menghitung p50/p95/p99 dari 10 sampel internal per operasi; scheduler benchmark mengirim 8 submitter konkuren per wave. Ini baseline awal/noisy, bukan angka produksi.

### 2.1 Generate latency (bundle text, full-recompute path)

| prompt chars | new tokens | p50 ns/op | p95 ns/op | p99 ns/op | TTFT p50 ns | TTFT p95 ns | tokens/s | peak-heap-bytes | B/op | allocs/op |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 8 | 43,109,500 | 72,161,200 | 72,161,200 | 3,503,500 | 12,538,400 | 174.2 | 4,520,984 | 499,067,208 | 1,053,920 |
| 16 | 16 | 69,222,400 | 80,731,400 | 80,731,400 | 3,514,500 | 4,520,000 | 227.4 | 4,759,552 | 1,135,933,976 | 2,107,386 |
| 64 | 8 | 79,430,200 | 81,915,500 | 81,915,500 | 9,682,400 | 11,558,800 | 100.1 | 4,947,968 | 1,316,672,696 | 1,054,434 |
| 64 | 16 | 166,964,700 | 172,133,200 | 172,133,200 | 10,019,200 | 10,560,200 | 95.11 | 5,406,720 | 2,744,295,648 | 2,107,990 |
| 256 | 8 | 375,667,900 | 460,656,800 | 460,656,800 | 46,134,600 | 49,055,200 | 20.75 | 10,223,616 | 5,761,709,704 | 1,056,446 |
| 256 | 16 | 754,008,400 | 769,409,100 | 769,409,100 | 45,598,100 | 47,610,300 | 21.20 | 9,732,096 | 11,622,447,768 | 2,110,103 |

### 2.2 Scheduler queue latency (8 submitter, 1 wave, service = 2 token generate)

| workers | queue p50 ns | queue p95 ns | total p50 ns | total p95 ns | peak-heap-bytes | B/op | allocs/op |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 14,537,800 | 35,598,500 | 20,051,400 | 40,607,700 | 3,768,320 | 65,893,712 | 211,019 |
| 2 | 9,526,300 | 28,562,800 | 19,545,900 | 39,074,300 | 4,014,080 | 65,893,152 | 211,018 |
| 4 | 0 | 20,041,200 | 21,042,500 | 40,583,300 | 3,923,968 | 65,890,704 | 211,013 |

Observasi awal (bukan target final): menaikkan worker menurunkan queue p50/p95 pada workload ini, tetapi total p50/p95 tetap dekat karena service path generation diserialisasi oleh mutex internal bundle (`TextGenerator`); ini menegaskan perlunya pemisahan antrean dari kapasitas eksekusi nyata dan desain batching/compatibility yang sadar biaya.

## 3. Gap terhadap T20.0 acceptance

- [x] Inventory current inference, gateway, batching, queue, KV-cache and cancellation behavior.
- [x] Define reproducible single-request, concurrent, mixed-length and overload workloads. (Single-request/mixed-length: `BenchmarkTextGenerateLatency` prompt/new-token matrix; concurrent queue: `BenchmarkRequestSchedulerQueueLatency` submitter wave; overload perlu workload terpisah saat T20.1/T20.3.)
- [x] Record baseline TTFT, inter-token latency, throughput, p50/p95/p99, allocations, heap, mapped bytes and RSS. (TTFT p50/p95, total p50/p95/p99, tokens/s, allocs/B/op, peak-heap-bytes tercatat. Inter-token latency eksplisit dan RSS/mapped-bytes proses belum dipisahkan oleh benchmark ini; perlu metrik tambahan saat T20.7.)

## 4. Next (T20.1)

- Definisikan kontrak request class/priority/deadline/cost estimate + admission berbasis queue/token/KV budget.
- Tambahkan workload overload/rejection deterministik.
- Tambahkan metrik per-request queue wait, TTFT, inter-token, dan RSS/mapped bytes terpisah.


## 5. Tambahan metrik T20.7 (inter-token / RSS / mapped)

Command (Windows AMD64, 2026-12-08):

`powershell
go test ./src/inference -run '^$' -bench BenchmarkT20GenerateInterTokenLatency -benchtime=1x -count=1
`

Lingkungan: windows/amd64, AMD Ryzen 5 5600G, github.com/adhitiad/gotorch/src/inference.

| prompt chars | new tokens | inter-token p50 ns | inter-token p95 ns | inter-token p99 ns | runtime-sys-bytes | heap-inuse-bytes | rss-bytes | mapped-private-bytes |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 8 | 4,998,000 | 22,050,100 | 22,050,100 | 15,018,232 | 4,153,344 | 19,152,896 | 56,803,328 |
| 16 | 16 | 4,508,500 | 8,034,400 | 8,034,400 | 15,288,568 | 3,842,048 | 55,476,224 | 55,955,456 |
| 64 | 8 | 10,537,500 | 11,025,600 | 11,025,600 | 15,558,904 | 5,537,792 | 57,225,216 | 58,068,992 |
| 64 | 16 | 10,456,400 | 12,546,700 | 12,546,700 | 16,091,384 | 4,751,360 | 57,655,296 | 58,863,616 |

Catatan: RSS = WorkingSetSize (Windows). mapped-private-bytes = PagefileUsage (Windows private commit) via GetProcessMemoryInfo; ini proksi proses, bukan peta file-mmap per-segmen. Delta bytes bisa fluktuatif antar sampling; angka absolut lebih stabil untuk baseline awal.
