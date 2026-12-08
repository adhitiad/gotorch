# TASK 17 — Audit T17.0: Gateway Topology and API Contract

Tanggal audit: 2026-12-07. Dokumen ini adalah audit + kontrak beku untuk T17.1–T17.6.
Ia bukan klaim implementasi: tidak ada kode gateway pada item ini.

## 1. Inventaris kontrak existing

| Area | Yang sudah ada (terverifikasi di kode/test) | Batas/gap untuk gateway |
| --- | --- | --- |
| Sesi inference (`src/inference/session.go`) | `Session` + `ModelSession`: worker tetap, antrean terbatas, stats counter, cancellation ctx, close deterministik; `ModelSession` mendukung admission budget per-request (`SessionOptions.Budget`/`RequestBytes`) | Bukan HTTP; routing multi-model adalah milik gateway (T17.3) |
| Runtime model (`src/inference/model_runtime.go`, `gguf_model.go`) | `LoadedModel` (Descriptor/Manifest/Tokenizer/Forward/Close), loader GGUF read-only/mmap, materialisasi lazy, budget reservasi per-model | Subset arsitektur GGUF terbatas; format != kemampuan eksekusi |
| Generation (`src/inference/text_generate.go`, `gguf_generate.go`, `src/generation`) | `TextGenerator.Generate/GenerateStream/GenerateBatch` dengan `TextLimits` (prompt/new/total tokens), `GGUFGenerator.Generate/GenerateStream`, emit token sinkron per token; `max_tokens` per-request hanya ada di `TextGenerator` (GGUF dibatasi konfigurasi konstruksi) | Stream adalah callback sinkron in-process, bukan SSE/network; cancel mengikuti ctx |
| Embedding (`src/rag/embedding.go`) | Kontrak `Embedder` (metadata model/versi/dimensi/metrik) + `FuncEmbedder` sebagai titik adapter; `HashEmbedder` referensi test | Belum ada binding embedder model lokal TASK_14 yang dikapalkan; gateway hanya boleh mengekspos embeddings bila backend embedder terdaftar |
| Registry model lokal (`src/registry`) | Metadata lokal terversi skema, digest SHA-256 artefak, batas ukuran/path, path relatif terkunci | Registry lokal ≠ direktori worker gateway; digest adalah integritas, bukan autentikasi |
| Identitas worker (`src/distributed/identity.go`, `state.go`, `worker.go`, `topology.go`) | `Identity{RunID,WorkerID,Rank,WorldSize,Epoch}` tervalidasi; `WorkerManager`, membership snapshot, `WorkerHealth` di observability | Kontrak ini untuk collective/training world, bukan registrasi worker serving; T17.2 harus memetakan tanpa membocorkan tipe jaringan ke paket model |
| Transport & keamanan (`src/distributed/transport.go`, `tcp_transport.go`, `tls_config.go`, `limits.go`) | Interface `Transport`/`Authenticator` (Noop hanya lokal/test, wajib autentikasi untuk jalur remote), TCP transport, `TLSPolicy` (Disabled/Optional/Required), mTLS `RequireAndVerifyClientCert`, `ResourceLimits` (ukuran pesan/tensor/timeout/heartbeat) | Belum dipakai jalur inference apa pun; policy TLS default non-aktif harus dibalik untuk listener remote |
| Observability (`src/inference/observability.go`, `src/memory`, `src/workflow`) | `MemoryObservability` (storage stats + budget), counter sesi, event workflow terstruktur bebas payload | Belum ada metrik request gateway (latency/TTFT/queue) — milik T17.6 |
| Limit & error bersama | `errs` sentinel (`ErrInvalidArgument`, `ErrResourceExhausted`, `ErrUnsupportedOperation`, `ErrInternal`, dst.) + `errors.Is/As`; `TextLimits`, `RetrievalBudget`, `ResourceLimits` sebagai pola limit eksplisit | Pemetaan sentinel→HTTP adalah keputusan kontrak T17.1 (seksi 4) |
| HTTP yang sudah ada | Hanya: server HTTP docs di `cmd/gotorch-mcp` (bearer opsional), klien HTTP tool allowlist di `src/workflow/tool_http.go`, contoh `httptest` di bundle | **Tidak ada HTTP inference server.** T17.1 membangunnya baru di `src/gateway`; MCP bukan preseden serving |
| CLI lokal | `cmd/gguf` (inspect/load/generate offline), `cmd/inference` (MLP contoh), `cmd/examples` | Semua lokal/studi; tidak ada daemon serving |

## 2. Control plane vs data plane

- **Data plane** (T17.1–T17.4): menerima request inference, validasi schema, streaming SSE, eksekusi pada model backend lokal/adapter yang terdaftar di proses gateway yang sama. Jalur cepat lokal tidak boleh bergantung pada jaringan, registry eksternal, atau control plane mana pun.
- **Control plane** (T17.2–T17.3, T17.5): registrasi worker, heartbeat/lease, direktori kapabilitas model terverifikasi, routing/admission, auth client+worker, metrik. Control plane tidak pernah mengeksekusi tensor/kernel dan tidak boleh diimpor paket model (`src/inference`, `src/rag` tidak bergantung ke gateway/distributed).
- Batas tegas: gateway mengimpor backend lewat interface sempit (`ChatBackend`/`EmbedBackend` di T17.1); transport jaringan (TCP TLS distributed) tidak bocor ke paket model. Routing remote (data plane lintas proses) hanya setelah direktori kapabilitas T17.2 ada.

## 3. Topologi deployment

1. **Local-only** — library `src/gateway` dipakai in-process (Handler untuk `httptest`/embedding aplikasi) atau satu proses loopback. Tanpa worker remote, tanpa auth wajib (token opsional). Ini satu-satunya topologi yang boleh diklaim dari T17.1.
2. **Single-host multi-process** — proses gateway + proses worker di host sama (loopback), worker mendaftarkan diri ke direktori T17.2 dengan lease. Klaim hanya setelah test multi-proses T17.6 (`multiprocess_*` existing di distributed adalah preseden harness, bukan bukti gateway).
3. **Multi-host** — proses di host berbeda, wajib TLS/mTLS (`TLSPolicyRequired` + client cert), gateway restart/node-loss teruji. Klaim hanya setelah harness multi-machine lulus di host terpisah; test loopback bukan bukti multi-node (guardrail TASK_17).

## 4. Kontrak API yang dibekukan untuk T17.1

Versi API: prefix path `/v1`. Nama endpoint mengikuti bentuk OpenAI **subset**; itu tidak mengklaim kompatibilitas OpenAI penuh.

Endpoint T17.1:
- `GET /healthz` — liveness proses (tanpa auth). `200 {"status":"ok"}`.
- `GET /readyz` — readiness: `200` bila ≥1 model terdaftar, selain itu `503`.
- `GET /diagnostics` — ringkasan terbatas (model terdaftar + limit + counter request), tanpa prompt/output.
- `GET /v1/models`, `GET /v1/models/{id}` — metadata model: `id`, capabilities terpisah (`chat`, `embeddings`), context limit bila dinyatakan backend.
- `POST /v1/chat/completions` — subset: `model`, `messages[]` (`role` system/user/assistant, `content` string), `max_tokens`, `stream`. Parameter sampling yang diakui (`temperature`, `top_p`, `presence_penalty`, `frequency_penalty`, `seed`, `stop`, `user`) divalidasi tipenya lalu **diabaikan** — sampling adalah konfigurasi konstruksi backend, dinyatakan di docs. `n` selain 1 ditolak. Field tak dikenal ditolak.
- `POST /v1/embeddings` — subset: `model`, `input` string atau array string, `encoding_format` hanya `float`, `dimensions` hanya boleh sama dengan dimensi aktual backend (tidak ada truncation).

Perilaku bersama:
- Request ID: header `X-Request-Id` dari klien diterima bila ≤128 byte printable tanpa spasi/control; selain itu server membuat `req-<n>` urut per proses. ID ikut di header respons dan field `request_id` pada error.
- Limit eksplisit (default konservatif, semua dapat dikonfigurasi): body byte, jumlah & total byte pesan/prompt hasil assembly, cap & default `max_tokens`, jumlah & byte input embedding, byte respons, durasi request opsional. Limit backend (`TextLimits`) tetap ditegakkan backend dan dipetakan sebagai limit error.
- Auth transisi T17.1: token bearer opsional (`Authorization: Bearer …`, banding waktu-konstan) untuk semua endpoint kecuali `/healthz`. Ini **bukan** sistem auth/kuota/scopes T17.5.
- Prompt assembly chat deterministik: baris `role: content` digabung `\n`, ditutup `\nassistant:` bila pesan terakhir bukan assistant. Content parts non-string dan role lain (`tool`, function) ditolak pada subset ini.

Streaming (SSE) — semantik terminal:
- Header `Content-Type: text/event-stream` dikirim sebelum backend selesai; karena itu kegagalan backend setelah stream mulai dilaporkan sebagai `event: error` berisi error terstruktur generik, lalu stream ditutup **tanpa** `[DONE]`.
- Sukses: satu `data:` JSON `chat.completion.chunk` per delta (delta = satu token dari backend), chunk final dengan `finish_reason` (`stop`/`length`), lalu `data: [DONE]`.
- Disconnect klien membatalkan context request; backend wajib berhenti (emit mengembalikan error ctx) dan tidak ada `[DONE]` yang ditulis ke koneksi mati. Tidak ada retry otomatis: satu request HTTP = satu eksekusi generation (kebijakan retry/idempotency penuh milik T17.3).

Pemetaan error (JSON `{"error":{"message","type","code","request_id}}`, pesan generik statis — teks error backend/prompt tidak pernah diteruskan):
- `400 invalid_request_error` — schema/validasi, model tidak mampu melayani task (`model_not_capable`). `404 model_not_found` untuk model tak dikenal.
- `401 unauthorized` — token tidak cocok/hilang bila auth dikonfigurasi.
- `413 request_too_large` — body/prompt/input melampaui limit gateway.
- `429 limit_exceeded` — backend melaporkan `ErrResourceExhausted` (mis. token melampaui `TextLimits`).
- `499 request_cancelled` — context request batal sebelum respons selesai.
- `502 upstream_error` — backend mengembalikan data tak valid (byte berlebih, vektor non-finite/tak konsisten).
- `500 internal_error` — lainnya. Method salah: `405`.

## 5. Kapabilitas & bukti sebelum routing (beku untuk T17.2)

Deklarasi metadata saja tidak pernah cukup untuk routing produksi. Worker/model hanya eligible bila semua bukti berikut terpenuhi:
1. **Identitas terverifikasi**: worker terdaftar lewat jalur terautentikasi (mTLS/identity distributed untuk remote; proses lokal = identitas proses itu sendiri), versi kapabilitas cocok dengan versi gateway.
2. **Model benar-benar termuat**: loader sukses atas artefak yang digest-nya cocok dengan manifest/registry (bukan klaim nama model). Arsitektur termasuk subset eksekusi runtime (descriptor GGUF ter-load), tokenizer terikat terverifikasi terhadap vocab model.
3. **Operator/backend terpenuhi**: `ServingPlan`/manifest kompatibilitas menunjukkan operator model tersedia di backend terpilih.
4. **Memori dapat direservasi**: admission `memory.Budget` lolos untuk model + request (bukan hanya angka bebas di metadata).
5. **Kesegaran**: heartbeat/lease belum kedaluwarsa pada konfigurasi `distributed.ResourceLimits`; state load model `ready` terpisah dari liveness proses.

Urutan gate T17.2/T17.3: identity → capability descriptor tervalidasi → bukti termuat (digest+loader) → lease segar → reservasi memori → routing.

## 6. Trust boundary

- Klien HTTP tak tepercaya: semua body/field adalah data tak tepercaya; prompt dan output tidak pernah masuk log default (hanya counter request + request ID).
- File model GGUF/manifest tak tepercaya: parsing terbatas sudah ada di interop/inference; gateway tidak menambah permukaan load baru selain pemakaian loader existing.
- Worker remote tak tepercaya sampai terautentikasi (mTLS); pesan worker diperlakukan sebagai data tak tepercaya (batas ukuran `ResourceLimits`).
- Tenant adalah identitas yang dipasok aplikasi (T17.5); T17.1 hanya token tunggal opsional dan tidak mengklaim isolasi tenant.

## 7. Fixture yang direncanakan

- `gateway_local`: server in-process, satu model chat adapter + satu model embed, semua endpoint sukses.
- `gateway_malformed`: JSON rusak, field tak dikenal, role/content tak valid, body berlebih, model tak dikenal/tidak mampu → error terstruktur.
- `gateway_stream_cancel`: backend stream yang memblokir ctx; disconnect klien membersihkan stream (tanpa `[DONE]`), request berikutnya tetap dilayani.
- `gateway_limits`: `max_tokens` di atas cap, prompt melebihi `TextLimits` backend → `429`; embedding dimensi tak cocok → `400`.

## 8. Keputusan per subtask

- T17.1: paket baru `src/gateway` (stdlib HTTP saja, tanpa dependensi baru) + adapter backend (`TextGenerator` per-request `max_tokens`; `GGUFGenerator` dengan cap konstruksinya; `rag.Embedder` via adapter). Executable `cmd/gateway` tipis di atasnya untuk satu model GGUF lokal.
- T17.2: direktori worker dengan lease memakai pola `ResourceLimits` heartbeat existing; tidak mengubah identitas collective P10.
- T17.3+: routing lokal-dulu; remote hanya lewat direktori terverifikasi. Batching/scheduling menyusul setelah test kebenaran.
