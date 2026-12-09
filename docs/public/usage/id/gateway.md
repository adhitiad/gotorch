# Paket `gateway`

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/gateway`

## Ringkasan

`gateway` menyediakan subset HTTP inference API terversi untuk model yang terdaftar di proses yang sama (topologi local-only, T17.1 TASK_17): `GET /healthz`, `/readyz`, `/diagnostics`, `/v1/models`, `POST /v1/chat/completions` (termasuk streaming SSE), dan `POST /v1/embeddings`, hanya dengan server HTTP standar Go. Nama endpoint mengikuti bentuk subset OpenAI; itu tidak mengklaim kompatibilitas OpenAI penuh. Registrasi worker, routing, autentikasi klien/worker dengan scopes dan kuota tenant, helper TLS/mTLS, dan audit event dibahas di bawah; operasi multi-host tetap bukti opt-in (lihat runbook), bukan klaim yang dikapalkan.

## Pemakaian

```go
backend := gateway.FuncChatBackend{
	GenerateFn: func(_ context.Context, _ string, _ int) (string, gateway.Usage, error) {
		return "hello from gateway", gateway.Usage{PromptTokens: 2, CompletionTokens: 3}, nil
	},
}
srv, err := gateway.NewServer([]gateway.Model{{ID: "demo", Chat: backend}}, gateway.Config{})
ts := httptest.NewServer(srv.Handler())
```

Untuk model lokal nyata, jalankan `go run ./cmd/gateway -path=model.gguf` (lihat halaman `cmd-gateway`), atau adaptasi `inference.TextGenerator` / `inference.GGUFGenerator` / `rag.Embedder` lewat adapter backend yang dikapalkan.

## Kontrak

- Chat dan embeddings adalah kapabilitas berbeda di metadata model; meminta operasi yang tidak didukung model gagal sebelum backend dipanggil.
- Assembly prompt deterministik: baris `role: content` digabung newline, ditutup cue `assistant:` kecuali pesan terakhir dari assistant. Hanya pesan string system/user/assistant yang termasuk subset; content tool/function ditolak.
- Parameter sampling (`temperature`, `top_p`, penalty, `seed`, `stop`, `user`) divalidasi tipenya lalu diabaikan: sampling adalah konfigurasi konstruksi backend. `n` selain 1 dan field JSON tak dikenal ditolak.
- Limit eksplisit dan terbatas: byte body, jumlah pesan, byte prompt hasil assembly, cap dan default `max_tokens`, jumlah/byte input embedding, byte respons hasil, dan durasi per-request opsional. Limit token backend tetap ditegakkan di dalam backend.
- Setiap respons membawa `X-Request-Id` (dari klien bila valid, selain itu dari server). Error memakai satu bentuk JSON terstruktur dengan pesan generik statis: prompt, teks error backend, dan rahasia tidak pernah dikembalikan.
- Streaming memakai Server-Sent Events: satu chunk per delta backend, chunk final dengan `finish_reason`, lalu `data: [DONE]`. Kegagalan backend setelah stream mulai dikirim sebagai event `error` tanpa `[DONE]`; disconnect klien membatalkan context backend. Satu request HTTP tepat satu generation: tanpa retry otomatis.
- Bila `Config.AuthToken` diisi, semua endpoint kecuali `/healthz` mewajibkan `Authorization: Bearer <token>` (perbandingan waktu-konstan). Ini gerbang token tunggal transisi, bukan auth berscope pekerjaan berikutnya.
- Catatan adapter GGUF: `max_tokens` per-request tidak dapat diteruskan ke `inference.GGUFGenerator` yang cap generasinya tetap sejak konstruksi; cap generator itulah yang efektif dan tidak pernah dilampaui.

- Direktori worker (`Directory`): worker mendaftarkan `CapabilityDescriptor` berversi (revisi model, arsitektur, tokenizer, kuantisasi, operator, batas konteks, platform, byte memori, konkurensi maksimum, task). Registrasi mewajibkan autentikasi worker berhasil (bila authenticator dikonfigurasi) dan persetujuan `Verifier` aplikasi yang wajib ada; descriptor yang ditolak tidak pernah disimpan. Lease heartbeat (default 15 detik) menjaga registrasi tetap segar; lease kedaluwarsa ditolak dan disapu. Kesiapan model adalah gerbang terpisah dari liveness proses: registrasi mulai di `loading`, dan hanya `MarkReady` (yang menjalankan ulang verifier) yang membuat worker eligible. `Directory.Eligible` mengembalikan hanya descriptor ready dengan lease segar yang cocok dengan query (model, task, konteks, memori, platform, operator wajib), terurut deterministik; routing request ke worker adalah subtask berikutnya.

- Routing dan penjadwalan (`Router`, opsional lewat `Config.Router` atau `Server.SetRouter`): kebijakan `local_first` (default), `local_only`, `workers_only`, dan `least_loaded`. Dispatch mencocokkan model/task lewat direktori worker plus backend lokal, dengan menghormati kuantisasi, platform, konteks, operator wajib, dan kecocokan memori, lalu memilih kandidat paling ringan bebannya. Job yang menunggu slot berada di antrean fair terbatas (round-robin per kunci, cap total dan per kunci; overflow ditolak segera dan muncul sebagai 429) dan menghormati deadline context selama antre. Reservasi menghitung slot konkurensi dan estimasi byte per worker. Retry/failover: embeddings dapat di-retry; generation chat hanya retry dengan `Idempotency-Key` dan tidak pernah setelah delta stream pertama. Kunci non-stream duplikat bergabung ke satu eksekusi yang sama atau mengembalikan hasil cache-nya (retensi terbatas); kunci stream single-use dan pemakaian ulang ditolak (409). `Router.Stop` membatalkan pekerjaan antre dan membatasi penyelesaian yang berjalan dengan context-nya. `EmbedBatcher` mengkoalesensi embed satu-input konkuren per backend (flush dipicu ukuran atau jendela). Batching generation dan penjadwalan prefill/decode tidak diklaim: kontrak backend belum mengekspos pemisahan itu.

- Relay streaming dan afinita sesi: delta worker melewati pipe berbatas (item dan byte dapat dikonfigurasi; default 16 dan 256 KiB) menuju penulis SSE, sehingga klien lambat memblokir produser dengan backpressure alih-alih buffer tak terbatas. Disconnect klien, deadline, atau error penulis membatalkan pipe dan context executor serta melepas slot dan reservasi worker. `X-Session-Id` (HTTP) / `RouteRequest.SessionID` memberi afinita routing ke worker sukses terakhir selama tetap eligible; executor menerima ID sesi untuk state sesi/KV sisi worker (backend lokal stateless mengabaikannya). Worker hilang tidak pernah memigrasi state KV: sesi di-routing ulang dan mulai dari transkrip request. Restart stream setelah delta pertama hanya dengan izin eksplisit (`X-Gateway-Allow-Restart: true` / `AllowStreamRestart`).

## Keamanan

- Autentikasi klien berbasis scope: `StaticClientAuthenticator` memverifikasi API key ter-hash (waktu-konstan), mendukung jendela overlap rotasi key dan kedaluwarsa, serta mengikat tiap key ke tenant dan scopes (`models:read`, `chat:create`, `embeddings:create`, `diagnostics:read`). Endpoint menegakkan scope-nya; tanpa scope berarti 403. Token tunggal legacy `AuthToken` tetap sebagai jalan pintas lokal dengan semua scopes. `/healthz` selalu tanpa auth.
- Autentikasi worker: direktori mengautentikasi setiap aksi registrasi, heartbeat, readiness, drain, dan deregister bila authenticator dikonfigurasi, dan identitas terautentikasi wajib cocok dengan WorkerID descriptor. Verifikasi kapabilitas tetap wajib dan terpisah dari autentikasi.
- Isolasi tenant: kuota per tenant (token bucket + maks konkurensi) mengembalikan 429 dengan `Retry-After`; `TenantModels` membatasi model yang dapat dilihat/dipanggil tenant. Identitas tenant terautentikasi juga menjadi kunci antrean router, sehingga satu tenant tidak dapat membuat antrean fair tenant lain kelaparan.
- Audit event (`AuditSink`) hanya membawa waktu, request ID, tenant/key atau worker ID, aksi, model, outcome. Tipe event tidak memiliki field payload, sehingga prompt/dokumen/token/output/rahasia tidak dapat tercatat melaluinya.
- TLS: `ServerTLSConfig`/`ClientTLSConfig` membangun config TLS 1.2+; CA klien yang diberikan mewajibkan sertifikat klien terverifikasi (mTLS). `cmd/gateway` menolak HTTP plaintext di alamat non-loopback kecuali `-allow-plaintext` diberikan eksplisit.
- Model ancaman ringkas: klien tidak tepercaya — semua body terbatas dan tervalidasi skema, pesan error statis. Worker tidak tepercaya sampai terautentikasi. Injeksi prompt adalah urusan lapisan model: gateway tidak pernah mencatat isi prompt. Gateway sendiri tidak men-dial koneksi keluar; executor aplikasi yang memanggil keluar wajib allowlist tujuan.

## Runbook operasional

- Startup: bangun satu `Server` (plus `Router` opsional); periksa `/readyz` dan `/diagnostics` sebelum melayani traffic.
- Metrik: `/diagnostics` mengekspos counter request, limit, state/lease worker, dan — dengan router — agregat per worker: konkurensi aktif/puncak, byte reservasi vs deklarasi memori, selesai/gagal, token dan token/detik, rata-rata eksekusi, token pertama (TTFT), dan waktu tunggu antrean, plus hitungan pick lokal/worker/afinita.
- Shutdown graceful: hentikan traffic di load balancer, panggil `Server.Shutdown` (drain HTTP lalu `Router.Stop`). Worker drain lewat `BeginDrain`: tanpa dispatch baru, job berjalan selesai.
- Worker hilang: terdeteksi lewat lease kedaluwarsa (default 15 detik); job berjalan gagal sebagai upstream error dan failover hanya sesuai aturan retry. Worker pengganti registrasi ulang, verifikasi ulang, mark ready, dan otomatis eligible lagi.
- Multi-host (opt-in, tidak diklaim dari test loopback): jalankan `go run ./cmd/gateway -worker -path=model.gguf` di host worker (dengan flag TLS/mTLS), arahkan `HTTPWorkerExecutor` gateway padanya, dan jalankan `TestMultihostWorkerOptIn` dengan `GOTORCH_GATEWAY_WORKER_URL` terisi. Wrapper `.github/scripts/gateway-multihost-verify.ps1`/`.sh` menjalankan harness itu persis. Bukti multi-proses loopback ada (termasuk mTLS antar-proses), dan kini juga bukti lintas-OS antara proses worker host Windows dan router di guest WSL2 (chat, stream, dan embeddings lulus; membunuh worker host membuat harness guest gagal connection refused, dan worker yang dinyalakan ulang memulihkannya). Guest WSL2 adalah lingkungan OS/kernel terpisah pada mesin fisik yang sama lewat jaringan loopback mirrored, jadi itu lebih kuat dari loopback satu-OS tetapi tetap bukan bukti mesin fisik terpisah, yang belum terverifikasi dan tidak boleh diklaim dari hasil ini.

## Batasan

- Router mengirim request ke worker terdaftar lewat adapter `WorkerExecutor` aplikasi; paket ini tidak mengapalkan protokol kabel worker atau transport multi-proses (subtask berikutnya yang menanganinya), dan jalur cepat lokal lewat model statis tetap tersedia tanpa worker apa pun.
- `ListenAndServe` tidak mengonfigurasi terminasi TLS; terminasi TLS di aplikasi yang mengembed, atau tetap di bind loopback default.
- Hitungan token usage persis yang dilaporkan backend; backend yang tidak melaporkan prompt token menghasilkan 0 (artinya tidak dilaporkan).
- Isolasi tenant, kuota per klien, dan auth TLS/mTLS worker adalah subtask gateway berikutnya; token bearer opsional tunggal bukan penggantinya.

## Lihat juga

- [Paket `inference`](inference.md)
- [Paket `rag`](rag.md)
- [Executable `cmd-gateway`](cmd-gateway.md)
