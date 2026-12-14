# Panduan observability

> Status: `Implemented` · Impor: `github.com/adhitiad/gotorch/src/observability` · Bahasa: Bahasa Indonesia

## Ringkasan

Identifier korelasi yang stabil, event lifecycle bebas payload, kategori
error yang stabil, dan propagasi trace context W3C untuk telemetry
runtime. Paket ini hanya mendefinisikan dan memvalidasi kontrak; paket ini
tidak membuka koneksi jaringan, tidak membaca environment, dan tidak
memasang sink global.

## Penggunaan

```bash
go doc github.com/adhitiad/gotorch/src/observability
go test ./src/observability -count=1
```

## Kontrak

`Correlation` membawa identifier opsional yang terbatas — korelasi,
request, sesi, tenant, model dan revisi model, workflow run, distributed
run, dan worker — dengan batas dan produsen terpercaya seperti
didokumentasikan di [Operability](../../guides/OPERABILITY.md). Field
kosong berarti dimensi tersebut tidak berlaku; korelasi yang sepenuhnya
kosong adalah operasi lokal yang valid.

`Event` tidak memiliki field teks bebas, sehingga prompt, dokumen,
payload tool, secret, dan teks error mentah tidak dapat dibawanya. Tahap
adalah himpunan tertutup (`model.resolve`, `model.load`, `tokenize`,
`prefill`, `decode`, `retrieval`, `tool.execute`, `gateway.route`,
`worker.rpc`, `workflow.node`) dengan nilai lifecycle `start`, `finish`,
`error`, `cancelled`, `paused`, `skipped`.

`Classify` memetakan error ke kategori stabil dengan `errors.Is` atas
sentinel inti; error tak terklasifikasi menjadi `internal`, dan teks error
tidak pernah diparsing. Sentinel khas paket dipetakan ke himpunan
kategori tertutup yang sama oleh paket pemiliknya.

Propagasi hanya memakai `X-Correlation-Id`, `X-Request-Id`, dan
`traceparent` W3C (versi 00). Identitas tenant dan worker tidak pernah
diterima dari header klien. `tracestate` tidak diteruskan.

`Registry` adalah collector in-process opsional untuk counter, gauge,
dan histogram bertipe. `RegisterDefaults` memasang katalog standar untuk
load, antrean, prefill/decode, cache, memori, retrieval, tool, gateway,
worker RPC, dan workflow. Jumlah series terbatas secara default (1024),
nilai label wajib termasuk himpunan tertutup yang terdaftar, dan export
bersifat opsional: exporter nil atau registry nil adalah no-op, dan
`PrometheusExporter` hanya menulis ke `io.Writer` milik aplikasi.

`Tracer` merekam span bebas payload ke `SpanRecorder` yang dipasang
pemanggil (`MemoryRecorder` untuk inspeksi lokal berbatas). Span terpasang
pada resolve/route gateway, client dan server worker RPC, muat model,
tokenisasi, panggilan forward prefill/decode, retrieval, dan eksekusi
tool; tracer nil tidak memulai span. Record membawa waktu tahap, hasil,
kategori error stabil, dan deadline konteks — tidak pernah konten.

`Logger` mengubah event dan span menjadi record terstruktur teredaksi
untuk `LogSink` (`JSONSink`, `SlogSink`, atau `AsyncSink` berbatas).
Teks error hanya diklasifikasikan, tidak pernah dicatat; field sensitif
menjadi `[REDACTED]`; kegagalan dan panic sink terhitung, tidak pernah
diteruskan ke pemanggil.

`CollectHealth` membangun snapshot berbatas dengan liveness, readiness,
degraded, dan draining pada sumbu terpisah, ditambah hitungan goroutine,
file descriptor, mapping, cache, antrean, sesi, dan worker.
`CaptureProfile` menulis profil CPU, heap, atau goroutine yang opt-in
dalam batas eksplisit.

`CollectMemoryProfile` mengkorelasikan heap, resident set, mapped
virtual bytes, ukuran virtual, KV-cache, dan workspace dengan provenans
measured/estimated/unavailable per komponen. `MemorySampler` menyimpan
sampel berbatas pada interval pilihan pemanggil, dan `SummarizeSpans`
menurunkan waktu muat, TTFT, dan latensi antar-token dari timestamp span.

`EvaluateSLOs` dan `AlertEvaluator` mengubah snapshot menjadi state SLO
dan sinyal alert pending/firing/resolved dari ambang milik deployment.
`WebhookExporter` menambah jalur push JSON opsional di samping exporter
teks Prometheus; keduanya tidak wajib.

Permukaan MCP baca-saja di `cmd/gotorch-mcp` (TASK_47) memproyeksikan
kontrak-kontrak ini untuk pemanggil terautorisasi: snapshot kesehatan dari
`CollectHealth`, ringkasan terbatas metrik yang benar-benar dicatat proses
itu, metadata run dan event audit caller-scoped, dan evaluasi hanya SLO
terdeklarasi operator. Permukaan ini tidak menambah exporter atau penyimpan
telemetri kedua; lihat [halaman usage `cmd/gotorch-mcp`](cmd-gotorch-mcp.md)
untuk alat, role, jendela, retensi, dan batas privasi yang persis.

## Verifikasi

```bash
go test ./src/observability -count=1
```

## Lihat juga

- `inspect`, `gateway`, `distributed`, `workflow`
- [Operability](../../guides/OPERABILITY.md)
- [Indeks dokumentasi publik](../../README.md)
