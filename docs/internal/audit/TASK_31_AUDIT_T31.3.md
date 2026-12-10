# Audit T31.3 — Gateway Cross-Host Readiness: Routing/Capability, Streaming/Cancel, Batas Inference-Only

Tanggal: 2026-12-10. Scope: T31.3 di `docs/internal/planning/TASK_31.md`.
Mengikuti `TASK_31_AUDIT_T31.0.md` §2.5/§4, `TASK_31_AUDIT_T31.1.md`
§3 (perintah gateway), dan `TASK_31_AUDIT_T31.2.md` §3 (langkah
negatif otorisasi).

**Hasil utama yang jujur: belum ada run gateway lintas-host.**
Butir T31.3 menuntut request dari satu host ke worker di host lain;
Host B fisik belum ter-provisioning (T31.1). Yang selesai sesi ini
adalah penguatan harness opt-in agar run tersebut membuktikan
cancel propagasi dan penolakan mismatch, diverifikasi lewat
rehearsal loopback terlabel, plus pemetaan bukti loopback existing
untuk backpressure/timeout/disconnect. Tidak ada butir T31.3 yang
dicentang.

**Batas inference-only (dinyatakan di depan):** gateway merutekan
request inference ke replika model dan meneruskan stream token.
Tidak ada collective, sinkronisasi gradien, state training, atau
migrasi KV antar-host pada jalur ini; afinita sesi bersifat
routing-level dan failover memulai sesi baru dari transkrip request
(T17.4). Lulusnya T31.3 pada run independent-host nanti **bukan**
bukti distributed training — itu domain T31.4 yang terpisah.

## 1. Routing, model revision, dan capability matching

Jalur existing yang akan dibuktikan pada run nyata:

1. `Directory.Register` wajib lolos `Verifier` aplikasi (pin revisi
   bertindak sebagai pemeriksaan minimal tingkat lokal;
   verifikasi digest artefak + load model penuh adalah tanggung
   jawab verifier aplikasi) dan, bila authenticator dikonfigurasi,
   identitas worker terautentikasi cocok dengan descriptor.
2. Status `loading → ready` adalah gerbang terpisah dari liveness;
   `MarkReady` menjalankan ulang verifier. Lease heartbeat segar
   adalah syarat ketiga.
3. `Router` memilih hanya dari `Directory.Eligible`: model, task,
   batas konteks, kuantisasi, operator wajib, platform (bila
   request menyebutnya), dan reservasi memori — terurut deterministik
   lalu dipilih berdasarkan kebijakan routing.
4. `HTTPWorkerExecutor` meneruskan request ke handler worker
   (`cmd/gateway -worker`: `/worker/chat`, stream SSE,
   `/worker/embed`) dengan token dan client TLS/mTLS pemanggil.

Evidence loopback (PASS sesi ini): `TestDirectoryEligibilityFilteringAndOrder`,
`TestRouterMemoryAndQuantizationEligibility`, `TestPinnedRevisionVerifier`,
`TestDirectoryReadyGateSeparateFromLiveness`,
`TestRouterLocalFirstPrefersLocalAndWorkersOnlySkips`.

**Batas yang dinyatakan apa adanya:** protokol worker HTTP tidak
memiliki endpoint untuk mengambil descriptor aktif worker; pada
harness opt-in descriptor dibangun komposisi router sendiri
(identitas model kini dari env `GOTORCH_GATEWAY_WORKER_MODEL_ID` /
`_MODEL_REVISION`, platform dari `..._WORKER_PLATFORM`). Karena itu
yang dibuktikan harness adalah *matching terhadap deklarasi yang
terpin dan terverifikasi di router*, sedangkan kesamaan deklarasi
itu dengan model yang benar-benar dimuat worker di Host B adalah
tanggung jawab operator run: berkas model yang sama (SHA-256
dicatat), revision ID yang sama, dan platform Host B yang benar
harus dicatat di evidence record T31.3. Ini bukan celah matching
router — filter di langkah 3 memang menolak yang tidak cocok —
melainkan batas asal-usul deklarasi pada protokol saat ini.

## 2. Langkah harness baru sesi ini (ter-rehearsal loopback)

`TestMultihostWorkerOptIn` kini, di samping chat/stream/embeddings
dan negatif otorisasi T31.2, menjalankan:

1. **Cancel di tengah stream**: klien membatalkan context setelah
   delta pertama (`MaxTokens=64` untuk jendela waktu pada model
   nyata). Asersi: request tidak dilaporkan sukses. Request
   embeddings sesudahnya membuktikan slot/context worker bersih.
   Verifier loopback deterministik memakai mode slow khusus anak
   test (`GOTORCH_GATEWAY_MP_SLOW_STREAM=1`: jeda antar-delta yang
   menghormati cancellation di sisi backend).
2. **Model tak dikenal**: request untuk model yang tidak
   terdaftar harus gagal `ErrNoEligibleWorker` (tidak dispatch),
   dan teks error tidak mengandung token worker.
3. **Revisi salah**: bila pin env aktif, registrasi descriptor
   dengan revisi hasil modifikasi harus ditolak verifier.
4. **Platform tak cocok**: router terpisah dengan descriptor
   berplatform lain dan request yang menyebut platform lokal harus
   gagal `ErrNoEligibleWorker` tanpa dispatch.
5. **Token salah diperketat**: chat executor bertoken salah harus
   `errors.Is(ErrWorkerUnavailable)` dan teks error tidak
   mengandung token salah maupun token asli.

Rehearsal sesi ini (loopback, terlabel bukan bukti kualifikasi):
proses anak worker test dengan token env sekali pakai yang hanya
hidup di env proses, mode slow aktif, harness dengan
`GOTORCH_GATEWAY_ALLOW_LOOPBACK=1` dan revisi `rev-1` — **PASS
penuh dalam ±2 detik**, termasuk cancel yang terpropagasi dan
seluruh negatif di atas serta negatif T31.2. Deadline total harness
juga dinaikkan 15 detik → 2 menit agar model nyata di jaringan
tidak gagal hanya karena anggaran harness.

## 3. Streaming, backpressure, cancellation, timeout, disconnect

| Perilaku | Evidence tertinggi saat ini | Sesi ini |
|---|---|---|
| Stream token worker→gateway→SSE dengan terminal event dan cleanup (slot, antrean, goroutine relay) | Multi-proses loopback (`TestMultiprocessGatewayAndWorker` chat+stream lintas OS process) dan mTLS antar-proses | PASS |
| Backpressure produser saat konsumen macet (streamPipe item+byte; produsen terblokir saat buffer penuh) | In-process router dengan executor palsu terukur | `TestStreamPipeBackpressureSlowConsumer` PASS |
| Cancel/deadline/disconnect klien terpropagasi ke context executor; slot bebas sesudahnya | In-process executor palsu; **kini juga lintas HTTP** pada rehearsal §2 (client cancel → request HTTP abort → handler worker membatalkan backend) | PASS (in-process subset + rehearsal) |
| Error Emit menghentikan produser; restart stream hanya izin eksplisit | In-process | `TestStreamEmitErrorStopsProducer`, `TestStreamRestartExplicitPermissionOnly` PASS |
| Worker hilang di tengah stream: job yang sudah dispatch menyelesaikan di worker itu, job berikut tidak eligible; afinita failover tanpa migrasi KV | In-process routing | `TestWorkerLossMidStreamRunningJobCompletes` PASS |
| Disconnect/node-loss worker: request berikut 502 bounded, gateway tetap sehat, worker pengganti melayani lagi | Multi-proses loopback (proses dibunuh) | PASS (`TestMultiprocessGatewayAndWorker`) |
| Timeout antrean: job yang kedaluwarsa di antrean tidak pernah dieksekusi | In-process router | Suite routing sesi T31.2 PASS |

Yang **belum** teruji end-to-end dan dinyatakan jujur: backpressure
dengan konsumen SSE yang lambat membaca dari jaringan nyata
(mekanisme pipe terbukti di proses yang sama; efek jaringan adalah
pengukuran T31.6), timeout terhadap worker lambat nyata antar-host
(langkah manual: jeda proses worker — mis. `SIGSTOP` di Linux —
lalu request baru harus gagal `ErrWorkerUnavailable` dalam budget
waktu, lalu lanjutkan proses dan pulih; dicatat sebagai langkah
operator di §5, bukan asersi otomatis harness), dan disconnect
worker di tengah stream antar-host (manual kill pada run nyata
sesuai komentar skrip `gateway-multihost-verify`).

## 4. Error gateway: konteks tanpa secret

- `ErrNoEligibleWorker` membawa model dan task (`routing.go`) —
  konteks yang berguna untuk operator, dan kini diasertakan tidak
  mengandung token pada harness opt-in (§2 langkah 2).
- `ErrWorkerUnavailable` membungkus kegagalan transport/status
  worker tanpa kredensial (§2 langkah 5); bentuk HTTP memakai tabel
  pemetaan sentinel→status dengan pesan statis generik (T17.0),
  dibuktikan suite gateway pada sesi-sesi sebelumnya.
- Event audit tidak mengandung prompt, dokumen, output, atau secret
  (`TestServerClientAuthScopesTenantACLQuotaAndAudit`, dikutip di
  audit T31.2 §5).
- Stream error di tengah jalan menjadi event SSE `error` berkode,
  tidak diikuti `[DONE]`, tanpa isi backend mentah (kontrak T17.4).

## 5. Runbook gateway independent-host (untuk run T31.3 saat Host B tersedia)

1. Host B: siapkan berkas model + tokenizer pada path yang tercatat
   SHA-256-nya, jalankan
   `go run ./cmd/gateway -worker -path=<model.gguf> -addr=<IP-B>:18741 -tls-cert=<cert-B> -tls-key=<key-B> -client-ca=<ca>` dengan
   `GOTORCH_GATEWAY_TOKEN` terisi dari env; catat platform persis
   `linux/amd64` atau `windows/amd64`.
2. Host A: env-check lulus; set
   `GOTORCH_GATEWAY_WORKER_URL=https://<IP-B>:18741`,
   token yang sama, `..._WORKER_PLATFORM=<platform-B>`,
   `..._WORKER_MODEL_ID=<model-id-run>`,
   `..._WORKER_MODEL_REVISION=<revisi-run>`,
   `..._WORKER_TLS_CERT/_KEY/_CA` milik Host A; jalankan
   `gateway-multihost-verify.{ps1,sh}`. Harness kini otomatis
   membuktikan chat, stream, cancel-stream, embeddings, mismatch
   negatif, dan negatif otorisasi dalam satu run.
3. Manual: hentikan proses worker di Host B di tengah seri →
   jalankan ulang skrip, harus gagal bounded (bukan hang, bukan
   sukses parsial sebagai lulus); nyalakan kembali → PASS lagi.
   Catat per langkah bersama bukti T31.2 §6.
4. Opsional slow-worker: jeda proses worker (SIGSTOP/kill -STOP di
   Linux) saat request baru masuk → harus timeout bounded; lanjut
   → pulih. Konsumen lambat: baca stream SSE dengan throttle di
   sisi klien manual dan catat latensi/byte di T31.6, bila dilakukan.
5. Evidence record wajib menyatakan: alur ini **inference-only**,
   topologi dan pasangan OS persis yang diuji, digest model,
   dan batas §1 mengenai asal-usul deklarasi descriptor.

## 6. Status per butir T31.3

| Butir | Kesiapan sesi ini | Yang menunggu run nyata |
|---|---|---|
| Request antar-host dengan worker/model identity terdeklarasi | Harness + rehearsal penuh PASS loopback (chat/stream/embed) | Langkah §5.2 terhadap `cmd/gateway -worker` di Host B dengan mTLS |
| Revision & capability matching sebelum dispatch | Filter router + pin verifier teruji loopback; negatif mismatch baru di harness (§2) | Descriptor run nyata (digest/platform Host B) dicatat dan mismatch dibuktikan terhadap worker riil |
| Streaming/backpressure/cancellation/timeout/remote disconnect | Stream+cancel lintas HTTP ter-rehearsal; backpressure pipe teruji in-process; disconnect via kill teruji multi-proses | Slow-consumer/backpressure jaringan dan kill-disconnect antar-host sebagai langkah §5.3–5.4 |
| Error preserves context tanpa secret | Sentinel + asersi tanpa-token baru (§2); audit bebas-payload existing | Inspeksi error/log run nyata |
| Nyatakan inference-only, jangan simpulkan training | Dinyatakan pada header audit ini dan wajib diulang pada evidence record run | Pengulangan pada laporan penutupan T31.7 |

Kelima butir tetap `[ ]` — redaksinya menuntut eksekusi lintas-host
yang belum terjadi.

## 7. Verifikasi sesi ini

```text
go test ./src/gateway/ -run 'TestStreamPipeBackpressureSlowConsumer|TestStreamCancellationAndDeadlineReleaseWorker|TestStreamEmitErrorStopsProducer|TestStreamRestartExplicitPermissionOnly|TestWorkerLossMidStreamRunningJobCompletes|TestRouterMemoryAndQuantizationEligibility|TestDirectoryEligibilityFilteringAndOrder|TestPinnedRevisionVerifier|TestMultiprocessGatewayAndWorker|TestMultiprocessMTLSWorkerProcess' -count=1 -v
# PASS semua.
# Rehearsal loopback harness opt-in (anak worker slow+token,
# ALLOW_LOOPBACK=1, revisi rev-1): PASS ±2s termasuk cancel tengah
# stream dan seluruh negatif. Tanpa env: SKIP bersih.
# go vet ./src/gateway/ bersih.
```

Tidak dijalankan: run apa pun terhadap worker di host lain,
pengukuran backpressure jaringan (T31.6), dan `go test -race`
(wewenang CI Linux). Suite penuh `src/gateway` juga dijalankan
sesi ini dan PASS (`-count=1`), menutup regresi perubahan harness.

## 8. Batas klaim

Kesiapan T31.3 selesai pada tingkat loopback/rehearsal; kualifikasi
gateway lintas-host belum dimulai dan gate `P21-008`/`P22-005`
tidak berubah status. Inference gateway yang lulus pada run nanti
tidak membuktikan collective, DDP, checkpoint training, atau
dukungan distributed training apa pun (T31.4 terpisah).
