# Audit T31.2 — Security/Transport Readiness: Bukti Loopback Lengkap, Verifikasi Independent-Host Terbuka

Tanggal: 2026-12-10. Scope: T31.2 di `docs/internal/planning/TASK_31.md`.
Mengikuti `TASK_31_AUDIT_T31.0.md` §2.2/§5 (G1/G2/G4) dan
`TASK_31_AUDIT_T31.1.md` (environment).

**Hasil utama yang jujur: belum ada verifikasi independent-host pada
subtask ini**, karena Host B fisik masih belum ter-provisioning
(T31.1). Yang selesai sesi ini adalah (a) bukti loopback untuk
seluruh perilaku keamanan T31.2 termasuk dua celah yang sebelumnya
belum teruji — expiry sertifikat dan rotasi/penggantian trust —
(b) langkah negatif otorisasi pada harness gateway opt-in yang
ter-rehearsal penuh di loopback, dan (c) definisi runbook
independent-host di §6. Tidak ada butir T31.2 yang dicentang.

## 1. Mutual authentication dan peer identity

| Lapisan | Mekanisme existing | Evidence loopback (sesi ini PASS kecuali dinyatakan lain) |
|---|---|---|
| `distributed.TCPTransport` | `LoadTLSConfigFromFiles`: `TLSPolicyRequired` + `RequireAndVerifyClientCert`, min TLS 1.2; mode aman menolak plaintext/TLS-optional/one-way/tanpa-authenticator/noop-authenticator/versi lama (`validateTransportSecurity`, `TestTCPTransportRequiresSecureConfig`) | `TestTCPTransportMutualTLSIntegration`, `TestTCPTransportMutualTLSRejectsAnonymousClient`, `TestMultiProcessDDPWeightedTLS` |
| Autentikasi peer | `authenticateInbound` menyelesaikan handshake TLS **dan** `Authenticator.AuthenticatePeer` sebelum pesan apa pun dibaca; jalur keluar juga memanggil `AuthenticatePeer` | Suite transport di atas; kegagalan handshake menutup koneksi sebelum `readLoop` |
| Gateway worker | `ClientTLSConfig`/`ServerTLSConfig` (min TLS 1.2, CA klien → mTLS wajib-sertifikat); token bearer worker; direktori memakai `StaticTokenAuthenticator` atau adaptor `DistributedPeerAuthenticator` | `TestTLSMagicConfigAndMTLSHandshake`, `TestMultiprocessMTLSWorkerProcess`, `TestHTTPWorkerExecutorRoundTrip` |
| Fleet control-plane | Handler tidak mengakhiri TLS sendiri; aplikasi memasang di belakang TLS, otorisasi per-rute `fleet:*` di atas `credential.Manager` | `TestQualificationMTLSClientCertRequired` |

**Temuan desain yang harus dinyatakan pada run kualifikasi
(F-T31.2-1):** `TCPTransport.authenticateInbound` mengabaikan nilai
`WorkerID` yang dikembalikan `AuthenticatePeer` (hanya error-nya yang
dipakai), dan `readLoop` tidak memeriksa `msg.WorkerID` terhadap
identitas koneksi. Satu-satunya implementasi `Authenticator` non-test
yang dikapalkan adalah `NoopAuthenticator` (lokal); pemanggil
produksi wajib memasok authenticator sendiri. Akibatnya, jaminan
identitas peer pada lapisan transport hari ini adalah **kepemilikan
sertifikat yang ditandatangani CA tepercaya + buku alamat peer yang
dikonfigurasi pemanggil**, bukan pengikatan sertifikat-ke-`WorkerID`
per koneksi. Pada topologi kualifikasi T31.0 (CA privat khusus,
dua host, sertifikat per host) model trust ini dinyatakan eksplisit
di evidence record; perbaikan pengikatan per-pesan adalah perubahan
kontrak authenticator yang berada di luar scope kualifikasi dan
memerlukan keputusan desain tersendiri — tidak dilakukan diam-diam
di subtask ini.

## 2. Validasi, expiry, rotasi, dan revokasi sertifikat

| Perilaku | Evidence |
|---|---|
| Konfigurasi tidak aman ditolak (plaintext pada mode aman, TLS optional/one-way, `InsecureSkipVerify`, cert tanpa pasangan key, versi di bawah TLS 1.2) | `TestTCPTransportRequiresSecureConfig`, `TestTLSConfigBuildSetsClientCAsAndValidatesPair`, `TestExtractCertificateInfoAndVerifyChain` |
| **Baru:** leaf kedaluwarsa ditolak dua arah — sebagai sertifikat klien oleh server mTLS, dan sebagai sertifikat server oleh klien pemverifikasi CA | `TestTCPTransportMTLSExpiredCertificatesRejected` (sesi ini PASS; helper `writeMutualTLSCertsValidity` di `tcp_tls_test.go`) |
| **Baru:** rotasi penuh (CA + leaf baru, restart kedua sisi) memulihkan layanan; klien bertanda CA lama ditolak setelah trust bundle diganti, dua arah | `TestTCPTransportMTLSRotationAndTrustReplacement` (sesi ini PASS) |
| Revokasi lapisan transport | Tidak ada CRL/OCSP di `TLSConfig` (dikonfirmasi grep atas `src/distributed`). Mekanisme yang berlaku dan diuji adalah penggantian trust bundle + restart (test rotasi di atas) ditambah sertifikat umur-pendek operasional |
| Revokasi/rotasi kredensial aplikasi (di atas transport) | `src/credential`: `TestWrongExpiredRevokedCredentialsRejected`, `TestRevokeBlocksCurrentAndPreviousSecrets`, `TestRotationOverlapWindow`; fleet: `TestRotateWorkerCredentialRejectsOldSecret`, `TestRevokeEnrollmentAndReenrollAfterRevoke`, `TestExpiredWorkerCredentialAllowsReenroll`, `TestControlRotatedOutTokenRejected` (suite fleet PASS sesi ini untuk subset terkait) |
| Pemindaian expiry sebelum run | **Baru:** `multihost-env-check.ps1`/`.sh` kini memindai berkas sertifikat di `-CertDir/--cert-dir` (nama + `NotAfter` saja; private key dilewati; kedaluwarsa = FAIL). Terverifikasi sesi ini terhadap direktori sertifikat uji di TEMP pada kedua script |

Klaim yang boleh ditulis evidence T31.2 nanti dibatasi persis:
"sertifikat kedaluwarsa dari CA kualifikasi ditolak dua arah;
rotasi CA+leaf dan penggantian trust bundle memulihkan/memutus
sesuai harapan; tidak ada CRL/OCSP".

## 3. Otorisasi worker (registrasi, kontrol, eksekusi task)

| Jalur | Evidence loopback existing | Tambahan sesi ini |
|---|---|---|
| Gateway directory: registrasi/heartbeat/ready dengan token kosong/salah/worker-lain ditolak, tidak ada yang tersimpan | `TestWorkerUnauthorizedInjectionPaths`, `TestDirectoryRejectsUnverifiableAndUnauthenticated` | Langkah negatif baru di akhir `TestMultihostWorkerOptIn`: registrasi salah kredensial ditolak; token valid tetapi `WorkerID` descriptor lain ditolak (binding identitas); chat lewat executor bertoken salah gagal bounded di worker handler. Aktif hanya bila `GOTORCH_GATEWAY_WORKER_TOKEN` terisi; tanpa token harness mencetak PERINGATAN dan melewati langkah ini |
| Worker handler terautentikasi token membalas 401 → executor memetakan error bounded | `TestHTTPWorkerExecutorRoundTrip` (token salah case), `TestHTTPWorkerExecutorCorruptAndTruncated` | Rehearsal loopback penuh sesi ini: proses anak worker test dengan token dari env `GOTORCH_GATEWAY_MP_WORKER_TOKEN` (test-only), harness opt-in dengan `GOTORCH_GATEWAY_ALLOW_LOOPBACK=1` — **PASS termasuk ketiga langkah negatif**. Ini rehearsal loopback terlabel jelas, bukan bukti kualifikasi |
| Fleet enroll/control: binding instance/tenant/trust-domain, action per rute, retire dua-kunci, secret hasil rotasi ditolak | `TestEnrollRejectsUnauthorizedAndUnpermitted`, `TestControlHealthAndAuthGates`, `TestControlRotatedOutTokenRejected`, `TestQualificationRevocationAndOversizeBody` | Tidak diubah; run independent-host mengikuti runbook §6 |
| Distributed: koneksi tanpa autentikasi tidak pernah mencapai `readLoop` | §1 | — |

Catatan operasional dari rehearsal: env mode anak
(`GOTORCH_GATEWAY_MP_WORKER=1`) tidak boleh ikut ter-set pada shell
yang menjalankan harness — proses harness akan masuk mode server
anak (TestMain) dan menggantung. Pada run nyata hal ini tidak
berlaku (worker adalah `cmd/gateway -worker` di host lain), tetapi
dicatat agar rehearsal lokal ke depan tidak mengulanginya.

## 4. Deadline, cancellation, payload berbatas, replay/idempotency, retry budget

Seluruhnya terverifikasi ulang sesi ini pada loopback/unit:

| Perilaku | Test (PASS sesi ini) |
|---|---|
| Payload dan koneksi masuk berbatas; urutan collective/sekuens terbatas; decode pesan menolak lampau batas | `TestTCPTransportBoundsInboundConnections`, `TestCollectiveSequenceIsBounded`, `TestMessageUnmarshalBinaryBoundary` |
| Timeout collective parsial dan drop-injection | `TestPartialCollectiveTimesOut`, `TestNetworkCollectiveFaultInjectionDropCausesTimeout` |
| Duplikat pesan dibuang (dedupe intake, at-least-once jujur) | `TestNetworkDuplicateMessageDropped`, `TestMessageDedupe` |
| Retry budget habis/terbatas, bukan tak hingga | `TestRetryBudgetExhaustion`, `TestRetryExecutorExhaustsBudget` (di suite distributed penuh sesi T31.1) |
| Idempotency store dan dedupe operasi | `TestIdempotencyStore` |
| Gateway: antrean penuh 429 berbatas, deadline antrean, cancel/deadline stream melepaskan worker, kebijakan retry/idempotency per operasi | `TestRouterNoEligibleQueueFullAndStats`, `TestRouterQueuedDeadlineExpires`, `TestStreamCancellationAndDeadlineReleaseWorker`, `TestRouterRetryPolicies`, `TestRouterIdempotentRetryAfterCallerCancel` |
| Fleet: ledger operasi berbatas + idempotency + recovery budget, body >1MiB ditolak | `TestOperationLedgerBoundedEviction`, `TestBeginRecoveryBudgetIdempotencyAndCompletion`, `TestQualificationRevocationAndOversizeBody` |

Batas klaim: angka timeout dan perilaku saat latensi/partisi nyata
hanya terbukti pada run independent-host (T31.4/T31.6); evidence
loopback di atas membuktikan kontrak dan batasnya, bukan
karakteristik jaringan fisik.

## 5. Secret dan payload pada log/error

- Gateway: `TestServerClientAuthScopesTenantACLQuotaAndAudit`
  membuktikan event audit hasil encode tidak mengandung prompt
  (`SECRET-PROMPT-X`) maupun secret klien; bentuk error HTTP
  memakai pesan generik per kontrak T17.0 (`TestChatValidationErrors`,
  `gateway_test.go` memeriksa prompt/backend tidak bocor ke body).
- Fleet/credential: audit enrollment dan diagnostics memakai hitungan
  aman; secret hasil enroll hanya diterbitkan sekali ke pemanggil
  berwenang, tidak ke log (suite enrollment/control di §3).
- Harness dan skrip yang disentuh subtask ini: `multihost-env-check`
  hanya mencetak nama variabel dan status terisi; harness gateway
  mencetak peringatan tanpa nilai token/env; rehearsal sesi ini
  memakai token GUID sekali pakai yang hanya hidup di env proses
  dan tidak muncul pada output.
- Residual yang dinyatakan: log handshake TLS dari `net/http`
  (stderr server) memuat alamat remote saja, teramati pada output
  test mTLS existing — tidak ada material rahasia.

## 6. Runbook verifikasi independent-host (disiapkan untuk T31.2 saat Host B tersedia)

1. Terbitkan di direktori sertifikat luar-repo: CA kualifikasi,
   sertifikat per host (EKU server+client, SAN IP+hostname), dan
   sertifikat "orang asing" dari CA kedua untuk uji penolakan;
   satu leaf kedaluwarsa untuk uji expiry. Jalankan env-check
   (kini dengan pindai expiry) di kedua host.
2. Collective: config per rank dengan TLS terisi (T31.1) → AllReduce
   multi-step PASS; ganti sertifikat klien satu rank dengan
   sertifikat asing → Send/RPC harus gagal (handshake), bukan
   sukses; pasang leaf kedaluwarsa → kegagalan yang sama dua arah;
   rotasi: terbitkan CA+leaf baru, restart kedua rank dengan bundle
   baru → PASS lagi, klien lama ditolak.
3. Gateway: worker `cmd/gateway -worker` dengan TLS+mTLS+token di
   Host B; harness opt-in dengan env TLS/token/revisi dari T31.1 —
   langkah positif dan negatif §3 berjalan otomatis sebagai satu
   run; matikan proses worker → request berikut gagal bounded →
   nyalakan lagi → pulih.
4. Fleet: enroll worker Host B, cabut (revoke) kredensialnya →
   autentikasi worker berikutnya ditolak 401; enroll ulang dengan
   bootstrap baru → pulih. Rotasi token operator: secret lama
   ditolak, yang baru diterima.
5. Catat per langkah: waktu (UTC), host, arah kegagalan yang
   diharapkan, dan pesan error teredaksi. Token dan material kunci
   tidak masuk log yang dipertahankan.

## 7. Status per butir T31.2

| Butir | Kesiapan loopback | Yang tetap menunggu independent-host |
|---|---|---|
| Mutual authentication & peer identity | Mekanisme + suite PASS; temuan F-T31.2-1 dinyatakan | PASS/FAIL persis dengan sertifikat per-host di jaringan fisik; model trust CA-possession dinyatakan di evidence |
| Certificate validation/expiry/rotation/revocation/trust | Validasi, expiry dua arah, rotasi+trust-replacement **baru teruji**; pindai expiry env-check baru; revokasi kredensial aplikasi teruji | Skenario §6 langkah 2 dengan material sertifikat kualifikasi nyata |
| Authorization worker registration/control/task | Gateway+fleet suite PASS; negatif harness baru ter-rehearsal loopback | Negatif terhadap `cmd/gateway -worker`/controller nyata di Host B |
| Deadlines/cancellation/bounded payloads/replay/idempotency/retry budgets | Suite PASS sesi ini (§4) | Perilaku di bawah latensi/partisi fisik (bersama T31.4) |
| Secrets not in logs/errors | Audit/error gateway teruji; harness/skrip baru tidak mencetak secret | Inspeksi log run nyata per §6 langkah 5 |

Karena setiap butir TASK_31 berbunyi verifikasi pada independent
hosts, **kelima butir tetap `[ ]`**; subtask ini menutup kesiapan
loopback dan definisi run-nya.

## 8. Verifikasi sesi ini

```text
go test ./src/distributed/ -run 'TestTCPTransportMTLSExpiredCertificatesRejected|TestTCPTransportMTLSRotationAndTrustReplacement|TestTCPTransportMutualTLSIntegration|TestTCPTransportMutualTLSRejectsAnonymousClient' -count=1 -v
# PASS semua (termasuk dua test baru).

go test ./src/gateway/ -run 'TestMultiprocessGatewayAndWorker|TestMultiprocessMTLSWorkerProcess|TestMultihostLoopbackGuardHelper|TestMultihostWorkerOptIn' -count=1 -v
# PASS; opt-in SKIP tanpa env.
# Rehearsal loopback terlabel: harness opt-in melawan proses anak
# worker test bertoken (ALLOW_LOOPBACK=1, revisi rev-1) PASS penuh
# termasuk langkah negatif; exit harness 0.

go test ./src/distributed/ -run '<subset batas/timeout/dedupe/retry/idempotency §4>' -count=1 -v
# PASS. go test ./src/gateway/ -run '<subset §4>' -count=1   # PASS
# go test ./src/fleet/ -run '<subset §3/§4>' -count=1        # PASS
# go vet ./src/distributed/ ./src/gateway/                   # bersih
```

Tidak dijalankan: suite penuh ketiga paket pada subtask ini
(subset terkait saja; suite penuh hijau pada T31.1 dengan perubahan
harness yang sama kecuali test TLS baru dan langkah negatif opt-in),
`go test -race` (wewenang CI Linux), dan seluruh verifikasi
independent-host (menunggu T31.1 provisioning).

## 9. Batas klaim

Readiness loopback T31.2 selesai; verifikasi independent-host T31.2
belum dimulai dan tidak ada gate yang berubah status. Klaim
keamanan multi-host apa pun sebelum §6 dijalankan dilarang oleh
guardrail TASK_31/TASK_25.
