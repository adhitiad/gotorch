# Catatan Implementasi T23.6 — Control-Plane API & Operator Tooling

Tanggal: 2026-12-09. Kanonik: TASK_23.md T23.6 / TASK.md P27-007.
Audit sebelumnya: `TASK_23_AUDIT_T23.0.md` s.d. `TASK_23_AUDIT_T23.4_T23.5.md`.

## 1. Yang dibangun

- HTTP control-plane API (`control.go`, `control_workers.go`,
  `control_deploy.go`): mux `/fleet/v1` pada handler yang dikembalikan
  `ControlPlane.Handler()`. Listener dan terminasi TLS adalah milik
  aplikasi pemanggil (handler tidak membuka socket).
- Autentikasi per rute: bearer credential via `credential.Manager`
  (TASK_22), secret hasil rotasi ditolak, lalu action operator wajib
  (`fleet:inspect|configure|enroll|deploy|rollback|drain|retire|
  requalify`, daftar di `fleet` package constants). 401 vs 403
  dibedakan tanpa membocorkan penyebab autentikasi.
- Rute: healthz publik minimal; diagnostics (hitungan tanpa isi
  sensitif); desired get/put (fencing store); workers list/get
  (enrollment + karantina + drain); enroll (secret worker sekali,
  replay tanpa secret); drain + drain-progress; release; retire
  (wajib drain bersih + action fleet:revoke terpisah, mencabut
  enrollment lewat token operator yang disajikan); requalify;
  deployments apply/status/history/rollback; rollout status;
  quarantine list. Badan dibatasi 1 MiB, field JSON tak dikenal
  ditolak — setiap operasi adalah panggilan typed ke layanan fleet
  yang sudah ada; tidak ada operasi shell/eksekusi remote.
- Pemetaan error layanan→HTTP terpusat (`writeServiceError`):
  konflik state 409, tak ditemukan 404, preflight 422, signature 403,
  budget habis 429, denials terpetakan 403, sisanya 500 generik
  tanpa detail internal.
- CLI `cmd/fleetctl` (`main.go`, `client.go`): dispatch per perintah
  ke API yang sama; token hanya dari environment (`-token-env`),
  plaintext non-loopback ditolak tanpa `-allow-plaintext` (pola sama
  dengan `cmd/gateway`); file input dibatasi 1 MiB; exit code
  0/1/2. Test CLI menjalankan server httptest nyata dengan
  ControlPlane komposisi penuh.

## 2. Keputusan dan alasan

- **Handler di paket fleet, server di aplikasi.** Paket ini sudah
  memiliki semua layanan; handler adalah komposisi tipis di atasnya.
  Aplikasi tetap pemilik listener, TLS/mTLS, dan pemasangan di
  proses serving — pemisahan control/data plane terjaga secara
  mekanis: mux ini tidak memiliki rute inference apa pun.
- **Action credential, bukan sesi baru.** Operator credential adalah
  credential scoped TASK_22 biasa dengan action fleet:*; tidak ada
  store sesi/token kedua. Rotasi/revoked/expired mewarisi semantik
  provider yang sudah teruji, termasuk penolakan secret lama.
- **Retire dua kunci.** Retire mensyaratkan (a) drain bersih di
  koordinator dan (b) action fleet:retire di rute serta fleet:revoke
  di credential presentasi — retire tidak dapat dipicu dari drain
  yang belum selesai maupun oleh credential biasa.
- **CLI tipis di atas API yang sama.** `cmd/fleetctl` tidak
  mengimpor logika bisnis; ia memetakan perintah ke satu panggilan
  HTTP. Perilaku CLI dan API teruji bersama lewat httptest.
- **Standalone lokal & adapter eksternal.** Tanpa handler/CLI,
  layanan fleet dapat dipanggil in-process dan serving inference
  tidak bergantung controller mana pun. Scheduler eksternal adalah
  adapter opsional di sekeliling interface layanan yang ada
  (DesiredStore, ManifestSource, PlacementPolicy); tidak ada
  dependensi inti pada orchestrator mana pun.

## 3. Batas klaim T23.6

Terbukti: operator dapat inspect/enroll/configure/deploy/drain/
release/retire/rollback/requalify lewat API terautentikasi dan CLI
tanpa shell ke host remote dan tanpa platform hosted; semua percobaan
gagal tertutup terpetakan dan teruji; control plane terpisah dari
rute data-plane. Belum terbukti: deployment jaringan nyata dengan
TLS termination oleh aplikasi (handler sengaja tidak membuka
listener), wiring router gateway ke verdict fleet, dan persistensi
lintas-restart — masing-masing milik lapisan aplikasi/T23.7.
