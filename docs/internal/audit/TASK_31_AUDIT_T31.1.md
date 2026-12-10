# Audit T31.1 — Environment Discovery, Loopback Guard, dan Kesiapan Harness Multi-Host

Tanggal: 2026-12-10. Scope: T31.1 di `docs/internal/planning/TASK_31.md`,
mengikuti definisi topologi minimum `TASK_31_AUDIT_T31.0.md` §6.
Audit ini catatan bukti; status tugas tetap di `TASK.md` dan
`TASK_31.md`.

**Hasil utama yang jujur: provisioning belum terjadi.** Sesi ini
memiliki tepat satu host terkendali. Pekerjaan T31.1 yang selesai
adalah penguatan harness/skrip agar run kualifikasi nanti
fail-closed terhadap loopback dan plaintext, dan definisi perintah
yang dapat diulang. Butir provisioning tercatat terbuka dengan
blocker eksternal yang eksplisit (§5), bukan ditandai selesai.

## 1. Discovery host sesi ini (Host A)

Inventaris terukur 2026-12-10 dari host `humas`:

| Field | Nilai |
|---|---|
| Hostname | `humas` (`HUMAS`) |
| OS/arch | Windows AMD64 |
| Go | `go1.27.4 windows/amd64` (sesuai `go.mod`) |
| IP non-loopback | `10.10.2.93/20` pada `Ethernet`; gateway `10.10.0.1` |
| Komit | `bc1edcd` (`main`); perubahan T31.0/T31.1 sesi ini belum ter-commit |
| Waktu | lokal `2026-12-10T14:56+07:00` saat env-check dijalankan |
| **Jam/NTP** | **FAIL**: `w32tm /query /status` menjawab service belum jalan (`0x80070426`) — asumsi sinkronisasi jam belum terverifikasi dan wajib diperbaiki sebelum uji sertifikat |
| Firewall | Tidak ada aturan khusus kualifikasi yang ditambah sesi ini; jaringan yang teramati adalah LAN bersama `/20` dengan banyak host tetangga (`arp -a`) |

Tetangga LAN tersebut **tidak** dipakai sebagai Host B: tidak ada
yang diketahui ter-provisioning, terotorisasi, atau dapat
diadministrasi untuk kualifikasi, dan LAN bersama bukan VLAN privat
terkendali menurut topologi minimum T31.0 §6. Mengambil alih host
tak dikenal di LAN bersama tidak akan menjadi evidence yang sah dan
bukan tindakan yang berhak dilakukan dari sesi ini.

Hasil `multihost-env-check.ps1` pada discovery ini adalah
**FAIL yang diharapkan** (exit 1): Windows Time mati, endpoint host
kedua belum diberi, dan direktori sertifikat belum ada. Script
bekerja sebagaimana dimaksud: ia menolak menyatakan environment
siap.

## 2. Yang diubah sesi ini (test/skrip saja, tanpa perubahan API produksi)

| File | Perubahan |
|---|---|
| `src/distributed/multimachine_test.go` | `mmConfig` kini mendukung `tls_cert/tls_key/tls_ca` (semua-atau-tidak-sama-sekali, memakai `LoadTLSConfigFromFiles` + authenticator eksplisit yang sama seperti pola `newMPTransport`); plaintext hanya lewat `allow_insecure` eksplisit yang dicatat sebagai rehearsal bukan bukti; alamat loopback pada listen/peer ditolak kecuali `allow_loopback` eksplisit, termasuk pemeriksaan runtime nama peer yang ter-resolve ke loopback. `TestMultiMachineConfigValidation` diperluas (kasus TLS wajib, parsial, campuran, loopback, rehearsal eksplisit) |
| `src/gateway/multiprocess_test.go` | `TestMultihostWorkerOptIn`: URL loopback ditolak fail-closed kecuali `GOTORCH_GATEWAY_ALLOW_LOOPBACK=1` (rehearsal); client mTLS dari env `GOTORCH_GATEWAY_WORKER_TLS_CERT/_KEY/_CA`; registrasi direktori memakai token worker (`StaticTokenAuthenticator`) bila token diisi; `PinnedRevisionVerifier` aktif bila `GOTORCH_GATEWAY_WORKER_MODEL_REVISION` diisi; identitas model descriptor/request kini dari env `GOTORCH_GATEWAY_WORKER_MODEL_ID`/`_MODEL_REVISION` (default fixture `demo-model`/`rev-1`); run tanpa TLS/pin selalu mencetak PERINGATAN bahwa run itu bukan bukti kualifikasi. Helper `mpURLHostIsLoopback` diuji `TestMultihostLoopbackGuardHelper` |
| `src/fleet/qualification_test.go` | `TestQualificationTwoHostOptIn`: URL loopback ditolak fail-closed kecuali `FLEET_QUAL_ALLOW_LOOPBACK=1` (rehearsal) |
| `.github/scripts/gateway-multihost-verify.ps1` / `.sh` | Menolak URL loopback sebelum menjalankan test kecuali `-AllowLoopback` / argumen `--allow-loopback`; env mTLS diteruskan ke harness |
| `.github/scripts/multihost-env-check.ps1` / `.sh` (baru) | Pemeriksaan read-only bersama: inventaris host lokal dan SHA, IP non-loopback, status jam/NTP, keterjangkauan TCP ketiga endpoint, guard loopback, dan penegakan direktori sertifikat + `GOTORCH_MM_CONFIG` berada di luar repo. Tidak pernah mencetak nilai token/secret (hanya nama dan status terisi). Exit 1 bila ada FAIL |

Batas yang tetap berlaku dan sengaja tidak disembunyikan: harness
gateway menjalankan descriptor fixture (`demo-model` kecuali
di-override env), jadi bukti T31.3 dari harness ini adalah bukti
transport/routing/streaming terhadap worker sungguhan
(`cmd/gateway -worker` di Host B), sedangkan pengikatan revisi model
nyata ke digest artefak adalah tanggung jawab `Verifier` aplikasi
pada komposisi router — pin env hanya mengunci revisi yang
dideklarasikan harness, bukan memverifikasi berkas model di Host B.

## 3. Perintah yang dapat diulang (definisi T31.1)

Semua run kualifikasi dijalankan dari direktori log di **luar repo**
(mis. `%TEMP%\gotorch-multihost\<run-id>\` di Windows,
`/tmp/gotorch-multihost/<run-id>/` di Linux). Token, kunci privat,
dan bootstrap secret hanya melalui env/berkas di direktori tersebut;
skrip env-check menolak path sertifikat/config di dalam repo.
File config JSON wajib UTF-8 **tanpa BOM** (PowerShell 5.1
`Set-Content -Encoding utf8` menulis BOM dan membuat harness
collective gagal decode — temuan yang sama seperti pada audit P27).

Pemeriksaan awal di kedua host:

```text
# Windows (Host A)
.\.github\scripts\multihost-env-check.ps1 `
  -GatewayWorker <IP-B>:18741 -FleetController <IP-B-kontroler>:8443 `
  -DistributedPeer <IP-B>:29501 -CertDir <dir-sertifikat-di-luar-repo>

# Linux (Host B)
sh .github/scripts/multihost-env-check.sh \
  --gateway-worker <IP-A-atau-B>:18741 \
  --fleet-controller <IP-A>:8443 \
  --distributed-peer <IP-A>:29500 \
  --cert-dir <dir-sertifikat-di-luar-repo>
```

Gateway (router di Host A, worker di Host B):

```text
# Host B: go run ./cmd/gateway -worker -path=<model.gguf> \
#   -addr=<IP-B>:18741 -tls-cert=<cert> -tls-key=<key> -client-ca=<ca> \
#   (token dari env GOTORCH_GATEWAY_TOKEN)
# Host A:
.\.github\scripts\gateway-multihost-verify.ps1 -WorkerUrl https://<IP-B>:18741 `
  -Platform linux/amd64   # sesuaikan platform Host B persis
# dengan env GOTORCH_GATEWAY_WORKER_TLS_CERT/_KEY/_CA dan
# GOTORCH_GATEWAY_WORKER_MODEL_ID/_MODEL_REVISION terisi
```

Collective/DDP (rank 0 di Host A, rank 1 di Host B, `world_size=2`):
dua berkas config JSON per rank di luar repo berisi `tls_cert`,
`tls_key`, `tls_ca` milik host masing-masing dan alamat peer berupa
IP LAN host lawan; jalankan
`GOTORCH_MM_CONFIG=<config-rank-host-ini> go test ./src/distributed/ -run TestMultiMachineAllReduce -count=1 -v`
di kedua host. Tanpa field TLS test menolak jalan kecuali
`allow_insecure` eksplisit — dan run seperti itu tidak boleh dikutip
sebagai bukti T31.4.

Fleet (controller di Host A, worker/operator di Host B): pasang
`fleet.ControlPlane.Handler()` pada `http.Server` TLS di Host A
(preseden proses anak test `FLEET_QUAL_CHILD=1`), smoke-check:

```text
FLEET_QUAL_TWOHOST_URL=https://<IP-A>:8443 FLEET_QUAL_TWOHOST_TOKEN=<token-operator> \
  go test ./src/fleet/ -run TestQualificationTwoHostOptIn -count=1 -v
```

lalu jalankan langkah runbook `docs/public/guides/FLEET_QUALIFICATION.md`
(enroll → deploy → report → drain → release → deploy kedua →
rollback → partisi firewall → heal → restart controller) dengan
`cmd/fleetctl`, mencatat status dan generation per langkah.

Teardown per run: hentikan proses worker/controller yang dimulai
(PID dicatat di log run), cabut aturan firewall kualifikasi yang
ditambah, dan pastikan tidak ada listener tertinggal pada port
18741/29500–29501/8443 di kedua host. Log yang dipertahankan hanya
salinan teredaksi: script dan harness yang diubah sesi ini tidak
mencetak nilai token/secret; bila log mentah mengandung nilai
semacam itu, ia tinggal di direktori run di luar repo dan tidak
disalin ke repository.

## 4. Status per butir T31.1

| Butir TASK_31 | Status | Bukti sesi ini |
|---|---|---|
| Provision minimal dua host fisik independently addressable | **Terbuka — blocker eksternal** | §1: satu host terkendali; Host B belum disediakan/diotorisasi. Spesifikasi yang diminta ada di §5 |
| Record host identity, OS/arch, Go, topologi jaringan, firewall, asumsi jam | **Parsial** | Host A tercatat §1 termasuk kegagalan asumsi jam; field Host B dan aturan firewall kualifikasi menunggu provisioning (template perintahnya §3) |
| Tests tidak boleh route via loopback/fallback same-host diam-diam | **Selesai** | Guard fail-closed di ketiga harness + kedua skrip gateway; didemonstrasikan sesi ini: URL `http://127.0.0.1:18741` ditolak test gateway, URL fleet loopback ditolak, config collective dengan peer `127.0.0.1` ditolak validasi; tanpa env ketiganya tetap SKIP bersih; dengan env tanpa opt-out tidak ada jalur yang diam-diam memakai loopback |
| Automate setup/teardown where safe; kredensial di luar repo | **Parsial** | Otomasi pemeriksaan (env-check) dan penegakan kredensial/config di luar repo selesai dan teruji; setup/teardown layanan nyata di Host B menunggu provisioning (langkah teardown didefinisikan §3) |
| Define repeatable test commands and retain redacted logs/artifacts | **Didefinisikan; artefak run menunggu host** | Perintah per flow dan aturan log/teardown di §3; belum ada run kualifikasi sehingga belum ada artefak untuk dipertahankan — butir dibiarkan belum dicentang sampai run pertama tercatat |

## 5. Yang dibutuhkan dari pemilik environment (blocker provisioning)

Satu mesin fisik kedua dengan: administrator/sudo untuk menjalankan
worker dan mengubah firewall; Windows AMD64 atau Linux AMD64;
Go 1.27.4; terhubung kabel pada LAN/VLAN yang sama dengan Host A
dengan IP statis/reservasi yang dicatat; NTP aktif (dan perbaikan
Windows Time di Host A); izin membuka hanya port 18741,
29500–29501, dan 8443 antar-kedua-host; ruang di luar repo untuk
sertifikat, config, model fixture GGUF untuk worker, dan direktori
log run. Sesudah itu T31.1 dituntaskan dengan menjalankan
env-check §3 di kedua host, mengisi baris Host B pada tabel §1
(format yang sama), dan hanya kemudian T31.2/T31.3/T31.4/T31.5
dijalankan.

## 6. Verifikasi sesi ini

```text
go test ./src/distributed/ -run TestMultiMachine -count=1 -v
# TestMultiMachineConfigValidation PASS (kasus baru termasuk);
# TestMultiMachineAllReduce SKIP tanpa env.
# Dengan GOTORCH_MM_CONFIG berisi peer 127.0.0.1: test FAIL pada
# validasi loopback (guard bekerja; config uji dibuat di TEMP, lalu dihapus).

go test ./src/gateway/ -run 'TestMultihostLoopbackGuardHelper|TestMultihostWorkerOptIn|TestMultiprocessGatewayAndWorker' -count=1 -v
# ketiganya PASS/SKIP sebagaimana mestinya tanpa env.
# Dengan GOTORCH_GATEWAY_WORKER_URL=http://127.0.0.1:18741: FAIL
# pada guard loopback (dimaksudkan).

go test ./src/fleet/ -run TestQualificationTwoHostOptIn -count=1 -v
# SKIP tanpa env; FAIL pada guard dengan URL loopback (dimaksudkan).

go vet ./src/distributed/ ./src/gateway/ ./src/fleet/   # bersih
powershell ... multihost-env-check.ps1 -GatewayWorker 127.0.0.1:18741 -CertDir .
# exit 1 dengan FAIL jujur (jam, endpoint, sertifikat di dalam repo).
sh .github/scripts/multihost-env-check.sh ...  # via Git Bash: sintaks lolos,
# guard loopback menolak, pemeriksaan direktori menolak path di dalam repo.
```

Tidak dijalankan: `go test ./...` penuh (tidak ada perubahan kode
produksi; perubahan hanya pada file `*_test.go` dan skrip),
`go test -race` (host Windows ini; wewenang CI Linux).
Dua bug skrip ditemukan dan diperbaiki dari demonstrasi di atas
sebelum disimpan: ekstraksi host pada skrip gateway ps1 dan deteksi
loopback IP pada env-check ps1.

## 7. Batas klaim

Selesainya substask ini tidak menutup satu pun butir T31.1 selain
guard anti-loopback, dan tidak mengubah status gate mana pun.
Multi-host tetap tidak diklaim; T31.1 secara keseluruhan tetap
terbuka sampai Host B fisik ter-provisioning dan tercatat.
