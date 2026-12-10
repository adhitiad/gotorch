# P27 Verification — Fleet Lifecycle Across OS Environments

Tanggal: 2026-12-09. Scope: P27-008 di atas harness kualifikasi
existing (`TestQualificationSeparateProcessFlow`,
`TestQualificationTwoHostOptIn`) dan panduan
`FLEET_QUALIFICATION.md`. Dokumen ini catatan bukti; status tugas
tetap di `TASK.md` / `TASK_23.md`.

## 1. Yang dijalankan lintas-OS sesi ini

Topologi: controller fleet adalah biner test linux sungguhan
(mode anak `FLEET_QUAL_CHILD=1` dari `src/fleet`, yang menyajikan
control-plane HTTP asli lengkap dengan enrollment, deployment,
rollout, dan failure services) yang berjalan di guest Ubuntu
WSL2. Operator berada di host Windows dan mengemudikan seluruh
lifecycle lewat `cmd/fleetctl` atas loopback termirror WSL.
Controller di guest terikat loopback guest (`127.0.0.1`, port acak
yang dicetak proses anak), yang oleh jaringan termirror WSL juga
terjangkau dari host Windows pada port yang sama.

Hasil per operasi (semua dari Windows, controller di guest):

| Langkah | Hasil |
| --- | --- |
| `health` | `{"status":"ok"}` |
| `workers cluster-a` (pra-enroll) | `[]` |
| `enroll` (bootstrap secret dari proses anak, token operator `fleet:enroll`) | 200 — record generation 1, tenant `tenant-a`, `worker_secret` terbit, `already_enrolled:false` |
| `deploy` pertama (manifest unsigned lokal `deploy-1` cfg-8 + capability report) | 200, generation 2 |
| `report-revision` dengan kredensial worker itu sendiri | 200, `"state":"ready"`, `known_good:true`, matched instance `worker-1` |
| `deploy` kedua (`deploy-2` cfg-9) | 200, generation 3 |
| `rollback` | 200, kembali ke `deploy-1` cfg-8, generation 4, `rolled_back_from: deploy-2`, `known_good:true` |
| `drain worker-1 1 0` | 200, state `draining`, deadline tercatat |
| `drain-progress worker-1 0 0` | 200, state `completed`, `sessions_cleaned:true` |
| `release worker-1 0` | 200, `via_drain_state: completed` |
| `retire worker-1` | 200, record akhir `revoked:true` |
| `workers` final | Satu view: enrollment revoked, drain_state `completed` |

Dua kegagalan pada percobaan pertama sesi ini adalah bug skrip uji
saya sendiri, bukan gateway: timestamp laporan rusak oleh
penggantian karakter PowerShell, lalu berkas JSON tertolak karena
BOM UTF-8 dari `Set-Content -Encoding utf8` PowerShell 5.1 (server
menjawab `400 malformed JSON body` — penolakan fail-closed yang
benar. Setelah berkas ditulis sebagai UTF-8 tanpa BOM dengan
timestamp RFC3339 yang benar, seluruh urutan di atas lulus.

## 2. Node loss dan recovery

- Controller guest dimatikan (`pkill` proses anak di guest).
  `fleetctl health` dari Windows gagal total: exit 1,
  `connection was forcibly closed by the remote host` — dari sudut
  klien ini partisi/crash yang teramati, konsisten dengan baris
  kegagalan pada matriks kualifikasi.
- Controller guest baru dinyalakan (state in-memory baru, desired
  generation 1 terpasang oleh konstruktor anak). `fleetctl health`
  dengan token operator baru menjawab `{"status":"ok"}` dan
  `workers cluster-a` menjawab `[]` — layanan pulih sebagai
  instance baru, dengan batas restart yang sudah dinyatakan
  panduan (record enrollment/deployment in-memory hilang sampai
  ditegakkan ulang; desired state hanya bertahan bila store-nya
  durable milik aplikasi).
- Seluruh proses uji sesi ini sudah dimatikan sesudahnya; tidak ada
  listener yang tertinggal di kedua lingkungan.

## 3. Klasifikasi — mengapa P27-008 tetap terbuka

Bukti §1–2 melampaui loopback satu-OS (proses, kernel, sistem
berkas, dan ruang proses guest benar-benar terpisah dari host),
tetapi guest WSL2 berbagi **mesin fisik yang sama** dan, pada
konfigurasi yang berhasil, namespace loopback termirror dengan
host. Upaya arah sebaliknya pada sesi ini (host → IP guest pada
jaringan NAT WSL) juga timeout dari sisi jaringan lingkungan,
yang dicatat di audit P21 dan tidak mengubah klasifikasi ini.

Karena itu klasifikasi yang diterbitkan adalah:

- terverifikasi: lokal satu proses, multi-proses loopback satu OS,
  **lintas-OS Windows↔WSL2 guest** termasuk lifecycle penuh,
  node-loss, dan recovery controller-baru;
- **belum terverifikasi**: dua mesin fisik terpisah (jaringan
  antar-mesin, partisi antar-host sungguhan, latensi nyata).

P27-008 dan item eksekusi T17.7 tetap belum dicentang dengan alasan
yang diperbarui ini. Yang tersisa persis satu untuk menuntaskannya:
menjalankan runbook dua-host di `FLEET_QUALIFICATION.md` pada mesin
fisik kedua (opt-in harness + skrip verifikasi, idealnya TLS/mTLS)
dan mencatat host/OS/versi Go per langkah.
