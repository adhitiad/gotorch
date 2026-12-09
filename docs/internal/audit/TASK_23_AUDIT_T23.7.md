# Catatan Kualifikasi T23.7 — Multi-Host, Security & Recovery

Tanggal: 2026-12-09. Kanonik: TASK_23.md T23.7 / TASK.md P27-008.
Audit sebelumnya: `TASK_23_AUDIT_T23.0.md` s.d. `TASK_23_AUDIT_T23.6.md`.

## 1. Yang dibangun pada tahap ini

- Endpoint laporan revisi worker terautentikasi binding
  (`POST .../instances/{id}/report-revision`, middleware
  `requireWorkerBinding`): worker mengautentikasi dengan secretnya
  sendiri dan hanya dapat melaporkan untuk identitas binding-nya.
  Ini menutup gap wiring yang membuat harness proses-terpisah dapat
  menjalankan enroll→deploy→ready→rollback→drain→retire sungguhan
  melintasi batas proses.
- Harness proses-terpisah (`qualification_test.go`): proses anak
  adalah server control-plane nyata di loopback (mode anak pada
  TestMain fleet), proses induk adalah operator HTTP. Alur penuh
  dijalankan melintasi batas proses OS, diakhiri kill proses anak
  dan verifikasi klien tidak lagi terjangkau. Dilabeli eksplisit
  sebagai bukti loopback multi-proses, bukan multi-host.
- Harness dua-host opt-in (`TestQualificationTwoHostOptIn`):
  skip secara default; berjalan hanya dengan
  `FLEET_QUAL_TWOHOST_URL` + `FLEET_QUAL_TWOHOST_TOKEN`, melakukan
  smoke check health + workers terautentikasi ke controller jauh.
- Uji keamanan/kualifikasi (`qualification_security_test.go`):
  mTLS dengan sertifikat klien wajib (CA+server+client dibuat di
  test; tanpa sertifikat gagal handshake), revokasi credential
  operator berlaku 401 seketika, body >1MiB ditolak 413 oleh
  handler (dengan perbaikan readControlJSON membedakan
  MaxBytesError dari JSON rusak), dan restart controller dengan
  layanan baru di atas store+provider yang sama membuktikan batas
  recovery: desired selamat, record enrollment/deployment
  in-memory hilang, re-enrollment bekerja.
- Panduan publik `docs/public/guides/FLEET_QUALIFICATION.md`:
  level bukti, matriks topologi, kegagalan, recovery, keamanan,
  platform, runbook dua-host, dan keterbatasan — ditautkan dari
  halaman usage fleet berbahasa Inggris.

## 2. Keputusan dan alasan

- **T23.7 tidak ditandai selesai untuk bukti separate-host.**
  Lingkungan kerja adalah satu host; menyatakan lulus tanpa mesin
  kedua akan melanggar guardrail TASK_23 secara langsung. Pola yang
  sama dipakai P21-008: harness + bukti loopback terpisah jelas dari
  klaim multi-host, item tetap open sampai runbook dijalankan di
  dua mesin dan buktinya dicatat.
- **Restart controller TIDAK diklaim persisten.** Yang selamat adalah
  desired state bila aplikasi menyediakan DesiredStore durable;
  enrollment/deployment/drain records reference implementation
  in-memory dan hilang — perilaku ini kini teruji sebagai batas
  eksplisit, bukan diasumsikan pulih.
- **Platform**: bukti lokal adalah test native Windows AMD64 +
  cross-build `CGO_ENABLED=0` tiga target; eksekusi native Linux
  AMD64/ARM64 adalah tugas matriks CI yang sudah ada (sumber
  kebenaran native), dinyatakan apa adanya di matriks platform.

## 3. Sisa pekerjaan untuk menutup T23.7/P27-008

1. Jalankan runbook dua-host pada panduan kualifikasi di dua mesin
   berbeda (controller + worker/operator), termasuk simulasi
   partition dan restart controller, lalu catat bukti per langkah
   (host, OS/arch, Go, TLS, status/generation tiap operasi).
2. Naikkan baris multi-host pada matriks topologi hanya sesudah
   bukti itu ada; sebelum itu kalimat resminya tetap: didukung
   sebagai harness, belum terverifikasi sebagai klaim.

## 4. Review pasca-implementasi (bug yang ditemukan dan diperbaiki)

Review menyeluruh atas worktree TASK_23 menemukan dan memperbaiki
bug berikut, masing-masing dengan test regresi yang gagal sebelum
perbaikan:

1. `Store.PutDesired` menerima desired cluster berbeda pada
   generation lebih baru, menimpa fencing cluster secara senyap.
   Kini ditolak `ErrClusterMismatch`.
2. `BeginRecovery` mengonsumsi budget attempt sebelum memeriksa
   kapasitas ledger operasi; kegagalan ledger membakar budget.
   Urutan dibalik: kapasitas diperiksa lebih dulu.
3. `RolloutCoordinator.Step` mengurutkan slice pemanggil di tempat
   dan dapat macet blocked pada instance lama yang tidak ready
   (tidak pernah di-drain). Step kini menyalin slice, men-drain
   instance lama not-ready tanpa biaya availability, melewati
   instance retired pada retire loop, dan mereset flag complete
   tersimpan saat instance drift.
4. Format versi runtime menerima prefix "v" dan komponen
   non-numerik yang pembanding titik memperlakukannya sebagai nol
   (vonis salah diam-diam, sama seperti registry). Validasi kini
   mensyaratkan versi titik numerik 1–3 komponen pada
   `CapabilityReport.RuntimeVersion` dan
   `DeploymentManifest.MinRuntimeVersion`.
5. `fleetctl release` membaca argumen models pada indeks yang
   salah sehingga daftar model terabaikan diam-diam. Indeks
   diperbaiki dan format rusak kini ditolak pada parse lokal.
6. `RolloutCoordinator.Step` tidak pernah men-drain instance lama
   berstatus pending (hanya active yang ditangani), sehingga rollout
   dapat macet blocked. Instance pending yang tidak ready kini
   di-drain tanpa biaya availability seperti instance active
   not-ready.
7. `BeginRecovery` menerima assessment basi atau dari masa depan
   di luar skew, sehingga bukti kegagalan lama dapat dipakai ulang
   menerbitkan permit. Kesegaran assessment kini ditegakkan
   (setelah cek replay idempoten, sebelum budget dikonsumsi);
   audit `CompleteRecovery` untuk operasi generik kini mengisi
   identitas dari instanceKey alih-alih kosong.

Tidak ada perubahan status checklist akibat review ini: item
separate-host tetap open.
