# Catatan Implementasi T23.4 — Rolling Rollout, Drain & Shutdown

Tanggal: 2026-12-09. Kanonik: TASK_23.md T23.4 / TASK.md P27-005.
Audit kontrak eksisting: `TASK_23_AUDIT_T23.0.md`; enrollment:
`TASK_23_AUDIT_T23.1.md`; readiness/placement: `TASK_23_AUDIT_T23.2.md`;
deployment: `TASK_23_AUDIT_T23.3.md`.

## 1. Yang dibangun

- `RolloutPolicy` (`rollout.go`): `MaxSurge` dan `MaxUnavailable`
  absolut (bukan persen, agar teruji persis), keduanya nol bersamaan
  ditolak, `DrainTimeout` wajib positif ≤1 jam, dan tindakan timeout
  wajib dipilih eksplisit (`fail_remaining` | `abort_drain`).
- `RolloutCoordinator.Step` (`rollout_step.go`): planner langkah dari
  snapshot terbaru. Setiap langkah dibatasi dari snapshot yang sama:
  total ≤ replicas+surge, drain baru hanya sejauh available tidak
  turun di bawah replicas−unavailable, retire hanya untuk drain yang
  selesai bersih. Dengan unavailable=0, drain menunggu surge
  replacements ready — urutan ini diuji sebagai sekuens penuh
  (create→drain→retire→create→…→complete), dan sekuens unavailable
  tanpa surge juga diuji sampai konvergen.
- Drain (`drain.go`): `StartDrain` adalah titik berhenti admission
  (placement wajib mengeluarkan instance dari snapshot sejak drain
  aktif — `Draining()` agar pemanggil menggabungkannya ke
  `ReadinessSnapshot.Draining`); beban nol menyelesaikan seketika;
  `UpdateDrainLoad` menyelesaikan pada nol; `ExpireDrains` menyapu
  deadline tanpa laporan baru. Sesi yang muncul lagi sesudah complete
  adalah pelanggaran invarian admission dan ditolak.
- Timeout eksplisit: `fail_remaining` mencatat `TerminatedSessions`
  dan audit error — tidak ada terminasi senyap; `abort_drain`
  mengembalikan instance ke layanan tanpa mengakhiri sesi.
- Gerbang resource: `ReleaseResources` menolak (ErrResourceReleaseBlocked)
  kecuali drain `completed`, atau `timed_out_failed` dengan
  `SessionsCleaned` terkonfirmasi oleh laporan beban nol sesudah
  terminasi. Pelepasan dicatat (model refs + KV bytes) dan idempoten.
  Unload model/reset KV fisik dilakukan lapisan runtime pemanggil
  sesudah gerbang lolos — fleet mencatat keputusan, runtime mengeksekusi.

## 2. Keputusan dan alasan

- **Planner langkah, bukan loop executor internal.** Step murni
  terhadap snapshot + drain records, menentukan aksi berikutnya;
  executor aplikasi yang membuat proses, meng-enroll instance baru,
  dan melaporkan snapshot berikutnya. Ini konsisten dengan pola
  `Plan` T23.0 dan `Reconcile` T23.2 di paket yang sama, dan membuat
  batas surge/unavailable dapat diuji tanpa proses sungguhan.
- **Kontrak snapshot segar didokumentasikan eksplisit.** Memanggil
  Step dua kali atas snapshot yang sama dapat menerbitkan create yang
  sama; itu perilaku planner deterministik, bukan misteri — syarat
  pemanggilannya ditulis di `Step`.
- **Model replacement, bukan update in-place.** Instance lama
  di-drain lalu dipensiunkan; instance baru lahir lewat enrollment
  (T23.1) pada revisi target. Ini cocok dengan identitas instance
  fleet yang persisten dan menghindari update biner di proses yang
  sedang melayani. Update in-place tetap tersedia lewat jalur
  deployment T23.3 untuk worker yang memang mendukungnya, di luar
  koordinator rollout ini.
- **Cleanup terkonfirmasi adalah syarat, bukan asumsi.** Terminated
  sesudah timeout ≠ bersih: executor harus membatalkan sesi lalu
  melaporkan beban nol; baru `SessionsCleaned` dan gerbang terbuka.
- **Hitungan saja, tanpa isi sesi.** Fleet hanya menerima
  `SessionLoad{Active, Streaming}`; tidak ada ID sesi, prompt, atau
  payload yang masuk ke control plane.

## 3. Batas klaim T23.4

Terbukti pada lapisan kontrak: sekuens rollout surge dan unavailable
menjaga batas pada setiap langkah; drain menghentikan admission
sebelum pengurasan; timeout ditangani eksplisit dengan hitungan dan
audit; resource tidak dapat dilepas sebelum cleanup terkonfirmasi;
tidak ada jalur terminasi sesi senyap di API ini.
Belum terbukti: executor nyata yang membuat proses worker, wiring ke
router gateway (instance draining harus dibuang dari routing gateway
oleh aplikasi), dan unload/reset fisik di runtime inference
(`Close`/budget release) — ketiganya lapisan aplikasi berikutnya
(T23.6), bukan klaim T23.4.
