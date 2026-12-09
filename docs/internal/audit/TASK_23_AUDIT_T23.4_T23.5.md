# Catatan Implementasi T23.5 — Failure Detection, Recovery & Quarantine

Tanggal: 2026-12-09. Kanonik: TASK_23.md T23.5 / TASK.md P27-006.
Audit sebelumnya: `TASK_23_AUDIT_T23.0.md` (kontrak),
`TASK_23_AUDIT_T23.1.md` (enrollment), `TASK_23_AUDIT_T23.2.md`
(readiness/placement/karantina), `TASK_23_AUDIT_T23.3.md` (deployment),
`TASK_23_AUDIT_T23.4.md` (rollout/drain).

## 1. Yang dibangun

- Classifier murni (`failure.go`): `ClassifyFailure(observasi, policy,
  now)` memetakan bukti observer (process state + reachability,
  umur heartbeat, latensi + jumlah sampel lambat, worker readiness,
  model state, draining) menjadi vonis `none|crash|slow|partition|
  unhealthy_model|indeterminate` dengan kode bukti tertutup.
- Eskalasi (`recovery.go`): `RecordAssessment` menaikkan streak
  berurutan per kind; mencapai ambang policy mengeskalasi ke
  `QuarantineLedger` T23.2 sekali per episode (audit
  `fleet.quarantine.escalate`). Vonis sehat mereset streak, tidak
  pernah membersihkan karantina.
- Rekualifikasi dua jalur eksplisit: persetujuan operator, atau
  policy-driven (streak sehat ≥ ambang DAN vonis terakhir `none`
  yang masih segar menurut heartbeat timeout). Selain itu ditolak.
- Budget & izin (`recovery_ops.go`): `BeginRecovery` menerbitkan
  permit re-registrasi hanya untuk crash/unhealthy_model, dengan
  attempt, backoff eksponensial terbatas (helper yang sama dengan
  `ReconcilePolicy.BackoffForAttempt`), idempotency key stabil, dan
  budget jendela geser per instance. Partition/slow/none/
  indeterminate dan instance terkarantina ditolak eksplisit.
- Dedup operasi (`operations.go`): `BeginOperation`/
  `CompleteOperation` berdasarkan operationID + digest payload;
  duplikat mengembalikan state yang ada tanpa eksekusi ulang; ledger
  hanya mengeviksi operasi completed (in-progress penuh = gagal
  tertutup). `CompleteRecovery` memakai ledger yang sama.
- Checkpoint (`recovery_ops.go`): `ResumeSafe` dihitung fleet
  (Persisted && sesi aktif nol saat pengambilan), mengabaikan klaim
  input; checkpoint tak aman tidak dapat menerbitkan permit dan
  `ResumeCheckpoint` menolaknya. `LatestSafeCheckpoint` per instance.

## 2. Keputusan dan alasan

- **Kesunyian remote adalah partition, bukan crash.** Dari control
  plane, heartbeat yang hilang tidak membedakan proses mati dari
  jaringan putus. Vonis crash hanya dari laporan supervisor bahwa
  proses dead. Konsekuensinya asimetris secara sengaja: crash boleh
  re-register, partition tidak menerima permit sama sekali (aksi dari
  sisi ini saat partition pulih adalah sumber efek ganda klasik).
- **Tidak memakai ulang `distributed.MessageDedupe`/`RetryBudget`.**
  MessageDedupe membuang entri arbitrer saat penuh (termasuk yang
  berpotensi in-progress) dan RetryBudget memakai reset interval
  global tanpa mandat permit/backoff per attempt. Ledger fleet
  mengeviksi hanya completed dan gagal tertutup saat penuh
  in-progress; budget fleet adalah jendela geser per instance.
  Semantik berbeda untuk lapisan berbeda — dicatat agar tidak
  disatukan diam-diam nanti.
- **At-least-once dinyatakan, exactly-once tidak diklaim.**
  Idempotency ledger + permit hanya berlaku selama record bertahan
  dalam batas MaxOperations (terdokumentasi dan teruji: operasi yang
  terusik diperlakukan baru). Ini pencegahan duplikasi untuk ID
  berulang, bukan jaminan pengiriman.
- **Checkpoint aman secara konservatif.** Snapshot yang diambil saat
  sesi masih aktif ditandai tidak aman dipakai resume walau pemanggil
  mengklaim Persisted — resume dari situ berisiko mengeksekusi ulang
  efek sesi yang masih hidup. Jalur aman: drain/cleanup dulu, baru
  checkpoint (terhubung dengan gerbang T23.4).
- **Slow tidak di-restart.** Lonjakan latensi tunggal bahkan tidak
  divonis slow (butuh MinSlowSamples); yang sudah slow pun hanya
  menunggu dengan backoff — me-restart worker lambat adalah
  destabilisasi, bukan pemulihan.

## 3. Batas klaim T23.5

Terbukti pada lapisan kontrak dengan failure injection melalui
observasi yang disintesis: keempat kelas kegagalan terklasifikasi
berbeda dengan bukti yang benar; kegagalan berulang tereskalasi ke
karantina dan hanya rekualifikasi eksplisit/policy yang membersihkan;
recovery berbudget dan idempoten per operationID; checkpoint tak
aman tidak dapat dipakai. Belum terbukti: penggeledahan bukti dari
supervisor/gateway sungguhan (wiring observer), restart proses nyata
oleh executor, dan perilaku lintas-host — semuanya milik T23.6/T23.7.
Transport tetap at-least-once; tidak ada klaim exactly-once di mana pun.
