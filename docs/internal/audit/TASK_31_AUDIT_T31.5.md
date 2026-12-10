# Audit T31.5 — Fleet Lifecycle Readiness: Duplicate Enroll Lintas-Proses, Negatif Harness Dua-Host, Otomatis vs Operator

Tanggal: 2026-12-10. Scope: T31.5 di `docs/internal/planning/TASK_31.md`,
mengikuti `TASK_31_AUDIT_T31.0.md` §2.6/§5 (G3/G6) dan runbook di
`docs/public/guides/FLEET_QUALIFICATION.md`.

**Hasil utama yang jujur: belum ada lifecycle fleet antar-host
fisik.** Yang selesai sesi ini: (a) langkah duplicate enrollment
kini membuktikan kontrak idempotency lintas batas proses OS pada
`TestQualificationSeparateProcessFlow`, (b) harness dua-host opt-in
kini juga membuktikan penolakan tanpa/salah kredensial dan
diagnostics bebas-token — ter-rehearsal PASS melawan proses anak
controller sungguhan di loopback, (c) tabel otomatis-vs-operator
ditambahkan ke panduan kualifikasi publik, dan (d) satu butir
T31.5 dicentang: pencatatan perilaku recovery otomatis vs manual.
Butir enroll/reconcile/drain/rollout/rollback/crash antar-host
tetap terbuka.

## 1. Perubahan sesi ini

| File | Perubahan |
|---|---|
| `src/fleet/qualification_test.go` — `TestQualificationSeparateProcessFlow` | Setelah enroll pertama lintas-proses: (1) replay request enroll yang persis sama (`request_id` + payload + bootstrap sama) harus 200 `already_enrolled:true` dengan `worker_secret` null (tanpa secret baru); (2) request baru `request_id` lain untuk instance aktif yang sama harus 409. Keduanya tanpa record enrollment kedua, diikuti alur existing (deploy→report→deploy2→rollback→drain→retire→kill-verifikasi) |
| `src/fleet/qualification_test.go` — `TestQualificationTwoHostOptIn` | Selain smoke positif existing (`healthz` + workers dengan token `fleet:inspect`): GET workers tanpa header dan dengan token salah harus ditolak 401; GET `/fleet/v1/diagnostics` dengan token valid harus 200 dan body tidak mengandung token operator (pesan kegagalan generik, tidak mencetak body/token) |
| `docs/public/guides/FLEET_QUALIFICATION.md` | Subseksi baru "Automated versus operator-required recovery" (ketentuan di §3) dan langkah duplicate-enroll eksplisit pada runbook dua-host langkah 3 |

Rehearsal harness dua-host sesi ini: binary test fleet dijalankan
sebagai proses anak controller sungguhan
(`FLEET_QUAL_CHILD=1`) di loopback; nilai token operator dibaca
programatik dari stdout anak langsung ke env harness dan tidak
pernah dicetak. `TestQualificationTwoHostOptIn` dengan
`FLEET_QUAL_ALLOW_LOOPBACK=1` **PASS** termasuk kedua negatif 401
dan diagnostics. Ini rehearsal loopback terlabel, bukan bukti
dua-host — guard T31.1 tetap menolak URL loopback pada run
kualifikasi tanpa opt-out rehearsal eksplisit itu.

## 2. Mapping perilaku ke evidence loopback (diverifikasi ulang sesi ini)

| Perilaku T31.5 | Mekanisme | Test (PASS sesi ini kecuali dinyatakan lain) |
|---|---|---|
| Enroll + autentikasi worker remote | Binding instance/tenant/trust-domain terhadap credential `fleet:enroll`; secret worker sekali terbit oleh enrollment ter-autentikasi | `TestEnrollHappyPathAndAuthenticateWorker` (suite enrollment), alur lintas-proses §1 |
| Duplicate enrollment | Replay identik idempoten (`already_enrolled`, tanpa secret baru, record sama); request baru untuk instance aktif → `ErrAlreadyEnrolled`; `requestID` sama isi beda → `ErrRequestConflict`; konkuren hanya satu sukses | `TestEnrollIdempotencyDuplicatesAndConflicts`, `TestEnrollConcurrentDuplicateOnlyOnce`, kini juga lintas-proses §1 |
| Desired-state reconciliation | `Plan` deterministik dari desired vs observed dengan fencing generation/sequence; aksi bertipe dengan idempotency key dan deadline | `TestPlanDeterministicAndValidatesInputs` + suite reconcile |
| Capability/readiness placement | Verdict terhadap manifest registry immutable; readiness empat dimensi; worker basi/tak kompatibel disingkirkan sebelum kerja baru | `TestReconcileStaleReportAndReadiness`, suite capability/placement |
| Rollout + rollback | `RolloutCoordinator.Step` berbatas surge/unavailable; apply transaksional generation+1; rollback ke known-good terakhir | `TestRolloutSurgeSequenceNeverDrainsBelowFloor`, `TestRollbackToPreviousKnownGood`, alur lintas-proses §1 |
| Drain + release | Admission berhenti dulu; timeout drain eksplisit (`fail_remaining` tercatat+audit atau `abort_drain`); `ReleaseResources` hanya sesudah cleanup terkonfirmasi | `TestDrainLifecycleAndResourceReleaseGate`, `TestDrainTimeoutFailRemainingIsExplicit`, alur lintas-proses |
| Crash/host-loss | Klasifikasi dari bukti observer: crash hanya dari laporan proses mati; kesunyian remote = `partition`; slow butuh ambang + sampel minimum; model unloaded pada proses sehat = `unhealthy_model` | `TestClassifyFailureDistinguishesKinds` (10 subkasus PASS sesi ini) |
| Reconnect / recovery berbudget | Permit `BeginRecovery` jendela geser + backoff + idempotency; checkpoint hanya `ResumeSafe` bila persisted tanpa sesi aktif; streak gagal berurutan → karantina | `TestBeginRecoveryBudgetIdempotencyAndCompletion`, `TestFailureEscalationQuarantinesAfterThreshold` |
| Stale lease / pesan basi | Fencing generation desired, generation enrollment, dan kesegaran laporan; heartbeat lease directory gateway selaras pola yang sama di data-plane | Suite store fencing + `TestReconcileStaleReportAndReadiness` |
| Idempotent control ops + bounded retry | Ledger operasi (operationID + digest payload): duplikat kembali tanpa eksekusi ulang, konflik payload ditolak, eviksi terbatas khusus completed; body ≤1MiB; retry recovery berbudget jendela | `TestOperationLedgerBoundedEviction` (suite penuh sesi T31.4), `TestBeginRecoveryBudgetIdempotencyAndCompletion`, kualifikasi oversize di bawah |
| Controller restart | Instance baru menjawab sehat; record in-memory hilang sampai ditegakkan ulang (batas dinyatakan, bukan disembunyikan) | `TestQualificationControllerRestartBoundedRecovery` PASS sesi ini |
| Remote kill teramati klien | Proses anak dibunuh → klien gagal total (partisi/crash teramati) | Akhir `TestQualificationSeparateProcessFlow` |
| Keamanan kualifikasi | mTLS wajib sertifikat klien; revokasi berlaku segera; replay enroll/operasi tidak menduplikasi efek | `TestQualificationMTLSClientCertRequired`, `TestQualificationRevocationAndOversizeBody`, `TestControlRotatedOutTokenRejected` PASS sesi ini |

Kelas evidence tertinggi untuk fleet tetap lintas-OS
Windows↔guest WSL2 pada mesin fisik yang sama (2026-12-09,
`P27_VERIFICATION.md`: enroll/deploy/report/rollback/drain/
release/retire + node-loss/recovery controller via `fleetctl`),
di atas loopback multi-proses sesi ini. Tidak ada yang berubah
klasifikasinya oleh pekerjaan sesi ini.

## 3. Otomatis vs memerlukan operator (butir T31.5 terakhir — selesai)

Sumber kanonik kini adalah subseksi "Automated versus
operator-required recovery" di
`docs/public/guides/FLEET_QUALIFICATION.md`, yang menyatakan:

- **Otomatis oleh kode**: idempotency replay/conflict enrollment,
  fencing basi, pemilihan placement dari verdict, transisi rollout
  berbatas, drain timeout sesuai policy eksplisit,
  klasifikasi kegagalan dari bukti observer, budget permit
  recovery + ledger operasi, karantina berambang streak dengan
  syarat bersih eksplisit, penolakan secret hasil rotasi, dan
  penolakan body berlebih.
- **Memerlukan operator**: pengiriman bootstrap/secret pengganti
  out-of-band, pilihan policy drain-timeout sebelum rollout,
  pemicu rollback dan pencatatan generation, penyediaan bukti
  liveness proses (tanpa itu kesunyian hanya `partition`),
  re-enrollment dan penegakan ulang deployment sesudah restart
  controller (record referensi in-memory; desired hanya bertahan
  lewat durable store milik aplikasi), requalify karantina,
  dan pemilihan target rollback.

## 4. Runbook independent-host (T31.5 saat Host B tersedia)

1. Host A: jalankan komposisi aplikasi yang memasang
   `fleet.ControlPlane.Handler()` di belakang TLS (client-cert
   disarankan) dengan store durable bila perilaku restart ingin
   dibuktikan penuh; tanpa durable store, restart dibuktikan
   sebatas batas in-memory yang dinyatakan.
2. Smoke: env-check T31.1, lalu harness dua-host dua butir (§1) —
   kini termasuk negatif 401 dan diagnostics dalam satu run.
3. Host B: enroll worker (bootstrap out-of-band) → replay enroll
   identik (cek `already_enrolled`, tanpa secret kedua) → enroll
   baru instance sama harus 409 → deploy manifest bertanda tangan →
   report revision dengan kredensial worker itu sendiri sampai
   `ready` → deploy kedua → rollback ke known-good → drain dengan
   sesi aktif → drain-progress ke nol → release → retire/rollback
   sesuai skenario. Catat status + generation per langkah.
4. Kegagalan: bunuh proses worker → klasifikasi crash dari bukti
   supervisor, permit recovery berbudget, tanpa recovery melintasi
   partisi; blokir port firewall → klasifikasi partition dan
   eksklusi placement; pulihkan → reconnect/re-enroll sesuai
   budget, operasi yang diulang idempoten (tidak ada efek ganda
   pada ledger); restart controller → verifikasi batas §3.

## 5. Status per butir T31.5

| Butir | Kesiapan sesi ini | Menunggu independent-host |
|---|---|---|
| Enroll + autentikasi remote worker | Alur penuh lintas-proses + duplicate PASS; lintas-OS WSL2 tercatat | Enroll worker sungguhan di Host B (§4.3) |
| Reconcile/drain/rollout/rollback/removal | Suite service + alur lintas-proses PASS | Langkah §4.3 terhadap controller-worker antar-mesin |
| Crash/host-loss/reconnect/stale lease/duplicate enrollment | Klasifikasi, fencing, duplicate, kill-teramati PASS loopback | Kill/blokir/jeda antar-host (§4.4) |
| Idempotent ops + bounded retry | Ledger + budget PASS loopback | Retry nyata sesudah partisi pulih (§4.4) |
| Catat otomatis vs operator | **Selesai** — §3 (panduan publik) | — |

## 6. Verifikasi sesi ini

```text
go test ./src/fleet/ -run 'TestQualificationSeparateProcessFlow|TestQualificationTwoHostOptIn' -count=1 -v
# Separate-process (dengan langkah duplicate baru) PASS;
# two-host SKIP tanpa env.
# Rehearsal harness dua-host melawan proses anak controller
# sungguhan (allow-loopback rehearsal): PASS termasuk negatif 401
# dan diagnostics bebas-token.

go test ./src/fleet/ -run 'TestEnrollIdempotencyDuplicatesAndConflicts|TestEnrollConcurrentDuplicateOnlyOnce|TestRotateWorkerCredentialRejectsOldSecret|TestRevokeEnrollmentAndReenrollAfterRevoke|TestExpiredWorkerCredentialAllowsReenroll|TestReconcileStaleReportAndReadiness|TestPlanDeterministicAndValidatesInputs|TestRolloutSurgeSequenceNeverDrainsBelowFloor|TestDrainLifecycleAndResourceReleaseGate|TestDrainTimeoutFailRemainingIsExplicit|TestRollbackToPreviousKnownGood|TestBeginRecoveryBudgetIdempotencyAndCompletion|TestClassifyFailureDistinguishesKinds|TestFailureEscalationQuarantinesAfterThreshold|TestControlRotatedOutTokenRejected|TestQualificationMTLSClientCertRequired|TestQualificationRevocationAndOversizeBody|TestQualificationControllerRestartBoundedRecovery' -count=1
# PASS semua.
```

Tidak dijalankan: `go test -race` (CI Linux) dan seluruh lifecycle
antar-host fisik. Suite penuh `src/fleet` juga dijalankan sesi ini
dan PASS (`-count=1`).

## 7. Batas klaim

Kesiapan T31.5 selesai pada tingkat loopback/rehearsal + satu butir
dokumentasi. Kualifikasi fleet separate-host belum dimulai; gate
`P27-008` tidak berubah status, dan dukungan multi-host tetap
tidak diklaim di panduan publik.
