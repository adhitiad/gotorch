# TASK 31 — Multi-Host Distributed Runtime & Fleet Qualification

> **Status:** In progress — T31.0 audit completed 2026-12-10 ([audit](../audit/TASK_31_AUDIT_T31.0.md)); T31.1 environment discovery and harness guards completed 2026-12-10 ([audit](../audit/TASK_31_AUDIT_T31.1.md)) with provisioning blocked on a second physical host; T31.2 loopback security readiness completed 2026-12-10 ([audit](../audit/TASK_31_AUDIT_T31.2.md)), T31.3 gateway loopback readiness completed 2026-12-10 ([audit](../audit/TASK_31_AUDIT_T31.3.md)), T31.4 collective/DDP loopback readiness completed 2026-12-10 ([audit](../audit/TASK_31_AUDIT_T31.4.md), unsupported-behavior documentation item closed), T31.5 fleet loopback readiness completed 2026-12-10 ([audit](../audit/TASK_31_AUDIT_T31.5.md), automated-vs-operator recovery record item closed), T31.6 measurement/trial-protocol readiness completed 2026-12-10 ([audit](../audit/TASK_31_AUDIT_T31.6.md)), and T31.7 closure inventory completed 2026-12-10 ([audit](../audit/TASK_31_AUDIT_T31.7.md), no gate closable without independent-host evidence; document synchronization applied), with independent-host verification not started. No physical multi-host qualification is claimed.
> **Priority:** P1
> **Target branch:** `main`
> **Related:** [TASK.md](TASK.md) · [TASK_17.md](TASK_17.md) · [TASK_18.md](TASK_18.md) · [TASK_23.md](TASK_23.md) · [TASK_25.md](TASK_25.md)

## 1. Problem statement

GoTorch already has distributed identity/transport/collective components, TCP/mTLS paths, DDP foundations, an inference gateway, and worker-fleet lifecycle code. Existing loopback, WSL2, synthetic, or multiple-process tests on one machine do not prove that separate physical hosts can securely communicate, execute, recover, and be orchestrated as a fleet.

TASK_25 explicitly leaves separate-host qualification open in P21-008, P22-005, and P27-008. This workstream closes those evidence gaps without claiming a general production cluster beyond the tested topology and failure model.

## 2. Goals

- Verify distributed runtime behavior between independent physical machines.
- Qualify remote worker authentication and transport security.
- Exercise gateway routing and model/runtime integration across host boundaries.
- Test collective execution, checkpoint/recovery, and bounded failure handling.
- Qualify fleet enrollment, drain, rollout, and recovery on the declared topology.
- Publish a support matrix that distinguishes implemented code from tested deployment scope.

## 3. Checklist

### T31.0 — Audit existing distributed implementation and open gates

- [x] Map worker identity, run/rank/world metadata, transport, collective operations, DDP, gateway, and fleet lifecycle to source and tests.
- [x] Re-read TASK_17, TASK_18, TASK_23, and TASK_25 open-gate evidence.
- [x] Separate unit, loopback, same-host multi-process, VM/WSL2, and independent physical-host evidence.
- [x] Define the minimum topology, operating systems, network conditions, and hardware needed for qualification.
- [x] Do not create duplicate implementations where an existing component only needs integration or stronger tests.

**Evidence (2026-12-10, Windows AMD64, satu host fisik):** audit di [`../audit/TASK_31_AUDIT_T31.0.md`](../audit/TASK_31_AUDIT_T31.0.md) — mapping source+test untuk identity/run-rank-world, transport/TLS, collective (simulasi + network), DDP/checkpoint/sharding, gateway (direktori/router/worker/keamanan/`cmd/gateway`), dan fleet (enrollment/deployment/rollout/drain/recovery/control-plane); pembacaan ulang gate P21-008/P22-005/P27-008 beserta evidence loopback dan lintas-OS WSL2 2026-12-09 di `P21_VERIFICATION.md`/`P27_VERIFICATION.md`; klasifikasi lima kelas evidence (unit, loopback, same-host multi-process, VM/WSL2, independent physical-hosts) dengan kelas tertinggi per area; dan definisi topologi minimum dua host fisik (peran gabungan per host, world=2, LAN privat kabel, port tetap, NTP, CA privat di luar repo, injeksi kegagalan via kill/firewall). Baseline sesi ini terverifikasi ulang: collective/DDP loopback multi-proses (termasuk DDP mTLS), gateway multi-proses + mTLS, dan fleet separate-process PASS; ketiga harness opt-in multi-host (`GOTORCH_MM_CONFIG`, `GOTORCH_GATEWAY_WORKER_URL`, `FLEET_QUAL_TWOHOST_*`) SKIP bersih. Tidak ada perubahan kode: gap yang ditemukan adalah integrasi test/komposisi (harness collective memakai `AllowInsecure` tanpa field TLS, harness gateway opt-in tanpa mTLS/verifier sungguhan, tidak ada cmd server fleet — handler dipasang aplikasi di belakang TLS; tidak ada CRL/OCSP di `TLSConfig`) dan dicatat sebagai register G1–G7 milik T31.1–T31.7. Audit ini tidak menutup P21-008/P22-005/P27-008 dan tidak mengklaim multi-host.

### T31.1 — Independent-host test environment

- [ ] Provision at least two independently addressable physical hosts.
- [ ] Record host identity, OS/architecture, Go version, network topology, firewall rules, and clock assumptions.
- [x] Ensure tests do not route through loopback or silently fall back to same-host execution.
- [ ] Automate setup/teardown where safe and keep credentials outside the repository.
- [ ] Define repeatable test commands and retain redacted logs/artifacts.

**Evidence (2026-12-10, environment satu host):** discovery dan penguatan harness di [`../audit/TASK_31_AUDIT_T31.1.md`](../audit/TASK_31_AUDIT_T31.1.md). Host terkendali hanya satu (`humas`, Windows AMD64, Go 1.27.4, `10.10.2.93/20`); tetangga LAN bersama tidak ter-provisioning/terotorisasi sehingga provisioning Host B dicatat terbuka sebagai blocker eksternal pemilik environment, termasuk perbaikan Windows Time yang terukur mati pada discovery. Yang selesai: guard fail-closed anti-loopback pada ketiga harness opt-in (`TestMultiMachineAllReduce` kini juga mendukung mTLS dari config dan menolak peer/listen loopback serta plaintext tanpa opt-in eksplisit; `TestMultihostWorkerOptIn` mendukung client mTLS env, registrasi direktori terautentikasi token, dan pin revisi model dari env; `TestQualificationTwoHostOptIn` menolak URL loopback) dan pada skrip `gateway-multihost-verify.{ps1,sh}`, plus skrip baru `multihost-env-check.{ps1,sh}` (inventaris, status jam, TCP ketiga endpoint, penegakan sertifikat/config di luar repo, tanpa mencetak secret). Demonstrasi sesi ini: ketiga guard menolak loopback dengan FAIL yang dimaksudkan, tanpa env ketiganya SKIP bersih, suite terkait PASS, `go vet` bersih, env-check di host ini FAIL jujur (exit 1) karena endpoint/sinkron jam/direktori sertifikat memang belum ada. Perintah per-flow, aturan log teredaksi di luar repo, dan langkah teardown didefinisikan di audit §3; artefak run belum ada sampai Host B ter-provisioning. Butir provisioning, pencatatan lengkap, otomasi setup/teardown layanan, dan retensi artefak sengaja tetap `[ ]`.

### T31.2 — Remote worker security and transport

- [ ] Verify mutual authentication and peer identity on independent hosts.
- [ ] Verify certificate validation, expiry, rotation/revocation behavior, and trust configuration.
- [ ] Verify authorization for worker registration, control, and task execution.
- [ ] Test deadlines, cancellation, bounded payloads, replay/idempotency assumptions, and retry budgets.
- [ ] Verify secrets and sensitive payloads are not written to logs or error messages.

**Evidence kesiapan loopback (2026-12-10, bukan verifikasi independent-host):** audit di [`../audit/TASK_31_AUDIT_T31.2.md`](../audit/TASK_31_AUDIT_T31.2.md). Mutual TLS transport, penolakan konfigurasi tidak aman, otorisasi worker gateway/fleet, batas payload/deadline/dedupe/retry/idempotency, dan audit bebas-secret terverifikasi ulang pada subset test terkait (PASS). Yang baru sesi ini: test leaf kedaluwarsa ditolak dua arah (`TestTCPTransportMTLSExpiredCertificatesRejected`), rotasi CA+leaf dan penggantian trust bundle menolak kepercayaan lama serta memulihkan layanan (`TestTCPTransportMTLSRotationAndTrustReplacement` — mekanisme revokasi transport yang berlaku karena `TLSConfig` tidak memiliki CRL/OCSP), pemindaian expiry sertifikat pada `multihost-env-check.{ps1,sh}`, dan langkah negatif otorisasi pada harness gateway opt-in (registrasi salah kredensial, token valid untuk WorkerID lain, dan task bertoken salah) yang ter-rehearsal penuh PASS di loopback melawan proses anak worker test bertoken. Temuan desain yang dicatat apa adanya (F-T31.2-1): lapisan transport mengautentikasi kepemilikan sertifikat CA tepercaya sebelum membaca pesan, tetapi nilai identitas peer yang dikembalikan authenticator tidak diikat per koneksi/pesan ke `WorkerID` — model trust ini harus dinyatakan pada evidence independent-host, bukan diperbaiki diam-diam di subtask kualifikasi. Kelima butir T31.2 sengaja tetap `[ ]` karena redaksinya menuntut verifikasi pada independent hosts; runbook eksekusinya ada di audit §6 dan menunggu provisioning T31.1.

### T31.3 — Gateway and distributed inference integration

- [ ] Route a request from one host to a worker on another host using the declared worker/model identity.
- [ ] Verify model revision and capability matching before dispatch.
- [ ] Test streaming, backpressure, cancellation, timeout, and remote worker disconnect.
- [ ] Verify that gateway errors preserve request/worker context without leaking secrets.
- [ ] Record whether the tested flow is inference-only; do not infer distributed training support from it.

**Evidence kesiapan loopback (2026-12-10, bukan verifikasi independent-host):** audit di [`../audit/TASK_31_AUDIT_T31.3.md`](../audit/TASK_31_AUDIT_T31.3.md). Routing capability/revision (direktori terpin → ready → `Eligible` → dispatch), streaming dengan backpressure `streamPipe`, propagasi cancel, dan disconnect multi-proses terverifikasi ulang pada subset suite terkait (PASS). Yang baru pada harness opt-in sesi ini: langkah cancel di tengah stream yang mempropagasi lewat HTTP ke backend worker, negatif mismatch sebelum dispatch (model tak dikenal dan platform tak cocok → `ErrNoEligibleWorker`; revisi salah ditolak verifier pin), asersi error token-salah sebagai `ErrWorkerUnavailable` tanpa konten kredensial, mode slow-stream deterministik khusus anak worker test, dan deadline total harness 2 menit untuk model nyata — seluruhnya ter-rehearsal penuh PASS di loopback (terlabel bukan bukti kualifikasi). Batas yang dinyatakan di audit: protokol worker tidak mengekspos descriptor aktif sehingga kesamaan deklarasi router dengan model yang dimuat worker adalah tanggung jawab pencatatan operator (SHA model + revisi + platform Host B); backpressure jaringan nyata dan timeout slow-worker antar-host adalah langkah manual/terukur T31.6, bukan asersi harness. Alur gateway dinyatakan **inference-only** di header audit: tidak ada collective/DDP/state training/migrasi KV pada jalur ini, sehingga lulus T31.3 kelak tidak membuktikan T31.4. Kelima butir tetap `[ ]` menunggu run pada dua host fisik.

### T31.4 — Collective and distributed training qualification

- [ ] Run supported collectives across independent hosts with deterministic fixtures.
- [ ] Verify rank/world/run identity, collective ordering, shape/dtype agreement, and timeout behavior.
- [ ] Exercise DDP synchronization for a bounded model/workload if the implementation claims that scope.
- [ ] Test worker loss, network partition, slow worker, and collective cancellation.
- [ ] Verify checkpoint contents and resume consistency for the declared optimizer/model/training state.
- [x] Document unsupported elastic membership or coordinator behavior rather than implying it exists.

**Evidence kesiapan loopback (2026-12-10, bukan verifikasi independent-host):** audit di [`../audit/TASK_31_AUDIT_T31.4.md`](../audit/TASK_31_AUDIT_T31.4.md). Harness lintas-mesin tidak lagi memakai klien test khusus: kini menjalankan `NetworkCollectiveEngine` produksi untuk keenam operasi (Broadcast/AllReduce/AllGather/ReduceScatter/Reduce/Barrier) terhadap fixture deterministik, dengan config `workers` terurut-rank, `run_id`/`epoch`, dan `timeout_seconds` yang divalidasi; ditambah mode `ddp` yang memakai ulang fixture worker DDP berbobot sampel existing (barrier berkas diganti sinkronisasi kolektif pertama). Keduanya ter-rehearsal PASS sebagai dua OS process loopback terpisah dengan mTLS (collective steps=3; DDP 200 epoch kedua rank weight ≈2,01/bias ≈0,97) — terlabel rehearsal, bukan bukti kualifikasi. Ordering/sequence window, penolakan dtype/ukuran tak cocok antar-rank, timeout kolektif, fault-injection drop/delay/duplikat, disconnect DDP multi-proses, cancellation (termasuk `-tags stress`), dan validasi resume checkpoint (identitas/layout/membership epoch) terverifikasi ulang pada subset terkait (PASS). Batas format checkpoint dinyatakan di audit: payload float32 model+optimizer saja, tanpa RNG/scheduler/sampler state, sehingga klaim resume kelak dibatasi pada isi itu. Butir unsupported **dicentang** karena buktinya terverifikasi sesi ini pada dokumen publik (`DISTRIBUTED.md`: tanpa elastic resize/failover/quorum/exactly-once/FSDP-trainer) dan kode (`ShardRecoveryLimits.Validate` menolak elastic resize/missing-shard/replication; kolektif fail-fast dengan instance engine yang gagal tetap gagal); butir 1–5 tetap `[ ]` menunggu run dua host fisik.

### T31.5 — Fleet lifecycle and recovery

- [ ] Enroll and authenticate a remote worker.
- [ ] Verify desired-state reconciliation, drain, rollout, rollback, and worker removal where implemented.
- [ ] Test process crash, host loss, reconnect, stale worker lease, and duplicate enrollment.
- [ ] Verify idempotent control operations and bounded retries.
- [x] Record which recovery behaviors are automated and which require operator action.

**Evidence kesiapan loopback (2026-12-10, bukan verifikasi independent-host):** audit di [`../audit/TASK_31_AUDIT_T31.5.md`](../audit/TASK_31_AUDIT_T31.5.md). Enroll/reconcile/rollout/drain/rollback/retire lintas-proses, klasifikasi kegagalan (crash/partition/slow/unhealthy), permit recovery berbudget, ledger operasi idempoten, fencing basi, rotasi/revokasi kredensial, dan batas restart controller terverifikasi ulang pada subset suite terkait (PASS), di atas evidence lintas-OS WSL2 2026-12-09 yang sudah tercatat. Yang baru sesi ini: langkah duplicate enrollment pada `TestQualificationSeparateProcessFlow` (replay identik → 200 `already_enrolled` tanpa secret baru; request baru untuk instance aktif → 409), negatif autentikasi pada harness dua-host (tanpa kredensial dan token salah → 401; diagnostics 200 tanpa token di body) yang ter-rehearsal PASS melawan proses anak controller sungguhan, subseksi "Automated versus operator-required recovery" pada `FLEET_QUALIFICATION.md`, dan langkah duplicate-enroll eksplisit pada runbook publiknya. Butir otomatis-vs-operator **dicentang** berdasarkan pencatatan tersebut; butir 1–4 tetap `[ ]` menunggu lifecycle pada dua host fisik (T31.5 tidak mengubah status P27-008).

### T31.6 — Reliability, performance, and security evidence

- [ ] Measure network latency/throughput, request latency, collective duration, recovery time, and resource usage.
- [ ] Run repeated trials and report failures as well as successful runs.
- [ ] Test supported OS/network configurations without generalizing beyond the tested matrix.
- [ ] Review threat assumptions, firewall exposure, certificate handling, and operational procedures.
- [ ] Store logs and test artifacts with secrets and personal data removed.

**Evidence kesiapan pengukuran (2026-12-10, bukan pengukuran antar-host):** audit di [`../audit/TASK_31_AUDIT_T31.6.md`](../audit/TASK_31_AUDIT_T31.6.md). Ketiga harness kini mencetak baris ukuran terstruktur tanpa secret — `MM_MEASURE`/`MM_RESOURCE` (collective/DDP: operasi, step, payload lokal, wall, heap, goroutine), `GW_MEASURE` (chat/stream/embeddings: durasi, attempts/delta/vector, ukuran teks), dan `FLEET_MEASURE` (healthz/workers/diagnostics: durasi, status, ukuran body) — dan ketiganya terbukti terbit pada rehearsal loopback yang PASS sesi ini. Temuan pengukuran yang dicatat apa adanya: `call_us` per operasi collective bukan latensi jaringan karena peer mengirim lebih dulu pada urutan lockstep yang sama (nilai sesudah operasi pertama dapat mendekati nol), sehingga angka jaringan yang bermakna adalah wall total, operasi pertama, baseline ping, dan pengukuran scaling existing (`GOTORCH_DISTRIBUTED_SCALING=1` sesi ini: world 2 efficiency 0,9953 sync 2,01ms; world 4 0,9769 sync 3,67ms — loopback satu host). Protokol trial didefinisikan di audit §3: baseline env-check + ping 20 sampel, minimum 3 trial per alur dengan config identik, semua trial termasuk yang gagal dilaporkan dengan distribusi penuh (median/min/max, tanpa cherry-picking), recovery time dari timestamp operator, resource OS dicatat operator per host, matriks hanya berisi pasangan OS/jaringan yang benar-benar dijalankan, dan artefak mentah tinggal di direktori luar repo dengan hanya ringkasan teredaksi yang masuk repository. Review ancaman terkonsolidasi di audit §4 (identity kepemilikan sertifikat F-T31.2-1, tanpa CRL/OCSP, ketergantungan jam, port tetap antar-host, TLS termination fleet oleh aplikasi, penegakan kredensial di luar repo). Angka-angka sesi ini adalah loopback/rehearsal satu host (termasuk jeda buatan 2 detik pada stream rehearsal gateway) dan tidak boleh dikutip sebagai performa multi-host; kelima butir tetap `[ ]` menunggu trial pada dua host fisik.

### T31.7 — Close the existing qualification gates

- [ ] Close P21-008 only with separate-host gateway and remote-worker security evidence.
- [ ] Close P22-005 only with separate-host end-to-end runtime integration evidence.
- [ ] Close P27-008 only with separate-host fleet lifecycle evidence.
- [ ] Cite the P22-008 owner sign-off already recorded 2026-12-10 (`TASK.md` P22-008 `[x]`, commit `e6268d2`) at closure; do not re-obtain or re-open it. (Koreksi temuan T31.0: redaksi awal butir ini mengasumsikan sign-off belum ada.)
- [ ] Update TASK_17, TASK_18, TASK_23, TASK_25, and the canonical crosswalk consistently.

**Inventaris penutupan (2026-12-10):** audit di [`../audit/TASK_31_AUDIT_T31.7.md`](../audit/TASK_31_AUDIT_T31.7.md) memetakan syarat persis tiap gate terhadap evidence yang ada dan menyimpulkan **tidak ada gate yang dapat ditutup** tanpa run independent-host (loopback dan WSL2 satu-mesin tidak memenuhi syarat mana pun). Sinkronisasi dokumen yang dilakukan sesi ini tanpa mengubah status gate: crosswalk TASK_25 §3 diperbaiki (P22 5/8 → 7/8, total 83/89 → 85/89, empat gate terbuka; §6 TASK_25 sengaja tetap sebagai record historis T25.8), baris P22-008 pada crosswalk TASK.md §3.2 kini menyatakan sudah tutup dengan sign-off pemilik 2026-12-10, header TASK_18 diperbarui ke keadaan sebenarnya (hanya P22-005 terbuka; butir soak T18.4 tetap terpisah belum dicentang dan dicatat sebagai inkonsistensi residual pemilik TASK_18), dan pointer evidence T31 ditambahkan pada T17.7/T23.7. Sitasi sign-off P22-008 disiapkan di audit §3 (commit `e6268d2`) untuk dikutip apa adanya saat penutupan kelak. Audit §5 mendaftar edit flip mekanis per gate agar penutupan nanti tidak improvisasi. Kelima butir T31.7 tetap `[ ]` — butir terakhir sengaja tidak dicentang pada sinkronisasi persiapan ini karena yang dimaksud adalah sinkronisasi akhir pada penutupan gate.

## 4. Non-goals

- Treating loopback or same-host multi-process tests as physical multi-host proof.
- Claiming elastic cluster membership, automatic failover coordination, or exactly-once delivery without implementation and tests.
- Treating gateway inference as proof of distributed training.
- Adding cloud infrastructure or paid services as mandatory dependencies.
- Claiming production readiness beyond the exact tested topology and failure model.

## 5. Exit criteria

- Independent physical hosts communicate using the declared authenticated transport.
- Gateway and/or collective flows pass on the declared topology with repeatable evidence.
- Failure, timeout, cancellation, and recovery behavior match documented contracts.
- Fleet lifecycle claims are limited to exercised operations.
- P21-008, P22-005, and P27-008 are closed only with their own evidence; the P22-008 owner sign-off recorded 2026-12-10 is cited, not re-obtained.
- Public support and security documentation states the tested topology and remaining limitations.

## 6. Evidence record

Record host inventory (non-sensitive), topology, OS/architecture, Go version, commit SHA, certificates/trust method without secret material, commands, test run IDs, logs, network conditions, repeated-trial outcomes, and gate sign-off.

Committing this plan does not qualify distributed multi-host execution.
