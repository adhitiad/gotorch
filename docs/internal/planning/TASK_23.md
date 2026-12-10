# TASK 23 — Worker Fleet Lifecycle & Deployment Orchestration

> **Status:** In progress (T23.0–T23.6 selesai; T23.7 parsial 2026-12-09 — bukti separate-host open, multi-host belum diklaim)
> **Target branch:** main
> **Target implementation phase:** P27
> **Dependencies:** TASK_10 CLI/developer tooling; TASK_13 production governance; TASK_17 gateway and worker protocol; TASK_19 artifact registry; TASK_21 observability; TASK_22 tenant policy; existing TASK_7/TASK_10 distributed identity and worker contracts.

## 1. Objective

Provide a Go-native control plane for registering, configuring, upgrading, draining, recovering and retiring GoTorch runtime workers across local processes and separate hosts. The control plane coordinates desired state through authenticated APIs; it does not become a general-purpose remote shell or a mandatory cluster platform.

## 2. Scope and non-goals

- Support a single-host deployment first, then prove multi-host behavior using separate machines.
- Use explicit desired/observed state and bounded reconciliation; do not infer health from registration alone.
- Keep worker execution and model serving available without a remote controller for supported local use cases.
- Do not require Kubernetes, Docker, a cloud provider or an external inference runtime.
- Optional deployment adapters may integrate with external schedulers, but core worker lifecycle semantics remain Go-native.
- Remote management must use authenticated, versioned RPC/API operations; arbitrary shell execution is out of scope.

## 3. Work breakdown

### T23.0 — Fleet topology and desired-state model

- [x] Audit current worker identity, registration, heartbeat, distributed transport and gateway state. (Bukti: `docs/internal/audit/TASK_23_AUDIT_T23.0.md`.)
- [x] Define cluster, worker group, worker instance, desired version, observed version and lifecycle state. (`src/fleet`: `DesiredState`/`ObservedState` schema v1, `Revision` biner/konfigurasi/model, lifecycle tertutup dengan tabel transisi.)
- [x] Specify reconciliation ownership, idempotency, deadlines and bounded retry policy. (`ReconcilePolicy` tervalidasi + `Plan` murni-deterministik dengan idempotency key stabil, deadline aksi, dan backoff terbatas tanpa overflow.)

**Acceptance:** desired and observed state are distinct, versioned and testable without a multi-host deployment.

### T23.1 — Worker bootstrap and secure enrollment

- [x] Define a minimal worker bootstrap configuration and enrollment flow. (`BootstrapConfig` + `ParseBootstrapConfig` terbatas di `src/fleet/bootstrap.go`; alur `EnrollmentService.Enroll`.)
- [x] Bind worker identity to authenticated credentials/certificates and an explicit trust domain. (Binding WorkerID+tenant+action `fleet:enroll` terhadap peta trust domain→tenant eksplisit; autentikasi peer sertifikat tetap milik lapisan transport aplikasi/gateway — lihat catatan T23.1.)
- [x] Support credential rotation, expiration and revocation through TASK_22 contracts. (`credential.Manager`: issue ber-TTL, `RotateWorkerCredential` menolak secret lama hasil rotasi, `RevokeEnrollment` dengan action operator `fleet:revoke`.)
- [x] Reject duplicate, stale or unauthorized enrollment attempts. (Duplikat aktif, generation basi, group tak diizinkan, trust domain tak dikenal, binding tak cocok, dan secret hasil rotasi gagal tertutup; requestID idempoten/konflik; semua percobaan diaudit tanpa secret.)

**Acceptance:** only an authenticated worker can join a permitted group, and enrollment is auditable.

### T23.2 — Capability, readiness and placement reconciliation

- [x] Reconcile reported model/runtime capabilities against immutable registry manifests. (`CapabilityReconciler.Reconcile` terhadap `registry.ModelManifest` immutable via `ResolveManifest` + pemeriksaan kuantisasi/required-ops/features fleet; revisi tak dikenal gagal tertutup.)
- [x] Separate process liveness, worker readiness, model readiness and draining state. (`ReadinessSnapshot` empat dimensi dengan model readiness per revisi; `Status` kompatibilitas terpisah dari `Eligible`.)
- [x] Place requests only on workers compatible with runtime, model revision, dtype, quantization and policy. (`EligibleWorkers`: verdict + query revisi/platform/konteks/memori/kuantisasi/operator/dtype + `PlacementPolicy` aplikasi; error policy membatalkan query.)
- [x] Quarantine workers with corrupt state or incompatible capability advertisements. (`QuarantineLedger`: tak kompatibel/korup/identity-mismatch tercatat, tidak pernah bersih otomatis, hanya lewat `Clear` eksplisit; stale dan readiness-gate tidak dikarantina.)

**Acceptance:** stale or incompatible workers are removed from eligible routing before they receive new work.

### T23.3 — Versioned deployment and configuration

- [x] Define signed/versioned deployment manifests for worker binary, runtime config and model revisions. (`DeploymentManifest` schema v1; signature Ed25519 atas digest kanonis payload, diverifikasi via `registry.TrustRoot`/`registry.Ed25519Verifier`; `SignDeploymentManifest` untuk operator.)
- [x] Validate platform, API compatibility and required resources before rollout. (Preflight Apply: API version didukung, platform sama, runtime >= minimum, memori/konteks memenuhi resources, revisi model dikenal ManifestSource.)
- [x] Apply configuration transactionally with a recorded previous-known-good revision. (Apply/Rollback menerbitkan DesiredState generation+1 sekali lewat fencing store; record hanya sesudah sukses; KnownGood latch saat ready; rollback eksplisit ke known-good terakhir.)
- [x] Keep secrets outside manifests and use scoped credential providers. (Manifest hanya mereferensikan revisi biner/konfigurasi/model; konfigurasi inline/secret gagal validasi token; isi konfigurasi diambil worker lewat scoped credential provider aplikasi/TASK_22.)

**Acceptance:** every worker reports the exact binary/config/model revision it is running; partial updates do not become ready.

### T23.4 — Rolling rollout, drain and shutdown

- [x] Implement bounded rolling update with max-unavailable/max-surge style controls. (`RolloutCoordinator.Step`: total ≤ replicas+surge, drain dibatasi floor replicas−unavailable; sekuens surge (unavailable=0) dan unavailable-tanpa-surge teruji sampai complete.)
- [x] Stop new admissions before draining active sessions and streaming requests. (`StartDrain` adalah titik berhenti admission; `Draining()` wajib digabung pemanggil ke `ReadinessSnapshot.Draining` sehingga placement T23.2 menyingkirkannya; sesi muncul sesudah complete ditolak.)
- [x] Define deadlines and explicit handling for requests that cannot finish before drain timeout. (`DrainTimeout` per policy dengan tindakan wajib eksplisit: `fail_remaining` mencatat TerminatedSessions+audit, atau `abort_drain` mengembalikan instance; tidak ada terminasi senyap.)
- [x] Release mapped model and KV-cache references only after session cleanup. (`ReleaseResources` menolak selain drain completed atau timeout-failed dengan SessionsCleaned terkonfirmasi; record pelepasan idempoten; unload/reset fisik oleh lapisan runtime sesudah gerbang lolos.)

**Acceptance:** rolling updates do not silently terminate accepted work or leak model/memory resources.

### T23.5 — Failure detection, recovery and quarantine

- [x] Distinguish worker crash, slow worker, network partition and unhealthy model state. (`ClassifyFailure`: crash hanya dari laporan proses mati; kesunyian remote = partition; slow butuh latensi > ambang selama sampel minimum; unloaded pada proses alive+ready = unhealthy_model; draining bukan kegagalan; sisanya indeterminate berbukti.)
- [x] Define retry budgets, re-registration and recovery checkpoints where safe. (`BeginRecovery` permit berbudget jendela geser + backoff + idempotency key, hanya untuk crash/unhealthy_model; checkpoint ResumeSafe dihitung fleet (persisted && tanpa sesi aktif), tak aman tidak dapat menerbitkan permit.)
- [x] Quarantine repeatedly failing workers and require explicit or policy-driven requalification. (Streak berurutan mencapai ambang mengeskalasi ke QuarantineLedger; bersih hanya lewat Requalify operatorApproved atau policy (streak sehat + vonis segar); laporan sehat biasa tidak membersihkan.)
- [x] Prevent duplicate side effects during worker retry and workflow resume. (Ledger operasi operationID+digest payload: duplikat kembali tanpa eksekusi ulang, konflik payload/hasil ditolak, hanya completed yang dieviksi; transport tetap at-least-once dan tidak ada klaim exactly-once.)

**Acceptance:** failure injection produces bounded recovery and does not claim exactly-once network delivery.

### T23.6 — Control-plane API and operator tooling

- [x] Provide authenticated APIs/CLI for inspect, enroll, configure, deploy, drain, rollback and retire. (HTTP `/fleet/v1` + `cmd/fleetctl`; enroll sekali-secret, retire wajib drain bersih + action fleet:revoke, drain-progress/release/rollback/requalify sebagai rute typed; tidak ada operasi shell.)
- [x] Add audit events, readiness views, rollout status and safe diagnostics. (Audit tetap di layanan fleet T23.1–T23.5 dan kini terekspos lewat diagnostics hitungan aman; worker views menggabungkan enrollment+karantina+drain; endpoint rollout status terpisah.)
- [x] Keep control-plane access separate from data-plane inference requests. (Mux control tidak memiliki rute inference; autentikasi memakai credential.Manager TASK_22 dengan action fleet:* per rute, secret hasil rotasi ditolak, badan ≤1MiB dan field tak dikenal ditolak.)
- [x] Document local standalone operation and external scheduler adapter boundaries. (Halaman usage fleet + cmd/fleetctl 4 bahasa dan catatan audit T23.6: standalone tanpa controller tetap sah; scheduler eksternal adalah adapter opsional di sekeliling interface layanan yang sama.)

**Acceptance:** operators can manage workers without direct shell access to remote hosts or a mandatory hosted platform.

### T23.7 — Multi-host, security and recovery qualification

- [ ] Test separate-host enroll, rollout, drain, rollback, partition, restart and recovery. (Parsial: alur penuh yang sama terverifikasi lintas proses OS terpisah di loopback (`TestQualificationSeparateProcessFlow`) dan harness opt-in dua-host + runbook ada; eksekusi di dua mesin berbeda belum dijalankan — item tetap open. Pembaruan T31.5 2026-12-10: duplicate enrollment lintas-proses dan negatif autentikasi harness dua-host ter-rehearsal loopback, tabel otomatis-vs-operator pada `FLEET_QUALIFICATION.md`; lihat `TASK_31_AUDIT_T31.5.md` — item tetap open.)
- [x] Verify Windows AMD64, Linux AMD64 and Linux ARM64 worker compatibility where supported. (Test native Windows AMD64 lokal; cross-build `CGO_ENABLED=0` tiga target untuk `src/fleet` + `cmd/fleetctl`; eksekusi native Linux via matriks CI yang sudah ada sebagai sumber kebenaran.)
- [x] Test mTLS/credential revocation, stale messages, replay, queue saturation and controller restart. (mTLS sertifikat-wajib, revokasi→401, fencing stale, replay enroll/operasi idempoten, body >1MiB→413 dan ledger penuh in-progress gagal tertutup, restart controller dengan batas recovery terdokumentasi — semuanya teruji pada suite fleet/fleetctl.)
- [x] Publish supported topology, failure and recovery matrices. (`docs/public/guides/FLEET_QUALIFICATION.md` dengan level bukti, matriks topologi/kegagalan/recovery/keamanan/platform, dan status multi-host yang dinyatakan belum terverifikasi.)

**Acceptance:** multi-host support is claimed only after separate-machine tests pass with reproducible evidence.

## 4. Dependencies and downstream mapping

This workstream builds on the serving gateway rather than replacing it. The registry supplies immutable artifacts, observability exposes lifecycle state, tenant governance supplies identity and budgets, and the controller reconciles worker state through authenticated bounded messages.

## 5. Definition of Done

- [x] Worker lifecycle and desired-state contracts are versioned and documented.
- [x] Secure enrollment, readiness, capability reconciliation and quarantine work end to end. (Rantai fleet end-to-end termasuk lintas proses loopback; konsumsi verdict oleh router gateway adalah wiring aplikasi di luar paket ini.)
- [x] Deployments are versioned, transactional, drain-aware and rollback-capable.
- [x] Failures and controller restarts have bounded, tested recovery semantics. (Batas restart in-memory dinyatakan dan teruji; persistensi milik aplikasi.)
- [ ] Separate-host qualification evidence exists before multi-host support is advertised. (Belum ada bukti mesin terpisah; dukungan multi-host secara eksplisit TIDAK diklaim di panduan kualifikasi.)
- [x] Local serving remains usable without a mandatory controller or external orchestrator.

**Guardrail:** orchestration is not permission to execute arbitrary commands on worker hosts. Control-plane operations must be typed, authenticated, auditable and narrowly scoped.
