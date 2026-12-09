# Audit T23.0 — Worker Identity, Registration, Heartbeat, Transport, Gateway State

Tanggal: 2026-12-09. Scope: audit sebelum model fleet topology dan
desired-state (P27-001 / T23.0). Audit ini adalah catatan bukti, bukan
roadmap baru; status tugas tetap di `TASK.md` dan `TASK_23.md`.

## 1. Metode

Kode yang dibaca langsung pada commit `671424a` (TASK_22 selesai),
branch `main`, worktree bersih:

- `src/distributed/identity.go`, `worker.go`, `heartbeat_supervisor.go`,
  `tls_config.go`, `tcp_transport.go`
- `src/gateway/descriptor.go`, `workers.go`, `worker.go`, `health.go`
- `src/credential/provider.go`, `src/identity`, `src/registry/model_manifest.go`,
  `src/registry/resolve.go`, `src/observability` (health states)
- Checklist dependensi: `TASK_10.md`, `TASK_13.md`, `TASK_17.md`,
  `TASK_19.md`, `TASK_21.md`, `TASK_22.md`, ADR-0015.

## 2. Temuan per kontrak eksisting

### 2.1 Identitas collective (`src/distributed`)

- `Identity{RunID, WorkerID, Rank, WorldSize, Epoch}` adalah identitas
  satu worker dalam satu run collective. `ValidateMembership` menjamin
  snapshot lengkap bebas duplikat per rank.
- `WorkerManager` mengelola registrasi/heartbeat per world dengan
  `WorkerStatus` unregistered/registering/registered/active/leaving/
  left/failed. `HeartbeatSupervisor` adalah satu goroutine berkala yang
  menandai worker basi; ia sengaja tidak me-restart worker.
- Semantiknya adalah membership training/collective, bukan topologi
  serving: tidak ada cluster, worker group, desired version, atau revisi
  deployment. Rank/world tidak boleh bocor ke control plane fleet.

### 2.2 Direktori serving (`src/gateway`)

- `CapabilityDescriptor` schema v1 mengiklankan worker/model/revision,
  arsitektur, tokenizer, quantization, operator, context limit, platform,
  memory budget, max concurrent, dan tasks. Descriptor adalah klaim;
  direktori hanya menerimanya setelah `Verifier` lolos.
- `Directory` menyimpan registrasi per (worker, model) in-memory dengan
  lease TTL default 15 detik dan `ModelState` loading/ready/draining/
  unloaded. Heartbeat segar tidak menjadikan worker eligible; hanya
  ready + lease segar yang menjadi gerbang routing (`Eligible`).
- Autentikasi worker tersedia lewat `WorkerAuthenticator`
  (`StaticTokenAuthenticator` lokal, `DistributedPeerAuthenticator`
  adaptasi `distributed.Authenticator`) dan mTLS di transport. Mode
  tanpa authenticator hanya untuk pemanggil lokal tepercaya.
- Ini adalah data-plane serving, bukan control plane lifecycle: tidak
  ada desired state, tidak ada generation, tidak ada revisi
  biner/konfigurasi, dan kunci direktorinya per model, bukan per instance
  fleet.

### 2.3 Transport dan kredensial

- `distributed` menyediakan TCP transport + helper TLS/mTLS dan
  `Authenticator`; gateway `HTTPWorkerExecutor` adalah executor HTTP
  JSON/SSE dengan bearer token opsional dan client TLS milik pemanggil.
- `src/credential` (TASK_22) sudah menyediakan issue/authenticate/
  rotate/revoke/expire scoped per subject/worker/tenant. Enrollment
  fleet (T23.1) harus memakai kontrak ini, bukan membuat provider baru.
- `src/identity` + `src/authz` menyediakan principal, resource, dan
  policy deny-by-default; `src/audit` menyediakan audit hash-chain.
  Semuanya dapat dipakai ulang oleh control-plane API (T23.6).

### 2.4 Registry artefak

- `registry.ModelManifest` schema v1 adalah manifest model immutable;
  `ResolveManifest` memeriksa kompatibilitas terhadap
  `RuntimeCapabilities` dengan hasil eksplisit compatible/unsupported/
  policy_rejected.
- Fleet memakai string revisi registry apa adanya di `Revision.Models`;
  fleet tidak menduplikasi digest, signature, atau resolusi alias.
  Rekonsiliasi kapabilitas terhadap manifest adalah T23.2, bukan T23.0.
- Status registry belum penuh: P23-008 (contoh/fuzz/platform/matrix)
  masih open, dan bukti native Linux untuk registry belum lengkap.
  Ini tidak memblokir model kontrak T23.0, tetapi memblokir klaim
  rollout produksi (T23.3/T23.4/T23.7).

### 2.5 Observability

- TASK_21 selesai: correlation ID, event taxonomy, dan health states
  (liveness/readiness/degraded/draining) sudah didefinisikan di
  `src/observability`. Fleet lifecycle state sengaja berbeda dari
  ketiganya (lihat §3) dan harus dipetakan ke sana di T23.2/T23.6,
  bukan menyatu diam-diam.

## 3. Celah yang ditutup T23.0

1. Tidak ada topologi cluster → worker group → worker instance pada
   lapisan control plane. `RunID` distributed dan kunci (worker, model)
   gateway tidak dapat menggantikannya tanpa mencampur semantik.
2. Tidak ada pemisahan desired vs observed state. Gateway registration
   adalah klaim yang diverifikasi, bukan keinginan operator;
   distributed membership adalah fakta collective, bukan target.
3. Tidak ada fencing: tidak ada generation desired monoton, tidak ada
   sequence observed per instance, tidak ada penolakan basi/konflik
   pada lapisan kontrak fleet.
4. Tidak ada kebijakan rekonsiliasi tertulis: ownership, idempotency,
   deadline, dan retry budget belum dinyatakan sebagai tipe yang dapat
   diuji.
5. Lifecycle terfragmentasi menjadi tiga kosakata (distributed
   WorkerStatus, gateway ModelState, observability health) dengan
   semantik berbeda. Fleet mendefinisikan kosakata keempat yang sempit
   (pending/active/draining/quarantined/failed/retired) dan memetakan
   secara eksplisit di tahap berikutnya, bukan memakai ulang salah satu.

## 4. Keputusan T23.0

- Paket baru `src/fleet` sebagai paket leaf (hanya bergantung pada
  `src/errs`): kontrak murni desired/observed state berversi skema 1,
  lifecycle tertutup dengan tabel transisi, store in-memory dengan
  fencing generation/sequence, dan `Plan` murni-deterministik yang
  menghasilkan aksi typed (`create_instance`, `update_instance`,
  `hold_instance`, `retire_instance`) dengan idempotency key stabil,
  deadline, dan retry budget dari `ReconcilePolicy` eksplisit.
- Fleet TIDAK menggantikan `gateway.Directory` atau
  `distributed.WorkerManager`; enrollment, apply deployment, drain
  eksekusi, dan wiring observed dari gateway/distributed adalah
  T23.1–T23.4. Store in-memory bukan persistensi; recovery lintas
  restart menuntut store durable di lapisan atas (T23.5).
- Batas skema v1 (maksimum 32 group, 256 replica/group, 32 model ref/
  revisi, 4096 aksi/observed per plan, percobaan ulang maksimum 32)
  adalah pagar input tak tepercaya. Menaikkannya memerlukan perubahan
  skema yang disengaja.
- ADR-0015 butir 5 sudah mengesahkan arah arsitektur ini; tidak ada ADR
  baru untuk T23.0.

## 5. Batas klaim

Selesainya T23.0 hanya membuktikan kontrak desired/observed state dapat
dinyatakan, divalidasi, difencing, dan direkonsiliasi sebagai rencana
tanpa multi-host. Ia tidak membuktikan enrollment, rollout, drain
eksekusi, atau dukungan multi-host; klaim tersebut tetap dilarang
sampai T23.1–T23.7 dan bukti separate-host masing-masing lulus.
