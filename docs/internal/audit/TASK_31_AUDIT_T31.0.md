# Audit T31.0 — Mapping Distributed/Gateway/Fleet, Kelas Evidence, Topologi Minimum Separate-Host

Tanggal: 2026-12-10. Scope: T31.0 di `docs/internal/planning/TASK_31.md`
(P21-008, P22-005, P27-008). Audit ini catatan bukti; status tugas tetap
di `TASK.md` dan `TASK_31.md`. **Tidak ada perubahan kode pada subtask
ini** — semua celah yang ditemukan adalah integrasi/harness/komposisi
aplikasi milik T31.1–T31.5, bukan implementasi produksi baru.

## 1. Metode dan baseline sesi ini

Kode dibaca langsung pada commit
`bc1edcd5e7234db5f0bd785af5d6d7af11b65f83` (2026-12-10), branch `main`,
worktree bersih sebelum audit:

- `src/distributed` (31 file source ±8.900 baris, 46 file test):
  `identity.go`, `state.go`, `topology.go`, `worker.go`,
  `heartbeat_supervisor.go`, `transport.go`, `tcp_transport.go`,
  `tls_config.go`, `limits.go`, `collectives.go`,
  `network_collective_*.go`, `collective_executor.go`, `ddp_trainer*.go`,
  `gradient_sync.go`, `checkpoint.go`, `sharded_*.go`, `retry_policy.go`,
  `dedupe.go`.
- `src/gateway` (17 file source ±5.200 baris, 13 file test):
  `descriptor.go`, `workers.go`, `routing.go`, `dispatch.go`, `worker.go`,
  `security.go`, `streampipe.go`, `metrics.go`, `http.go`, `handlers.go`;
  executable `cmd/gateway`.
- `src/fleet` (27 file source ±6.000 baris, 17 file test): `fleet.go`,
  `bootstrap.go`, `enrollment*.go`, `deployment*.go`, `rollout*.go`,
  `drain.go`, `failure.go`, `recovery*.go`, `quarantine.go`, `control*.go`;
  klien operator `cmd/fleetctl`. Kontrak pendukung: `src/credential`,
  `src/identity`, `src/authz`, `src/audit`, `src/registry`.
- Dokumen gate: `TASK_17.md`, `TASK_18.md`, `TASK_23.md`, `TASK_25.md`,
  `docs/internal/audit/P21_VERIFICATION.md`,
  `docs/internal/audit/P27_VERIFICATION.md`,
  `docs/public/guides/FLEET_QUALIFICATION.md`, audit lama
  `TASK_7_AUDIT_T7.0.md` (baseline 2026-12-06; beberapa temuan
  transport/DDP di sana sudah ditutup subtask sesudahnya dan **tidak**
  disalin sebagai keadaan sekarang — lihat §2.2/§2.4).

Verifikasi baseline sesi ini (satu host fisik Windows AMD64, Go 1.27.4;
`go test -race` tidak dijalankan di host ini — CI Linux adalah sumber
kebenaran race):

| Perintah | Hasil |
|---|---|
| `go test ./src/distributed/ -run 'TestMultiProcessAllReduceOnOneMachine\|TestMultiProcessNetworkCollectives\|TestMultiProcessDDPWithNetworkEngine\|TestMultiProcessDDPNetworkTransport' -count=1 -v` | PASS (world 2 dan 3, loopback multi-proses) |
| `go test ./src/distributed/ -run 'TestMultiProcessDDPWeightedTLS\|TestTCPTransportMutualTLSIntegration\|TestTCPTransportRequiresSecureConfig' -count=1 -v` | PASS (DDP multi-proses di atas mTLS; penolakan konfigurasi tidak aman) |
| `go test ./src/distributed/ -run 'TestMultiMachine\|TestValidateMembership\|TestIdentity' -count=1 -v` | `TestMultiMachineAllReduce` **SKIP** bersih tanpa `GOTORCH_MM_CONFIG`; `TestMultiMachineConfigValidation` PASS |
| `go test ./src/gateway/ -run 'TestMultiprocessGatewayAndWorker\|TestMultiprocessMTLSWorkerProcess' -count=1 -v` | PASS (loopback multi-proses, termasuk mTLS antar-proses) |
| `go test ./src/gateway/ -run 'TestMultihostWorkerOptIn' -count=1 -v` | **SKIP** bersih tanpa `GOTORCH_GATEWAY_WORKER_URL` |
| `go test ./src/fleet/ -run 'TestQualificationSeparateProcessFlow\|TestQualificationMTLSClientCertRequired\|TestQualificationRevocationAndOversizeBody\|TestQualificationControllerRestartBoundedRecovery' -count=1 -v` | PASS (loopback multi-proses + kualifikasi keamanan) |
| `go test ./src/fleet/ -run 'TestQualificationTwoHostOptIn' -count=1 -v` | **SKIP** bersih tanpa `FLEET_QUAL_TWOHOST_URL/TOKEN` |

## 2. Mapping source + test per area

### 2.1 Identity, run/rank/world, lifecycle worker

| Kontrak | Source | Test representatif |
|---|---|---|
| `Identity{RunID, WorkerID, Rank, WorldSize, Epoch}`, `ValidateMembership` (snapshot lengkap, bebas duplikat rank/worker, run/epoch/world konsisten) | `src/distributed/identity.go`, `state.go` (`RunID`, `WorkerID`, `WorldID`) | `TestDistributedBoundaryLimitsAndIdentity`, `TestMembershipRankRemappingAndDuplicates`, `TestMembershipCoordinatorRestartAndStaleEpoch` |
| `Topology`/`Node`/`Worker`/`RankIdentity` (rank global, local rank, node) | `src/distributed/topology.go` | `TestNetworkedShardedStateWithTopology`, suite `topology` di `all_tests_test.go` |
| `WorkerManager` + `WorkerStatus`/transisi, `HeartbeatSupervisor` (satu goroutine berkala, menandai basi, tidak me-restart), `ResourceLimits` | `src/distributed/worker.go`, `heartbeat_supervisor.go`, `limits.go`, `observability.go` | `TestWorkerManagerHealthSnapshotAndObserver`, `TestWorkerManagerRejoinAndRemove`, `TestHeartbeatSupervisorDetectsStaleWorker`, `TestWorkerFailureDetectionLatency` |
| Jembatan identitas ke gateway: `WorkerIdentityFromDistributed` (hanya `WorkerID`; semantik rank/world sengaja tidak ikut), `DistributedPeerAuthenticator` | `src/gateway/descriptor.go`, `workers.go` | `TestDescriptorDigestAndDistributedIdentity`, `TestDirectoryRejectsUnverifiableAndUnauthenticated` |
| Identitas fleet adalah kosakata **berbeda**: cluster/group/worker-instance dengan desired generation + observed sequence (fencing). Rank/world tidak bocor ke control plane fleet (keputusan `TASK_23_AUDIT_T23.0.md` §2.1) | `src/fleet/fleet.go`, `store.go` | `TestStoreDesiredFencing`, `TestStoreObservedFencingAndTransitions` |

Kelas evidence tertinggi area ini: unit/in-process (validasi dan
transisi) dan loopback. Tidak ada kebutuhan kontrak identity baru untuk
T31.1–T31.7; yang kurang hanya pemakaian kontrak ini antar-host.

### 2.2 Transport dan keamanan

| Kontrak | Source | Test representatif |
|---|---|---|
| `Transport` interface + `Authenticator` interface (`AuthenticatePeer(ctx, peerAddr)`, `AuthenticateMessage`); `NoopTransport`/`NoopAuthenticator` hanya jalur lokal | `src/distributed/transport.go` | `TestNoopTransportCloseIsSafe`, `TestMessageDedupe` |
| `TCPTransport`: framing length-prefix, `Peers map[WorkerID]string`, antrean masuk berbatas, batas koneksi masuk (default 256), dial/write retry berbudget (`RetryPolicy`), timeout dari `ResourceLimits` | `src/distributed/tcp_transport.go`, `retry_policy.go` | `TestTCPTransportConcurrentSendFramesStayIntact`, `TestTCPTransportBoundsInboundConnections`, `TestTCPTransportRetriesTransientDialFailure`, `TestTCPTransportConfigValidate` |
| `TLSConfig`/`TLSPolicy` (Disabled/Optional/Required, min TLS 1.2), `LoadTLSConfigFromFiles` (Required + `RequireAndVerifyClientCert`), `BuildTLSConfig`, `VerifyCertificateChain`; `AllowInsecure` adalah opt-in eksplisit yang komentarnya melarang endpoint jaringan | `src/distributed/tls_config.go` | `TestTCPTransportRequiresSecureConfig` (plaintext, TLS optional, one-way, tanpa/noop authenticator, versi lama — semua ditolak), `TestTCPTransportMutualTLSIntegration`, `TestTCPTransportMutualTLSRejectsAnonymousClient`, `TestLoadTLSConfigFromFilesRoundTrip` |
| Gateway: `ServerTLSConfig`/`ClientTLSConfig` (min TLS 1.2, client CA → mTLS wajib-sertifikat), `cmd/gateway` menolak plaintext non-loopback tanpa flag TLS kecuali `-allow-plaintext` eksplisit | `src/gateway/security.go`, `cmd/gateway/main.go` | `TestTLSMagicConfigAndMTLSHandshake`, `TestMultiprocessMTLSWorkerProcess` |
| Fleet control-plane: handler tidak mengakhiri TLS sendiri; aplikasi wajib memasangnya di belakang TLS ter-autentikasi (dinyatakan di `FLEET_QUALIFICATION.md`) | `src/fleet/control.go` | `TestQualificationMTLSClientCertRequired` |

Fakta desain yang harus dinyatakan apa adanya di T31.2:
`TCPTransport` memanggil `AuthenticatePeer` dengan **alamat peer**
(string remote addr), bukan identitas sertifikat; satu-satunya
implementasi non-test yang dikapalkan adalah `NoopAuthenticator`.
Pengikatan identitas peer produksi (alamat jaringan → `WorkerID`,
di atas mTLS) adalah tanggung jawab aplikasi pemanggil — pada
kualifikasi authenticated loopback, test memakai
`explicitTestAuthenticator` khusus test (`tcp_tls_test.go`). Tidak ada
mekanisme CRL/OCSP di `TLSConfig` (tidak ditemukan di source).

### 2.3 Collective

| Kontrak | Source | Test representatif |
|---|---|---|
| `CollectiveEngine` simulasi in-process: Broadcast, AllReduce, AllGather, ReduceScatter | `src/distributed/collectives.go` | `TestNewCollectiveEngine`, `TestCollectiveEngineReduceAndBarrier` |
| `NetworkCollectiveEngine` atas `Transport`: serial+ordered, sequenceNumber dengan dedupe intake (`MessageDedupe` 4096, transport at-least-once), pending buffer berbatas, chunking, timeout `ResourceLimits`; AllReduce/ReduceScatter menjumlahkan (bukan rata-rata) | `src/distributed/network_collective_engine.go`, `network_collective_ops.go`, `network_collective_recv.go`, `network_collective_wire.go`, `dedupe.go` | `TestNetworkCollectiveLoopAllOps`, `TestCollectiveWireRoundTrip`, `TestNetworkCollectiveFaultInjection*` (delay/drop/duplicate/reorder), `TestNetworkDuplicateMessageDropped`, `TestPartialCollectiveTimesOut` |
| Harness multi-proses generik (re-exec test binary, barrier start file, mode allreduce/collectives/ddp/shard) | `src/distributed/multiprocess_harness_test.go`, `multiprocess_worker_test.go` | `TestMultiProcessNetworkCollectives`, `TestMultiProcessAllReduceOnOneMachine` |
| Harness opt-in lintas-mesin: **hanya AllReduce**, config JSON per rank (`GOTORCH_MM_CONFIG`) | `src/distributed/multimachine_test.go` | `TestMultiMachineConfigValidation` PASS; eksekusi SKIP tanpa env |

Celah integrasi (bukan implementasi baru): `mmConfig` tidak memiliki
field sertifikat/authenticator dan harness membangun transport dengan
`AllowInsecure: true` — pola aman sudah ada di `newMPTransport`
(`LoadTLSConfigFromFiles` + authenticator eksplisit, `AllowInsecure=false`
saat TLS). Harness lintas-mesin juga hanya menguji AllReduce; cakupan
Broadcast/AllGather/ReduceScatter antar-host di T31.4 membutuhkan
perluasan harness test-only mengikuti pola `mpCollectiveClient`
yang sama, bukan engine baru.

### 2.4 DDP, gradient sync, checkpoint, sharding

| Kontrak | Source | Test representatif |
|---|---|---|
| `DDPTrainer`: broadcast parameter dari root, sinkronisasi gradien `CollectiveExecutor`, agregasi loss; `GradientWeighting` world-average/sample-weighted/token-weighted terpisah dari semantik AllReduce mentah | `src/distributed/ddp_trainer.go`, `ddp_trainer_resources.go`, `gradient_sync.go` | `TestDDPTrainerEndToEnd`, `TestDDPTrainerSampleWeightedExactMath`, `TestGradientSynchronizerAllReduceAveragesGradients`, `TestDDPTrainerLossScaler*` |
| DDP multi-proses nyata: network engine, weighted convergence, **di atas mTLS**, worker disconnect terdeteksi gagal | `src/distributed/ddp_weighted_mp_test.go`, `ddp_network_mp_test.go` | `TestMultiProcessDDPWithNetworkEngine`, `TestMultiProcessDDPWeightedTLS` (PASS sesi ini), `TestMultiProcessDDPWeightedWorkerDisconnect` (suite existing, tidak dijalankan sesi ini) |
| `DistributedCheckpoint` v2 (trailer checksum SHA-256; v1 legacy terbaca), `CheckpointManager` per-rank + manifest, recovery dead-worker tervalidasi | `src/distributed/checkpoint.go`, `manifest.go` | `TestDistributedCheckpointV2RoundTrip`, `TestCheckpointChecksumRejectsCorruption`, `TestCheckpointManagerSaveWithManifestAndResume`, `TestRecoverFromDeadWorkerWithValidation` |
| Sharded state: `ShardedStateManager`/`NetworkedShardedState` + `ShardLayout` deterministik; batas recovery eksplisit (tanpa elastic resize/replikasi) | `src/distributed/sharded_*.go`, `shard_layout.go` | `TestNetworkedShardedStateGatherAndReduceScatter`, `TestMultiProcessShardedStateRoundTrip` |

Batas yang harus tetap tertulis di T31.4: payload parameter/optimizer
`DistributedCheckpoint` bertipe `[]float32` (model float64 menyempit ke
float32 pada jalur ini), dan format ini tidak membawa RNG/scheduler/
sampler state — klaim resume T31.4 dibatasi persis pada isi checkpoint
yang diuji. Operasi di area ini adalah simulasi/state in-process
kecuali jalur network engine/DDP di atas; tidak ada klaim FSDP/TP/PP
baru dari audit ini.

### 2.5 Gateway

| Komponen | Source | Test representatif |
|---|---|---|
| Direktori worker: `CapabilityDescriptor` schema 1 + `Digest()`, `Verifier` aplikasi wajib, lease heartbeat 15s, `ModelState` loading/ready/draining/unloaded terpisah dari liveness, `Eligible` deterministik | `src/gateway/descriptor.go`, `workers.go` | `TestDirectoryReadyGateSeparateFromLiveness`, `TestDirectoryLeaseHeartbeatExpiryAndSweep`, `TestDirectoryDescriptorValidationTable` |
| `Router`: kebijakan local-first/local-only/workers-only/least-loaded, antrean fair berbatas + deadline, reservasi slot/memori, retry/failover/idempotency per operasi, afinita sesi routing-level, drain/Stop; `WorkerExecutor` adalah titik adapter aplikasi | `src/gateway/routing.go`, `dispatch.go`, `affinity.go`, `batch.go` | `TestRouterLocalFirstPrefersLocalAndWorkersOnlySkips`, `TestRouterRetryPolicies`, `TestRouterIdempotencyPartitionedByTenant`, `TestSessionAffinityStickyDrainFailoverAndTTL` |
| Streaming: `streamPipe` berbatas (item+byte) dengan backpressure terukur, propagasi cancel/deadline/disconnect, restart hanya dengan izin eksplisit | `src/gateway/streampipe.go`, `stream.go`, `routing_stream_test.go` | `TestStreamPipeBackpressureSlowConsumer`, `TestStreamCancellationAndDeadlineReleaseWorker`, `TestStreamRestartExplicitPermissionOnly` |
| Protokol worker HTTP nyata: `HTTPWorkerExecutor` (JSON/SSE berbatas, token opsional, `*http.Client` pemanggil untuk TLS/mTLS), `NewWorkerHandler` (`/worker/chat\|stream\|embed`, token + limit body); kegagalan transport/korup/terpotong → `ErrWorkerUnavailable` (502) | `src/gateway/worker.go` | `TestHTTPWorkerExecutorRoundTrip`, `TestHTTPWorkerExecutorCorruptAndTruncated` |
| Keamanan klien/tenant: API-key hash + rotasi overlap, scopes, kuota limiter, ACL model tenant, audit tanpa payload; metrik router/worker di `/diagnostics` | `src/gateway/security.go`, `tenant.go`, `metrics.go` | `TestServerClientAuthScopesTenantACLQuotaAndAudit`, `TestWorkerUnauthorizedInjectionPaths`, `TestRouterMetricsAndDiagnostics` |
| Executable: `cmd/gateway` mode gateway menyajikan satu model GGUF **lokal**; mode `-worker` menyajikan protokol worker dengan flag TLS/mTLS | `cmd/gateway/main.go` | `cmd/gateway/main_test.go`; multi-proses di `src/gateway/multiprocess_test.go` |

Dua fakta integrasi penting dari pembacaan source:

1. **Tidak ada cmd yang me-wire `Router` → `HTTPWorkerExecutor`
   remote.** Mode non-worker `cmd/gateway` hanya melayani backend
   lokal. Jalur remote hanya dikomposisi di test
   (`TestMultihostWorkerOptIn` membangun `Directory`+`Router`+
   executor di proses pengujian). Kualifikasi T31.3 memakai harness
   opt-in itu (atau komposisi aplikasi setara) sebagai sisi router;
   sisi worker memakai `cmd/gateway -worker` sungguhan.
2. Harness opt-in saat ini memakai `Verifier` yang selalu lolos,
   `Directory` dengan authenticator `nil` (mode lokal dinyatakan),
   dan `HTTPWorkerExecutor` dengan client `nil` — yaitu **tanpa mTLS
   dan tanpa otorisasi registrasi remote**. Bukti mTLS gateway yang
   ada adalah `TestMultiprocessMTLSWorkerProcess` (loopback) dengan
   client TLS eksplisit. Memperluas harness opt-in dengan env
   berkas sertifikat + verifier/pegangan token sungguhan adalah
   pekerjaan test-only T31.2/T31.3.

### 2.6 Fleet lifecycle

| Komponen | Source | Test representatif |
|---|---|---|
| Kontrak desired/observed schema 1, lifecycle tertutup, fencing generation/sequence, `Plan` deterministik (idempotency key, deadline, retry budget) | `src/fleet/fleet.go`, `store.go`, `reconcile.go`, `validate.go` | `TestPlanDeterministicAndValidatesInputs`, `TestStoreDesiredFencing` |
| Bootstrap + `EnrollmentService` atas `credential.Manager` (binding worker/tenant/trust-domain, idempotensi requestID, rotasi anti-overlap, revoke operator), audit tanpa secret | `src/fleet/bootstrap.go`, `enrollment*.go`, `worker_auth.go` | `TestEnrollHappyPathAndAuthenticateWorker`, `TestEnrollRejectsUnauthorizedAndUnpermitted`, `TestRotateWorkerCredentialRejectsOldSecret`, `TestRevokeEnrollmentAndReenrollAfterRevoke` |
| Kapabilitas/readiness/placement terhadap manifest registry immutable; karantina eksplisit | `src/fleet/capability*.go`, `readiness.go`, `placement.go`, `quarantine.go` | `TestReconcileCompatibleAndEligible`, `TestEligibleWorkersFiltersStaleIncompatibleAndUnready`, `TestQuarantineRequiresExplicitClear` |
| Deployment berversi + tanda tangan Ed25519 atas digest manifest, preflight resources, apply transaksional + known-good, rollback | `src/fleet/deployment*.go` | `TestSignAndVerifyDeploymentSignature`, `TestApplyDeploymentTransactionalSuccess`, `TestRollbackToPreviousKnownGood` |
| `RolloutCoordinator.Step` (surge/unavailable berbatas), drain menghentikan admission lebih dulu, timeout drain eksplisit, gerbang `ReleaseResources` sesudah cleanup | `src/fleet/rollout*.go`, `drain.go` | `TestRolloutSurgeSequenceNeverDrainsBelowFloor`, `TestDrainLifecycleAndResourceReleaseGate`, `TestDrainTimeoutFailRemainingIsExplicit` |
| `ClassifyFailure` (crash/slow/partition/unhealthy_model/indeterminate dari bukti observer), permit `BeginRecovery` berbudget, ledger operasi idempoten | `src/fleet/failure.go`, `recovery*.go`, `operations.go` | `TestClassifyFailureDistinguishesKinds`, `TestBeginRecoveryBudgetIdempotencyAndCompletion`, `TestFailureEscalationQuarantinedAfterThreshold` |
| Control-plane HTTP `/fleet/v1` terpisah dari data-plane, action `fleet:*` per rute, body ≤1MiB, field tak dikenal ditolak; `cmd/fleetctl` mengambil token dari env (bukan argv), tanpa shell remote | `src/fleet/control*.go`, `cmd/fleetctl/main.go` | `TestControlEnrollAndInspectWorkers`, `TestControlDeployDrainReleaseRetireFlow`, `TestControlRotatedOutTokenRejected` |

Catatan integrasi: paket ini **tidak memiliki cmd server fleet**.
Yang dikapalkan adalah `ControlPlane.Handler()` (perpustakaan) dan
klien `cmd/fleetctl`; proses server pada bukti multi-proses adalah
mode anak test (`FLEET_QUAL_CHILD=1`). Kualifikasi T31.5 membutuhkan
komposisi aplikasi yang memasang handler itu di belakang TLS
ter-autentikasi pada host controller — pola child test adalah
presedennya, bukan implementasi baru. Record enrollment/deployment
referensi bersifat in-memory; batas restart ini sudah dinyatakan di
`FLEET_QUALIFICATION.md` dan harus diuji apa adanya di T31.5
(desired state hanya bertahan lewat store durable milik aplikasi).

## 3. Pembacaan ulang gate terbuka (TASK_17/18/23/25)

| Gate | Status di TASK.md | Evidence yang ada | Yang persis belum ada |
|---|---|---|---|
| P21-008 (TASK_17/T17.7) | `[ ]` | Loopback multi-proses + mTLS antar-proses PASS sesi ini; lintas-OS Windows↔guest WSL2 (chat/stream/embed + node-loss/recovery) tercatat 2026-12-09 di `P21_VERIFICATION.md`; skrip `.github/scripts/gateway-multihost-verify.{ps1,sh}` + harness opt-in ada | Eksekusi harness yang sama melawan worker di **mesin fisik kedua**, idealnya TLS/mTLS penuh (bukan token-saja), dengan pencatatan host/OS/Go per operasi |
| P22-005 (TASK_18/T18.3) | `[ ]` | Fault-injection lokal (`TestT18Gateway*`: worker loss, partition simulasi, slow stream, corrupted metadata, queue saturation), bukti loopback multi-proses, bukti lintas-OS yang sama dengan P21-008 | Perilaku gateway + failure recovery yang **independen** pada separate-host; tidak boleh mewarisi bukti P21 secara otomatis tanpa run-nya sendiri |
| P27-008 (TASK_23/T23.7, TASK_23 DoD) | `[ ]` | `TestQualificationSeparateProcessFlow` loopback penuh PASS; lintas-OS Windows↔WSL2 lifecycle penuh + node-loss/recovery controller tercatat 2026-12-09 di `P27_VERIFICATION.md`; runbook dua-host + matriks di `FLEET_QUALIFICATION.md` | Enroll/rollout/drain/rollback/partition/restart/recovery pada **dua mesin fisik**; harness dua-host opt-in yang ada hanya smoke `healthz` + list workers |
| P22-008 (TASK_18/T18.5) | `[x]` — **sudah ditutup 2026-12-10** dengan sign-off pemilik repo (commit `e6268d2`, tercatat di `TASK.md` P22-008) | Laporan + matriks + sign-off tercatat | Butir T31.7 TASK_31 yang masih berbunyi “obtain the owner sign-off required by P22-008” adalah **basi**; koreksi redaksi dicatat §5, penutupan teknis T31.7 cukup mengutip sign-off yang sudah ada |
| P24-008 | `[ ]` | Di luar scope TASK_31 (benchmark lintas-platform, pemilik TASK_20/TASK_25) | Tidak disentuh audit ini selain dicatat tetap terbuka |

Inkonsistensi dokumentasi turunan yang ditemukan (untuk direkonsiliasi
di T31.7, bukan diubah diam-diam di sini): header dan §3 `TASK_25.md`
masih menghitung 83/89 dengan enam gate termasuk P22-006/P22-008
(§6 `TASK_25.md` memang dinyatakan sebagai catatan historis per
T25.8 sehingga tidak diubah), dan baris “P22-008 — owner decision”
pada crosswalk `TASK.md` §3.2 belum menandai penutupan 2026-12-10.
`TASK.md:162` (85/89, empat gate) adalah angka kanonik saat ini.

## 4. Kelas evidence — pemisahan ketat

Definisi yang dipakai TASK_31 (selaras `TASK_7_AUDIT_T7.0.md` §3,
diperluas kelas VM/WSL2 yang sesudahnya terbukti untuk gateway/fleet):

| Kelas | Definisi | Di mana sudah terbukti | Di mana belum |
|---|---|---|---|
| **Unit / in-process** | Satu proses Go: validasi kontrak, simulasi collective, service fleet in-memory, `httptest` gateway | Semua suite `src/distributed`, `src/gateway`, `src/fleet` | — |
| **Loopback (satu proses/host, jaringan lokal)** | Listener `127.0.0.1`/`httptest` yang dilayani proses yang sama atau proses anak sehost sebagai server HTTP/TCP, termasuk handshake TLS/mTLS nyata | `TestTCPTransportMutualTLSIntegration`, suite TLS gateway, `TestQualificationMTLSClientCertRequired` | — |
| **Same-host multi-process** | OS process terpisah (test binary di-re-exec) di satu mesin/OS, komunikasi loopback antar-proses | Collective + DDP (termasuk TLS) §2.3–2.4; gateway chat/stream/node-loss `TestMultiprocess*`; fleet `TestQualificationSeparateProcessFlow` | — |
| **VM/WSL2 (lintas-OS, mesin fisik sama)** | Proses pada kernel/OS berbeda (guest WSL2) yang berbagi mesin fisik dan (pada run yang berhasil) loopback termirror | Gateway: `P21_VERIFICATION.md` (router guest → worker Windows, node-loss + recovery). Fleet: `P27_VERIFICATION.md` (lifecycle penuh via `fleetctl` dari Windows ke controller guest, kill + restart controller) | **Collective/DDP:** tidak ada catatan run WSL2 setara; harness lintas-mesin tidak pernah dijalankan di guest |
| **Independent physical hosts (E3)** | Dua mesin fisik berbeda, jaringan antar-mesin nyata, tanpa berbagi namespace/kernel | Tidak ada, untuk semua area | Seluruh T31.1–T31.7; harness opt-in ada (§5) tetapi tidak pernah lulus PASS yang tercatat pada topologi ini |

Aturan yang dipertahankan dari TASK_17/18/23 dan TASK_25 §2:
kelas yang lebih rendah tidak pernah menaikkan klaim kelas yang lebih
tinggi, dan tiap gate (`P21-008`, `P22-005`, `P27-008`, serta
collective/DDP di T31.4) membutuhkan evidence kelas tertinggi
**atas namanya sendiri**.

Harness opt-in yang siap dipakai kelas tertinggi (semua skip bersih
tanpa env, terverifikasi sesi ini):

| Harness | Env | Mencakup | Keterbatasan saat ini |
|---|---|---|---|
| `TestMultiMachineAllReduce` (`src/distributed/multimachine_test.go`) | `GOTORCH_MM_CONFIG` (JSON per rank) | AllReduce deterministik multi-step antar-peer | `AllowInsecure: true`; tanpa field TLS/auth; hanya AllReduce |
| `TestMultihostWorkerOptIn` (`src/gateway/multiprocess_test.go`) + skrip `gateway-multihost-verify.{ps1,sh}` | `GOTORCH_GATEWAY_WORKER_URL` (+ token/platform opsional) | Chat + stream + embeddings lewat `HTTPWorkerExecutor` | Verifier selalu-lolos, auth direktori `nil`, client HTTP `nil` (tanpa mTLS) |
| `TestQualificationTwoHostOptIn` (`src/fleet/qualification_test.go`) | `FLEET_QUAL_TWOHOST_URL`, `FLEET_QUAL_TWOHOST_TOKEN` | Smoke read-only: `healthz` + list workers ter-autentikasi | Bukan lifecycle; alur penuh adalah runbook `fleetctl` di `FLEET_QUALIFICATION.md` |

## 5. Gap register — pemilik: T31.1–T31.7 (tanpa duplikasi implementasi)

| # | Gap | Bukti | Aksi (test/integrasi saja) | Pemilik |
|---|---|---|---|---|
| G1 | Harness collective lintas-mesin plaintext-only | `multimachine_test.go` §2.3 | Tambah field cert/key/CA + authenticator eksplisit pada `mmConfig` mengikuti pola `newMPTransport`; perluas opcode ke Broadcast/AllGather/ReduceScatter mengikuti pola `mpCollectiveClient` | T31.1/T31.2/T31.4 |
| G2 | Harness gateway opt-in tidak membuktikan mTLS/otorisasi registrasi remote | §2.5 fakta 1–2 | Env berkas sertifikat untuk client mTLS (`ClientTLSConfig`), `Verifier` sungguhan (pin revisi/digest aplikasi), registrasi worker dengan token/authenticator gateway; sisi worker tetap `cmd/gateway -worker` | T31.2/T31.3 |
| G3 | Tidak ada cmd server fleet; handler wajib dipasang aplikasi di belakang TLS | §2.6 | Komposisi kualifikasi mengikuti pola child test `FLEET_QUAL_CHILD`, memasang `ControlPlane.Handler()` di `http.Server` TLS pada host controller; operator memakai `cmd/fleetctl` yang sudah ada | T31.1/T31.5 |
| G4 | Revokasi sertifikat tidak punya mekanisme CRL/OCSP di `TLSConfig`; `AuthenticatePeer` menerima alamat, bukan identitas sertifikat | §2.2 | T31.2 memutuskan dan menguji mekanisme yang dinyatakan: sertifikat umur-pendek + rotasi trust-bundle/restart untuk lapisan transport, dan revokasi kredensial aplikasi (fleet/gateway) yang berlaku segera; klaim “cert revocation” dibatasi persis pada mekanisme itu | T31.2 |
| G5 | `DistributedCheckpoint` float32-only dan tanpa RNG/scheduler/sampler state | §2.4 | T31.4 menguji save/resume persis pada isi format v2; dilarang mengklaim exact-resume training dari bukti ini | T31.4 |
| G6 | Harness fleet dua-host hanya smoke | §4 | T31.5 mengeksekusi runbook `FLEET_QUALIFICATION.md` langkah 3–5 dengan pencatatan per langkah; smoke check tetap sebagai gate awal, bukan bukti lifecycle | T31.5 |
| G7 | Butir `P22-008` pada T31.7 TASK_31 dan hitungan TASK_25 §3 basi | §3 | Koreksi redaksi TASK_31 (sign-off sudah tercatat 2026-12-10, cukup dikutip) dan rekonsiliasi silang di penutupan | T31.7 |

Tidak ditemukan kebutuhan package/transport/engine produksi baru.
Seluruh aksi di atas adalah harness test, komposisi aplikasi
kualifikasi, atau pencatatan evidence.

## 6. Topologi minimum untuk kualifikasi (T31.1/T31.2)

Rekomendasi minimum — **satu topologi yang dinyatakan**, bukan klaim
klaster umum. Klaim akhir yang boleh terbit di T31.7 dibatasi persis
pada pasangan host/OS/jaringan yang benar-benar dijalankan.

### 6.1 Host dan peran

Dua mesin fisik independen (bukan VM/WSL2/container di host yang sama),
berperan sebagai:

| Peran | Host A | Host B |
|---|---|---|
| OS (disarankan) | Windows AMD64 (target utama repo) | Linux AMD64 (target kompatibilitas) |
| Gateway | Sisi router: harness opt-in yang diperluas (G2) | `cmd/gateway -worker` + model fixture GGUF terpin (SHA-256 tercatat) |
| Fleet | Controller: komposisi `ControlPlane.Handler()` di belakang TLS (G3); operator `cmd/fleetctl` | Worker yang dilaporkan/dikelola: enroll dengan bootstrap secret out-of-band, report revision dengan kredensial worker |
| Distributed (T31.4) | Rank 0: harness collective/DDP | Rank 1: harness yang sama, `world=2` |

Pasangan OS terbalik atau sesama-Windows dapat diterima sebagai
topologi yang **dinyatakan**, tetapi klaimnya menyempit mengikuti
pasangan itu (mis. dua Windows tidak membuktikan host Linux). Host
ketiga tidak diperlukan untuk menutup gate mana pun di TASK_31
(world=2 cukup untuk collective/DDP yang diklaim); menambah host
adalah perluasan klaim, bukan syarat minimum.

### 6.2 Software dan fixture

- Commit SHA dan Go version identik di kedua host (baseline:
  `go1.27.4` sesuai `go.mod`), build `CGO_ENABLED=0`; catat
  `go version`, OS/arch, dan build tags per host.
- Gateway worker: satu model GGUF fixture kecil dengan tokenizer
  terikat metadata (syarat `cmd/gateway` existing), revision ID dan
  digest SHA-256 dicatat; descriptor platform disetel eksplisit ke
  platform Host B (`GOTORCH_GATEWAY_WORKER_PLATFORM`), bukan tebakan
  platform host router.
- DDP/collective: workload bounded deterministik (pola
  `TestMultiProcessDDPWeighted*` / harness G1), bukan training skala
  penuh.

### 6.3 Jaringan, jam, dan firewall

- LAN/VLAN privat kabel (≥1 GbE disarankan; bila Wi-Fi dipakai,
  dinyatakan sebagai batas dan angka throughput tidak digeneralisasi),
  MTU 1500, IP statis atau reservasi DHCP yang dicatat, nama host
  ter-resolve via DNS internal/`hosts` yang direkam.
- Port tetap per flow (contoh yang dipakai skrip existing):
  gateway worker `18741/tcp`, distributed rank listen `29500/tcp`
  (rank 0) dan `29501/tcp` (rank 1), fleet controller `8443/tcp`.
  Firewall hanya membuka port antar-kedua-host; uji loopback-fallback
  wajib membuktikan alamat peer yang tercatat adalah IP remote,
  bukan `127.0.0.1`.
- Kedua host tersinkron NTP; offset jam dicatat (target <5 detik,
  wajib < umur validitas terkecil yang dipakai). Baseline RTT antar-host
  dicatat sebelum run.
- Kemampuan injeksi kegagalan pada host uji: menghentikan proses
  secara paksa dan memblokir/membuka port firewall per flow
  (partisi). Penundaan jaringan (`netem` dsb.) adalah stretch,
  bukan syarat minimum.

### 6.4 Sertifikat dan kredensial (di luar repo)

- CA privat khusus kualifikasi dibuat di luar repo; satu sertifikat
  per host dengan SAN nama-host + IP, EKU server+client, umur pendek
  (mis. 30 hari, mencakup seluruh jendela run); CA bundle
  didistribusikan out-of-band. Private key, token, dan bootstrap
  secret hanya lewat env/file di luar repo, tidak pernah masuk log,
  artefak, atau perintah yang tercatat.
- Skenario keamanan T31.2 per mekanisme G4: handshake tanpa sertifikat
  klien dan dengan CA salah harus gagal; sertifikat kedaluwarsa
  ditolak; rotasi = terbitkan sertifikat pengganti + restart peer +
  koneksi pulih; pencabutan kepercayaan transport = ganti
  trust-bundle + restart; pencabutan kredensial aplikasi
  (fleet/gateway) berlaku segera tanpa restart. Masing-masing dicatat
  sebagai baris evidence terpisah — tidak ada klaim CRL/OCSP.

### 6.5 Pencatatan evidence per run (format T31.6)

Tanggal dan run ID; inventaris non-sensitif kedua host (hostname,
OS/arch, Go, CPU/RAM/NIC); SHA commit; topologi/port/firewall; metode
trust (tanpa material rahasia); perintah persis per host; hasil per
operasi termasuk kegagalan dan trial berulang; kondisi jaringan
(baseline RTT dan aksi injeksi); lokasi log teredaksi. Konsisten
dengan `TASK_31.md` §6 dan siap dikutip oleh P21-008/P22-005/P27-008
masing-masing.

## 7. Keputusan T31.0 dan batas klaim

- Mapping §2 adalah inventaris kanonik T31.0: area yang diklaim
  TASK_31 sudah terimplementasi dan teruji pada kelas evidence §4
  yang rendah; pekerjaan TASK_31 adalah evidence kelas tertinggi
  plus perbaikan harness/komposisi G1–G6.
- Topologi minimum §6 (dua host fisik, peran gabungan per host,
  world=2) disetujui sebagai definisi T31.1; klaim final dibatasi
  pada pasangan yang dijalankan.
- Selesainya T31.0 **tidak** menutup satu pun gate `P21-008`,
  `P22-005`, atau `P27-008`, dan tidak mengubah status `P22-008`
  yang sudah `[x]`. Multi-host tetap tidak diklaim sampai
  T31.1–T31.7 dijalankan pada topologi §6.
