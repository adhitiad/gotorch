# Audit T31.4 — Collective/DDP Readiness: Engine Produksi di Harness Lintas-Mesin, Rehearsal mTLS Dua-Proses, Batas yang Tidak Didukung

Tanggal: 2026-12-10. Scope: T31.4 di `docs/internal/planning/TASK_31.md`.
Mengikuti `TASK_31_AUDIT_T31.0.md` §2.3–2.4/§5 (G1) dan
`TASK_31_AUDIT_T31.1.md` §3 (config `GOTORCH_MM_CONFIG`).

**Hasil utama yang jujur: belum ada run collective/DDP antar-host
fisik.** Yang selesai sesi ini: harness lintas-mesin kini memakai
`NetworkCollectiveEngine` produksi untuk keenam operasi (sebelumnya
klien test khusus AllReduce) dan memperoleh mode DDP yang memakai
ulang fixture worker multi-proses yang sama — keduanya ter-rehearsal
penuh sebagai dua OS process loopback terpisah dengan mTLS, terlabel
bukan bukti kualifikasi. Satu butir T31.4 dicentang: dokumentasi
perilaku yang tidak didukung, yang memang sudah dinyatakan dokumen
publik dan kode dan diverifikasi ulang sesi ini (§6).

## 1. Perubahan harness sesi ini (`src/distributed/multimachine_test.go`)

- Loop kolektif tidak lagi memakai `newMPCollectiveClient`; ia
  membangun `NetworkCollectiveEngine` di atas `TCPTransport` yang
  sama (TLS dari T31.1) dan menjalankan per step berurutan:
  Broadcast (root berotasi), AllReduce, AllGather, ReduceScatter,
  Reduce (hanya root menerima), Barrier — dengan fixture
  deterministik `value(rank,step) = rank+1+0.5*step` dikali
  `(index+1)` dan toleransi `1e-9`, pola yang sama dengan
  `runMPNetworkWorker` loopback.
- Field config baru: `workers` terurut rank (wajib; `workers[rank]`
  harus sama dengan `self`, unik, konsisten dengan `peers`),
  `run_id`/`epoch` (default `multimachine-t31`/`1` bila kosong —
  operator kualifikasi wajib mengisinya identik di semua host),
  `timeout_seconds` (context total dan `CollectiveTimeout` engine;
  default 120), dan `vector` kini wajib habis dibagi `world_size`.
- Mode baru `mode:"ddp"`: memakai ulang worker fixture DDP
  multi-proses existing (`runMPDDPWeightedWorker`: model Linear
  1×1, data global `y=2x+1` untuk `x=0..6` terskala ×1000, shard
  tak seimbang 4/3 untuk world 2, SGD lr 0.01, weighting sampel,
  `SyncParameters` dari root 0). Penyesuaian lintas-host:
  alamat dial dari `workers`+`peers`+`listen` config, barrier
  berkas (ready/start) dilewati karena tidak ada filesystem bersama
  antar-host — sinkronisasi pertama adalah `SyncParameters` itu
  sendiri — dan `KillRank` eksplisit `-1`. Asersi: hasil worker
  `OK` dengan weight dalam ±0.35 dari 2 dan bias dalam ±0.5 dari 1
  (toleransi longgar; fixture konvergensi loopback 200 epoch
  memakai ±0.1/±0.15).
- Nama test tetap `TestMultiMachineAllReduce` agar skrip/runbook
  existing tidak berubah; log akhir kini menyebut
  `ops=6` atau ringkasan DDP per rank.

Rehearsal sesi ini (loopback, dua OS process terpisah, mTLS dengan
CA+leaf uji di TEMP, `allow_loopback:true` hanya untuk rehearsal):

- Collectives: `steps=3, vector=24, world=2` — kedua rank PASS
  (`multi-machine collectives lulus: ... ops=6`, ±0.02s per proses).
- DDP: `mode=ddp, steps=200` — kedua rank PASS dengan nilai akhir
  rank 0 `weight=2.00897 bias=0.973845`, rank 1 `weight=2.00559
  bias=0.972721`. Angka ini evidence rehearsal loopback terhadap
  fixture kecil, bukan klaim performa atau konvergensi umum.

## 2. Ordering, identity, shape/dtype, timeout

| Aspek | Kontrak existing | Evidence |
|---|---|---|
| Ordering | Operasi engine serial per rank; sequence monoton dengan window pending berbatas; pemanggil wajib memanggil operasi yang sama pada semua rank dengan urutan sama | `TestNetworkCollectiveBarrierAndOrderedSequence`, `TestNextMessagePendingBufferBoundedLookahead`, `TestCollectiveSequenceIsBounded` |
| Run/rank/world identity | Config engine membawa `Self/Rank/WorldSize/Workers/RunID/Epoch`; `ValidateMembership` menjamin snapshot lengkap bebas duplikat untuk satu run/epoch/world (`identity.go`) | `TestMembershipRankRemappingAndDuplicates`, `TestDistributedBoundaryLimitsAndIdentity`; config harness kini ikut divalidasi konsistensinya (§1) |
| Shape/dtype agreement | Hanya tensor 1-D; `validatePeerTensors` menolak dtype tak sama atau ukuran byte tak sama antar-rank dengan `ErrInvalidSerialization` sebelum reduksi; AllReduce/ReduceScatter/Reduce hanya float32/float64 | Loopback suite collective (subset PASS §7); langkah manual mismatch antar-host di §5 butir 3 |
| Timeout | `ResourceLimits.CollectiveTimeout` per operasi + context pemanggil; kolektif parsial gagal bounded | `TestPartialCollectiveTimesOut`, `TestNetworkCollectiveFaultInjectionDropCausesTimeout` |
| Kegagalan engine | Fail-fast: error pertama mengunci `failed` pada instance engine (`markFailed`/`stateError`), operasi berikut pada instance yang sama gagal segera — pemulihan berarti instance/run baru, bukan retry kolektif diam-diam | Pembacaan source `network_collective_engine.go:205-220`; konsisten dengan pernyataan publik di §6 |

## 3. DDP synchronization (bounded fixture)

- Jalur produksi: `DDPTrainerWithResources` + `GradientSynchronizer`
  di atas `NetworkCollectiveEngine`; bobot gradien dapat berupa
  rata-rata dunia maupun berbobot sampel/token terhadap total
  window berjalan — fixture harness memakai bobot sampel supaya
  shard tak seimbang tetap benar secara statistik.
- Loopback multi-proses existing (PASS sesi ini untuk subset
  terkait): konvergensi berbobot, DDP di atas mTLS mutual, dan
  disconnect worker.
- Klaim T31.4 untuk DDP dibatasi persis pada fixture bounded ini
  (model Linear 1×1, 7 sampel terpin, epoch dari config). Tidak ada
  klaim training model nyata, skala world besar, atau kecepatan
  konvergensi lintas jaringan; metriknya milik T31.6.

## 4. Worker loss, partition, slow worker, cancellation

| Skenario | Kontrak | Evidence loopback |
|---|---|---|
| Worker hilang (crash/kill) | Rank lain gagal lewat timeout kolektif; DDP `Train`/`SyncParameters` mengembalikan error, bukan menggantung | `TestMultiProcessDDPWeightedWorkerDisconnect` (PASS sesi ini, ±8s pada timeout 8s mode-kill), `TestDDPTrainerCollectiveFailureFailsFast` |
| Pesan hilang/delay/duplikat/reorder (partisi sesaat) | Drop menyebabkan timeout pada urutan itu; delay/duplikat ditoleransi dedupe intake; reorder dalam window diterima, di luar window gagal | `TestNetworkCollectiveFaultInjection*` (PASS sesi ini untuk subset drop dan delay-duplicate) |
| Slow worker | Tidak ada jalur khusus: efeknya memperlambat kolektif berikutnya atau timeout bila melampaui `CollectiveTimeout`; engine yang sudah timeout tetap failed (§2) | Mekanisme timeout di atas; langkah manual §5 |
| Cancellation | Context pemanggil dibatalkan → operasi berhenti dan instance engine gagal; cleanup loop kolektif terverifikasi pada stress cleanup | `TestStressCollectiveCancellationCleanup` (tag `stress`, PASS sesi ini), `TestDDPTrainerCancelledBeforeStart` |

Partition jaringan nyata antar-host dan slow-worker (jeda proses)
tidak dapat disimulasikan secara setara oleh loopback; keduanya
adalah langkah operator §5 dengan ekspektasi settle yang sama:
gagal bounded dalam `timeout_seconds`, bukan hang dan bukan sukses
parsial.

## 5. Checkpoint contents dan resume consistency

Isi yang benar-benar ada pada jalur distributed saat ini:

- `DistributedCheckpoint` v2: trailer checksum SHA-256 atas payload;
  field versi, run ID, epoch (world), world size, rank, batch,
  timestamp, dtype, `ModelParams []float32`, `OptimizerParams
  []float32`, metadata. **Parameter float64 menyempit ke float32
  pada format ini**, dan **tidak ada** RNG state, scheduler state,
  atau sampler/dataloader state di dalamnya.
- `CheckpointManager.SaveWithManifest`/`LoadForResume` + manifest
  v1: validasi run ID, world size, rank, membership epoch, strategi
  dan layout shard (mis. rank resume salah ditolak
  `ErrInvalidDistributedID`); `ValidateForResume` fail-closed pada
  versi tak dikenal. Bukti loopback/in-process sesi ini:
  `TestDistributedCheckpointV2RoundTrip`,
  `TestCheckpointManagerSaveWithManifestAndResume`,
  `TestRecoverFromDeadWorkerWithValidation`,
  `TestShardLayoutContract` PASS.
- `LoadAllShards` memuat semua shard satu direktori dengan
  konsistensi manifest lintas-rank; checkpoint terakhir yang korup
  menggagalkan seluruh load secara eksplisit (pernyataan publik,
  diuji suite fault-tolerance existing).

Artinya "resume consistency" yang dapat diklaim T31.4 kelak
terbatas pada: parameter model dan optimizer flat per rank yang
tersimpan, identitas/layout manifest yang cocok, dan batch/epoch
yang tercatat — bukan reproduksi ekor training yang bit-identik
(urutan sampel lanjutan dan state RNG/scheduler di luar format).
Komposisi lintas-host (setiap rank menyimpan di direktori host-nya,
operator mengumpulkan berkas checkpoint+manifest ke satu host
dengan hash tercatat, lalu `LoadAllShards`/resume divalidasi) belum
memiliki cmd pengangkut; langkahnya manual dan dicatat di §7.

## 6. Yang secara eksplisit TIDAK didukung (butir T31.4 terakhir — selesai)

Diverifikasi sesi ini pada kode dan dokumen publik
(`docs/public/guides/DISTRIBUTED.md`, terutama baris 32, 48, 78,
86, 88, 209–217, dan matriks 229–232):

- **Elastic membership / world resize**: tidak didukung.
  `ShardRecoveryLimits.Validate` menolak `ElasticWorldResize`,
  `MissingShardRecovery`, dan `Replication` dengan
  `errs.ErrUnsupportedOperation` (`shard_layout.go:169-170`);
  keanggotaan statis per run epoch, dan resume mensyaratkan world
  size, rank, layout, **dan** membership epoch yang sama.
- **Koordinator**: `WorkerManager` adalah primitif in-process, bukan
  layanan: tidak ada leader election, automatic failover, quorum
  reconfiguration, atau elastic resize. Restart koordinator berarti
  registrasi ulang ke `Membership`/`WorkerManager` baru di bawah
  `WorldID` yang sama — pemulihan otomatis oleh sistem tidak ada.
- **Deteksi kegagalan ≠ pemulihan**: `HeartbeatSupervisor` menandai
  `Failed` dan berhenti di situ (tidak pernah me-restart);
  `RecoverForRank`/`RescheduleFailedWorker` adalah primitif yang
  dipanggil pemanggil, bukan supervisor otomatis.
- **Failover kolektif**: kolektif fail-fast tanpa retry/replay pada
  lapisan engine (instance yang gagal tetap gagal, §2); retry
  berbudget hanya untuk operasi koordinator idempoten dan dial/
  tulis transport transien — bukan pengulangan operasi kolektif.
- **Exactly-once**: tidak diklaim. Transport bersifat at-least-once;
  engine membuang duplikat lewat `MessageDedupe`, tetapi urutan
  basi/di luar window tetap menggagalkan engine.
- **FSDP/TP/PP**: tidak diklaim. `ShardedStateManager` adalah
  referensi in-process; `NetworkedShardedState` adalah substrat
  gather/scatter berbatas (vektor float32, gather mematerialisasi
  state penuh dalam memori) — bukan trainer FSDP.
- **Restart deterministik multi-host penuh**: belum didemonstrasikan;
  membutuhkan orkestrasi eksternal (dokumen publik baris 217).

## 7. Runbook independent-host (T31.4 saat Host B tersedia)

1. Siapkan config per rank sesuai §1 (TLS terisi, `workers`
   terurut, `run_id`/`epoch` identik, `timeout_seconds` eksplisit
   mis. 120, `vector` habis dibagi world). Jalankan
   `TestMultiMachineAllReduce` di kedua host berurutan waktunya —
   kedua proses harus mulai dalam window `CollectiveTimeout`
   karena sinkronisasi pertama adalah kolektif itu sendiri.
2. Negatif mismatch: ubah `vector` di satu host (tetap habis dibagi
   world, mis. 24 → 48) → run harus gagal validasi pertukaran
   (`ErrInvalidSerialization`), bukan menghasilkan angka.
3. Worker loss: hentikan proses rank 1 di tengah `steps` panjang →
   rank 0 gagal bounded ≤ timeout; partisi: blokir port peer di
   firewall → perilaku sama; slow: jeda proses rank 1 (SIGSTOP)
   → timeout, lalu lanjutkan (SIGCONT) dan pastikan run baru
   dengan instance baru yang diperlukan (engine lama tetap
   failed).
4. DDP: `mode:"ddp", steps:200` pada config yang sama di kedua
   host → kedua log PASS dengan weight/bias tercatat.
5. Checkpoint: setelah langkah DDP/collective, simpan per-rank
   checkpoint+manifest dengan `CheckpointManager` dari komposisi
   operator, kumpulkan berkas ke satu host dengan SHA-256 tercatat,
   muat ulang dan cocokkan batch/epoch/layout/parameter terhadap
   nilai sebelum simpan. Korupkan satu salinan di direktori ekonom
   terpisah untuk membuktikan load gagal eksplisit bila dilakukan.

## 8. Status per butir T31.4

| Butir | Kesiapan sesi ini | Menunggu independent-host |
|---|---|---|
| Collectives lintas-host, fixture deterministik | Engine produksi keenam operasi di harness + rehearsal mTLS dua-proses PASS | Run §7.1 pada dua mesin fisik |
| Identity/ordering/shape-dtype agreement/timeout | Kontrak + suite loopback PASS (§2, §7) | Mismatch dan timeout pada jaringan nyata (§7.2–7.3) |
| DDP bounded | Mode `ddp` harness + rehearsal konvergen PASS; suite loopback PASS | Run §7.4 antar-host |
| Worker loss/partition/slow/cancel | Fail-fast + timeout + disconnect loopback PASS (§4) | Kill/partition/SIGSTOP antar-host (§7.3) |
| Checkpoint contents & resume | Isi dan validasi resume PASS loopback; batas format dinyatakan (§5) | Simpan–pindah–muat antar-host (§7.5) |
| Dokumentasikan yang tidak didukung | **Selesai** — §6, diverifikasi ke kode dan `DISTRIBUTED.md` | — (diulang ringkas pada penutupan T31.7) |

## 9. Verifikasi sesi ini

```text
go test ./src/distributed/ -run TestMultiMachine -count=1 -v
# TestMultiMachineConfigValidation PASS (kasus workers/vector/mode baru
# termasuk); eksekusi SKIP tanpa GOTORCH_MM_CONFIG.

# Rehearsal loopback dua proses (binary distributed.test, TLS on,
# allow_loopback hanya rehearsal): collectives steps=3 ops=6 PASS
# kedua rank; mode ddp steps=200 PASS kedua rank
# (weight 2.00897/2.00559, bias 0.973845/0.972721).

go test ./src/distributed/ -run 'TestMultiProcessDDPWeightedTLS|TestMultiProcessDDPWeightedWorkerDisconnect|TestMultiProcessNetworkCollectives|TestNetworkCollectiveFaultInjectionDropCausesTimeout|TestNetworkCollectiveFaultInjectionDelayAndDuplicate|TestCheckpointManagerSaveWithManifestAndResume|TestRecoverFromDeadWorkerWithValidation|TestDistributedCheckpointV2RoundTrip|TestMembershipCoordinatorRestartAndStaleEpoch|TestShardLayoutContract' -count=1 -v
# PASS semua.
go test -tags stress ./src/distributed/ -run TestStressCollectiveCancellationCleanup -count=1 -v
# PASS.
go test ./src/distributed/ -run 'TestDDPTrainerCancelledBeforeStart|TestDDPTrainerCollectiveFailureFailsFast' -count=1 -v
# PASS. go vet ./src/distributed/ bersih.
```

Tidak dijalankan: `go test -race` (CI Linux) dan seluruh run
antar-host. Suite penuh `src/distributed` juga dijalankan sesi ini
dan PASS (`-count=1`, menutup regresi loop engine dan mode DDP).

## 10. Batas klaim

Kesiapan T31.4 selesai pada tingkat harness + rehearsal loopback.
Kualifikasi collective/DDP lintas-host belum dimulai; klaim
produksi multi-node apa pun dilarang sebelum §7 dijalankan.
Butir dokumentasi unsupported pada §6 adalah satu-satunya butir
T31.4 yang dinyatakan selesai, karena buktinya adalah kode dan
dokumen publik yang sudah ada.
