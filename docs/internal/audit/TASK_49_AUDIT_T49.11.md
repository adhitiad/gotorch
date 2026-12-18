# TASK_49 T49.11 — Memory Mapping, Off-Heap Storage and Model Residency (Audit & Plan)

> **Status:** In Progress — audit read-only selesai; penutupan gap belum diimplementasikan. T49.11 tidak menunggu gate T48.5.
> **Prioritas:** P0
> **Tanggal:** 2026-12-17
> **Aturan keras:** reuse TASK_15/TASK_18 — dilarang subsistem mmap/allocator paralel. Tidak ada jalur mapped/off-heap boleh disebut zero-copy tanpa bukti terukur per operasi.

## 1. Yang SUDAH ada (reuse wajib, jangan dibangun ulang)

### 1.1 Storage layer (`src/storage`) — lengkap untuk subset read-only

| Komponen | File | Fakta terverifikasi dari kode |
|---|---|---|
| `Storage` + `DirectAccess` | `storage.go:32-49` | `DirectBytes()` adalah fast-path opsional; storage heap/file yang mendukungnya boleh dipinjam langsung oleh kernel selama panggilan sinkron |
| Mmap windows | `mmap_windows.go` | `MmapReadOnly`/`MmapReadOnlyRegion`, `ReadAt` dari view, `WriteAt` ditolak, `Retain`/`Release` refcounted, validasi rentang |
| Mmap linux | `mmap_linux.go` | Pasangan Linux dari yang di atas |
| Mmap other | `mmap_other.go` | Ditolak eksplisit `ErrUnsupportedBackend` — fallback yang jujur, bukan diam-diam |
| File fallback | `file_storage.go` `OpenFileReadOnly`, `OpenReadOnlyStorage(ctx, path, preferMmap)` | preferMmap=false atau mmap gagal → file `ReadAt`; region via `BoundedReaderAt` (`bounded_reader.go`) |
| Lazy storage | `lazy.go` (`NewLazyStorage`, `LazyAllocator`, `LazyMaterialized`) | Materialisasi sekali pada akses pertama, publikasi aman happens-before, ukuran diverifikasi terhadap `size` |
| Stats global | `stats.go` | `OpenMappings`, `MappedBytes`, `OutstandingHandles` (atomik) — hanya mmap/file-backed; heap/pool/arena sengaja tidak dihitung |
| RSS best-effort | `resident_linux.go` (`/proc/self/statm`), `resident_windows.go`, `resident_other.go` (error eksplisit) | "Measured" hanya diartikan sebatas ini — lihat §3 |

### 1.2 Residency (`src/storage/residency.go`) — pemilik immutable yang benar

- `Residency{base, closed, closing, acquired}`: `Acquire()` mengembalikan handle `Retain()` independen per sesi; pemanggil **wajib** `Release` handle-nya sendiri.
- `Close()`: menandai closed di bawah lock, melepas base **di luar lock**; handle yang sudah di-Acquire tetap valid sampai pemiliknya melepas. Bila `Release` gagal, base dipertahankan khusus untuk retry Close — handle mati tidak pernah dihidupkan kembali, `Acquire` tetap ditolak.
- `OpenResidency(ctx, path, preferMmap)`: kegagalan konstruksi melepas storage yang baru dibuka (tidak bocor).
- `Stats()`: name/closed/acquired/size — **estimated/accounting**, bukan RSS terukur.

### 1.3 Materialization cache + budget (`src/inference/gguf_tensor_source*.go`)

| Mekanisme | Fakta |
|---|---|
| `TensorMaterializationCache` | Entry refcounted; entry aktif **tidak pernah** dievict; `Trim()`/`evictIdleLocked()` hanya menyentuh idle; urutan idle FIFO |
| Budget idle | `TensorMaterializationCacheConfig.Budget` (default kategori `MemoryCache`): reservasi **saat entry menjadi idle**; reservasi gagal ⇒ entry ditutup (retensi idle dibatasi reservoir budget) |
| Reservasi di luar lock | Reserve dipanggil di luar `c.mu` karena policy queue pada Budget dapat memblokir (`gguf_tensor_source.go:269`) |
| Lazy GGUF | `TestGGUFLoadLazyDefersMaterializationUntilForward`, `...PrefetchSequential...`, `...ParamsAreReadOnly` — materialisasi tepat pada akses kernel pertama (mode lazy), eager saat bind/prefetch |

### 1.4 Lifecycle model GGUF (`gguf_model_part5.go`, `model_runtime.go`)

- `AcquireSession`/`ReleaseSession`: refcount sesi aktif; `Close` **ditolak** bila masih ada sesi aktif (bukan force-close di bawah sesi yang berjalan).
- `Close` berurutan dan best-effort lengkap: matCache (Release prefetched → Trim) → model → file → residency → registry (bila owned) → budget reservations (urutan mundur), mengembalikan error pertama tetapi tetap melanjutkan pelepasan sisanya.
- Kegagalan load membersihkan berurutan: `LoadGGUFModelReadOnly` menutup file+residency pada setiap jalur error (`gguf_model.go:150-164`).
- `ModelRuntime.Unload` adalah alias Close (semantik lifecycle, bukan jalur unload kedua).
- Tes lifecycle/budget yang sudah ada: `TestGGUFLoadOOMSimulationQueueTimeoutNoLeak`, `...FailureAfterReservationReleasesBudget`, `...LoadCancelledContextNoLeak`, `TestModelSessionInferFailureAndCancelReleaseBudget`, `TestGGUFGenerateCancelledContextLeavesNoBudgetResidue`.

## 2. Lifecycle terdefinisi hari ini (butir 3 — sudah sebagian besar ada)

```
load (OpenResidency + parse; lazy: materialisasi ditunda)
  → publish (LoadedModel siap; sesi boleh AcquireSession)
  → active-use (Forward meminjam sesi; Acquire/Release berpasangan)
  → unload (Close DITOLAK selama sesi aktif; setelah nol sesi:
            matCache → model → file → residency → registry → budgetRes)
  → eviction (hanya idle: Trim/evictIdleLocked; entry aktif tidak disentuh)
  → shutdown (Close idempoten; residency Acquire setelah close ditolak)
```

**Kontrak publish non-GGUF (HF Safetensors builder) — ditetapkan 2026-12-18:**
- Jalur ini **eager**: tidak ada residency/mmap yang dimiliki model, jadi tidak ada lifecycle handle mmap; setiap shard dibuka-dibaca-ditutup saat membaca tensor.
- `publish` hanya terjadi bila seluruh tahap sukses: model dikembalikan hanya setelah semua tensor dipetakan, dikonversi, dan dibind. Pada error/cancel: model nil, reservasi budget dilepas, dan `CheckpointIndexResolution` boleh tetap dikembalikan.
- Setelah `Close` (atau setelah error), `storage.Stats()` kembali tepat ke baseline: `TestCheckpointLoadReleasesStorageHandles` (sukses dan gagal), melengkapi `TestCheckpointMemoryBudgetAdmission`, `...QueueCancellation`, `...CancellationDuringConversion`, dan `TestCheckpointRepeatedAndConcurrentLoads`.
- Pemicu eviction dari lifecycle KV: **ditutup** oleh R3 (`ReleaseSession` → Trim idle), dengan tes yang membuktikan entry aktif tidak pernah dievict.

## 3. Gap analysis (butir 2, 4, 5)

| # | Gap | Keadaan sekarang | Penutup yang dibenarkan |
|---|---|---|---|
| R1 | **Duplikasi copy masih ada di jalur non-mmap** | **Dievaluasi 2026-12-18.** `LoadSafetensorsWeights` melakukan tepat satu materialisasi per tensor (`file.Tensor` → owned → `StateDict.Put`); tidak ada copy kedua yang dapat dihapus tanpa tensor view ber-lifetime pinjaman atas storage mmap milik model. Bukti terukur: pada fixture yang sama, jalur eager mengalokasikan ~140 KB/op sementara mapped bytes ~2,5 KB/op (≈56×; lazy ~103 KB/op) — materialisasi adalah biayanya. `index.TotalSize` adalah batas atas bytes copied (tidak ada penghitung copy terpisah). | **Tidak diubah**: pengurangan copy mensyaratkan redesign ownership borrow (aturan `.agent/rules/02-tensor-memory.md`) dan belum ada bukti lifecycle-safe. Jalur tetap dinyatakan **eager**, tanpa klaim zero-copy. |
| R2 | **Measured vs estimated residency belum dipisahkan dalam satu laporan** | Tersedia terpisah-pisah: `storage.Stats()` (mapped bytes/handles, estimated dari accounting), `Residency.Stats()` (size+acquired), `ResidentBytes()` (RSS proses best-effort, platform lain error) | Satu snapshot laporan per model-load yang memisahkan dua kelompok itu secara eksplisit; tidak ada rata-rata/campuran. Benchmark butir 2 diukur per kelompok |
| R3 | **Pemicu eviction dari lifecycle KV belum ter-wire** | **SELESAI (2026-12-18):** `ggufLoadedModel.ReleaseSession` memangkas entry idle (`TrimIdleCache`) hanya saat sesi terakhir selesai, di luar `sessionMu`. Tes `TestReleaseSessionTrimsOnlyIdleMaterialization` membuktikan entry aktif/KV sesi berjalan tidak pernah dievict, idle dipangkas, dan underflow ditolak (3× lulus). | Wire pemicu pada satu titik lifecycle yang terdefinisi (§2) dengan tes: evict tidak pernah menyentuh entry aktif/KV sesi yang sedang jalan |
| R4 | **Budget per-model vs proses belum seragam** | **Dievaluasi 2026-12-18:** jalur yang menerima `MemoryBudget` menegakkan reservasi sebelum materialisasi (`TestCheckpointMemoryBudgetAdmission`: kurang 1 byte ditolak dan seluruh reservasi dilepas; budget pas diterima lalu usage 0; admission skeleton). Jalur **tanpa** Budget tetap terbatas: estimasi materialisasi dibandingkan dengan `MaxMaterializedBytes` atau `LoadLimits.MaxTotalBytes` sebelum model diterbitkan (`TestCheckpointBoundedWithoutBudget` → `ResourceLimitError checkpoint_materialized_bytes`). Jalur heap non-opt-in yang lain tetap tak terbudget dan dinyatakan jujur di KNOWN_LIMITATIONS. | Penegakan sebelum materialisasi wajib untuk jalur yang menerima Budget; jalur tanpa Budget tetap dibatasi ukuran file + limits parser — jangan klaim penegakan proses menyeluruh |
| R5 | Platform: `ResidentBytes` windows best-effort, other error | **SELESAI (2026-12-18):** matriks dicatat apa adanya dan dipin tes `TestResidentBytesPlatformContract` + `TestMappedStorageFallsBackToFileReader`. Linux = `/proc/self/statm` (terukur), Windows = best-effort (di host ini error eksplisit `unsupported backend`, tidak dilaporkan sebagai angka), platform lain = `ErrUnsupportedBackend` eksplisit; preferensi mmap di platform tak didukung jatuh ke file `ReadAt` dan isi terbaca benar. | Matrix platform dicatat apa adanya; "measured" di windows tidak boleh disajikan setara Linux tanpa catatan |
| R6 | Race/cancel pada jalur close konkuren | **SELESAI (2026-12-18):** `TestSessionCloseConcurrentNoLeak` menjalankan 4 sesi aktif bersamaan, memanggil Close di tengah ⇒ ditolak `ErrInvalidState`, lalu setelah semua sesi dilepas Close sukses dan `storage.Stats()` kembali persis ke baseline. Lulus deterministik 3×. | Tes race deterministik: N sesi forward + Close bersamaan ⇒ Close ditolak selama sesi aktif, sukses setelah nol, tidak ada handle bocor (`storage.Stats()` kembali ke baseline) |

## 4. Benchmark residency per jalur (butir 2) — 2026-12-18

**Laporan tunggal measured-vs-estimated (R2):** `storage.SnapshotResidency()` mengembalikan `ResidencyReportSnapshot` yang memisahkan kelompok TERUKUR (`ResidentBytes` + `ResidentAvailable`, best-effort per platform) dari ESTIMASI/accounting (`MappedBytes`, `OpenMappings`, `OutstandingHandles`, `Residencies`). Tes: `TestSnapshotResidencySeparatesMeasuredAndEstimated` (tidak pernah mengisi angka terukur dengan estimasi).

**Seri `BenchmarkGGUFLoadResidency`** (fixture minimal, `-benchtime=20x -count=1`, Windows AMD64):

| Jalur | ns/op | peak heap | B/op | allocs | mapped-bytes (est) | open-mappings | handles (est) | resident (measured) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| mmap/eager | ~1.841.720 | ~3,96 MB | 139.953 | 2.719 | 2.496 | 1 | 2 | tidak tersedia di host ini |
| mmap/lazy | **~1.482.290** | **~3,16 MB** | **102.864** | 1.871 | 2.496 | 1 | 2 | tidak tersedia |
| file/eager | ~2.164.295 | ~3,96 MB | 140.136 | 2.720 | 0 | 0 | 2 | tidak tersedia |
| file/lazy | ~1.905.785 | ~3,18 MB | 103.048 | 1.872 | 0 | 0 | 2 | tidak tersedia |

Temuan: lazy lebih cepat dan lebih hemat memori daripada eager di kedua jalur; mmap lebih cepat daripada file fallback; setelah Close, `storage.Stats()` kembali tepat ke baseline di setiap jalur (steady-state = tidak ada handle tertinggal). **Resident memory tidak tersedia sebagai angka terukur di host Windows ini** (`ResidentAvailable=false`), jadi tidak diisi dengan estimasi. **Bytes copied tidak diinstrumentasi**; `B/op` adalah proxy alokasi, bukan penghitung copy, dan tidak ada klaim zero-copy yang dibuat.

## 5. Acceptance checklist (tetap terbuka)

- [ ] Lifecycle + accounting bounded, cross-platform tested, race-safe — fondasi dan tes lifecycle/budget ada (§1.4); tes race Close-konkuren (R6) kini ada dan lulus. Bukti platform per jalur berasal dari native CI (Windows AMD64, Linux AMD64, Linux ARM64 menjalankan seluruh suite termasuk storage/inference lifecycle): pada commit D6 satu job ARM64 berhenti dengan exit 143 (SIGTERM eksternal, bukan kegagalan asersi) dan pada commit berikutnya job ARM64 yang sama **hijau dalam 4m4s**. Matriks resident/mmap juga dipin `TestResidentBytesPlatformContract` (R5).
- [ ] Tidak ada jalur mapped/off-heap disebut zero-copy tanpa pengukuran per operasi — **terjaga** sebagai aturan; bukti per operasi adalah pekerjaan R1/R4-benchmark.
- [x] Measured vs estimated residency terekspos terpisah — `storage.SnapshotResidency()` + `ResidencyReportSnapshot` (§4), diuji dan dipakai benchmark residency.

---
*T49.11 status: [x] Audit mmap/residency/lazy/materialization cache/lifecycle · [x] Peta lifecycle saat ini · [x] Gap analysis R1–R6 · [x] Tes race Close konkuren (R6) · [x] Laporan measured-vs-estimated (R2) · [x] Seri benchmark residency per jalur · [x] Wire pemicu eviction KV (R3) · [ ] Acceptance terpenuhi*
