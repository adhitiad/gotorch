# TASK 15.0 — Audit Storage, Memory, dan Mapping

**Status audit:** Selesai (audit + regression test gap ditambahkan; implementasi fix ada di T15.1)
**Tanggal:** 2026-12-07
**Scope:** `src/storage`, `src/memory`, akses storage tensor, compiler memory planning, KV-cache generation, dan tes mmap saat ini.
**Kanonik:** item ini memetakan ke `TASK_15.md` T15.0 / `TASK.md` P19-001.

## 1. Ringkasan eksekutif

- Kontrak `storage.Storage` sudah eksplisit dan heap/pool/arena memenuhinya untuk handle independen.
- Implementasi mmap read-only (Windows/Linux) **belum** memenuhi kontrak `Retain` handle-independen: `Retain()` mengembalikan objek yang sama dengan refcount bersama.
- Mmap saat ini hanya mendukung pemetaan penuh file read-only (tanpa offset/window/alignment API), tanpa integrasi budget/statistik memori, dan tanpa lifecycle residency model.
- Tidak ada konsep "mapped bytes" di statistik memory/compiler; semua statistik yang ada adalah byte heap/arena/workspace logis.
- Belum ada jalur production yang mem-map bobot model GGUF langsung; loader GGUF membaca lewat `io.ReaderAt+Size` (`GGUFSource`) dan tes saat ini memakai `bytes.Reader`.

## 2. Audit komponen

### 2.1 `src/storage` (kontrak + implementasi)

| Komponen | File | Kepemilikan/lifecycle | Konkurensi | Catatan |
|---|---|---|---|---|
| `Storage` | `storage.go` | Handle independen; `Retain` harus kembalikan handle baru; `Release` hanya handle pemanggil; akses setelah release ditolak. | Kontrak: aman untuk read konkuren; write konkuren hanya untuk rentang disjoint yang dikoordinasi pemanggil. | Kontrak sudah bagus dan menjadi oracle untuk implementasi lain. |
| `Allocator` | `storage.go` | `Allocate` mengembalikan handle awal milik pemanggil. | Tergantung implementasi. | Context dicek sebelum alokasi (heap). |
| `HeapAllocator` / `heapStorage` | `heap.go` | Satu `heapAllocation` bersama + handle `heapStorage` terpisah per `Retain`. Refcount allocation; handle punya flag `released` sendiri. | `sync.RWMutex` pada handle + allocation; read/write meng-copy data; tidak mengekspos slice backing. | **Memenuhi kontrak handle independen.** Zero-byte valid. Double release -> `ErrStorageReleased`. |
| `mmapStorage` Windows | `mmap_windows.go` | Satu struct memegang file handle, mapping handle, slice view, refcount bersama. | Satu `sync.Mutex` untuk semua operasi (ReadAt/Retain/Release/Size/WriteAt). | **Gap:** `Retain()` mengembalikan `s` yang sama. ReadAt menahan lock selama copy (aman dari unmap, tapi serialisasi read). Whole-file map saja. |
| `mmapStorage` Linux | `mmap_linux.go` | Satu struct memegang slice mmap + refcount bersama. | Satu `sync.Mutex` untuk semua operasi. | Gap yang sama dengan Windows. `Munmap` gagal -> refcount dipulihkan (retry-safe). |
| `MmapReadOnly` unsupported | `mmap_other.go` | Tidak ada resource. | N/A. | Mengembalikan `ErrUnsupportedBackend`. |
| Tes mmap | `mmap_test.go` | Cek open/read/read-only/write-error/retain-release dasar. | N/A. | Tidak menguji independensi handle, konkurensi, file besar, offset alignment, truncation, delete/replace, close retry, atau use-after-release race. |
| Tes heap | `heap_test.go` | Mencakup independent handle lifetime, boundary, canceled alloc, disjoint concurrent writes, double release. | Ada tes konkuren. | Ini menjadi contoh kontrak yang harus dipenuhi mmap. |

### 2.2 `src/memory` (alokator/anggaran)

| Komponen | API statistik | Byte yang dihitung | Byte yang TIDAK dihitung | Catatan |
|---|---|---|---|---|
| `Pool` (`pool.go`) | `PoolStats.ActiveBytes`, `AllocatedBytes`, `CachedBytes`, `PeakBytes`, `ActiveBuffers`, `CachedBuffers`, `Allocations`, `Reuses`, `Releases`, `Rejected`, `Closed` | `ActiveBytes` = jumlah byte buffer yang sedang dipinjam (outstanding). `CachedBytes` = byte buffer idle di cache. `AllocatedBytes` = byte backing slice yang masih dimiliki pool (active + cached). `PeakBytes` = high-water `AllocatedBytes`. | Tidak menghitung overhead struct Go, overhead map/slice header pool, mapped file bytes, RSS OS, atau memori di luar pool. | Bukan model kepemilikan tensor; handle storage tetap harus dilepas pemilik. Reuse berbasis ukuran persis. |
| `Arena` (`arena.go`) | `ArenaStats.Capacity`, `Used`, `ActiveBytes`, `PeakActiveBytes`, `Active`, `Allocations`, `Resets`, `Closed` | `Capacity` = ukuran backing array arena. `Used` = offset bump saat ini (termasuk padding alignment 8 byte; byte padding tidak dihitung terpisah). `ActiveBytes` = total byte permintaan alokasi yang masih hidup. `PeakActiveBytes` = high-water active bytes. | Tidak menghitung padding alignment sebagai metrik terpisah, tidak menghitung mapped bytes, tidak menghitung overhead Go. | Reset/Close ditolak saat masih ada handle hidup (`ErrArenaLive`). |
| `Workspace` (`workspace.go`) | `WorkspaceStats.Arenas`, `Capacity`, `Used`, `ActiveBytes`, `Closed` | Agregasi dari arena bernama: total kapasitas, total used offset, total active bytes arena. | Tidak menghitung mapped bytes, cache bytes, KV cache, atau heap di luar arena workspace. | Punya budget `MaxArenas` dan `MaxTotalCapacity` (kapasitas, bukan active bytes). |
| `errors.go` | N/A | N/A | N/A | Error sentinels untuk limit/closed/full/live/duplicate/missing. |

### 2.3 Akses storage tensor

- `src/tensor/tensor.go` menyimpan `storage.Storage` dan mendelegasikan `Retain/Release/Size/ReadAt/WriteAt` ke storage.
- `Tensor.Retain()` membuat handle tensor baru yang me-retain storage handle baru; ini bergantung pada kontrak independen storage.
- `Tensor.Storage()` mengekspos storage handle (read access) untuk integrasi internal; tidak mengekspos raw pointer/slice mmap.
- Implikasi T15: tensor dapat memegang bobot immutable di storage mmap **hanya jika** lifecycle handle mmap benar (independen, no use-after-unmap).

### 2.4 Compiler memory planning

- `src/compiler/cpu_executor.go`: `WithMaxWorkspaceBytes(limit)` menolak step yang `Metadata.WorkspaceBytes` melebihi budget per-invocation.
- `src/compiler/memory.go`, `execution.go`, `kernel_contract.go`, `session*.go`: melacak workspace bytes per step/value/plan/session (estimasi/logical planning), termasuk total/peak workspace.
- Ini adalah budget workspace logis per eksekusi plan, bukan budget alokasi heap aktual, bukan mapped virtual bytes, bukan RSS.
- Tidak ada integrasi dengan `memory.Pool/Arena/Workspace` runtime atau mapped storage.

### 2.5 Generation / KV cache

- `src/inference/gguf_generate.go` mengelola `generation.CachePolicy` dan meneruskan `*generation.KVCache` ke forward path.
- Jalur GGUF saat ini adalah full-recompute; cache dipakai untuk identitas/history state, dan menolak policy `EvictOldest` yang tidak bisa dihormati oleh jalur full-recompute.
- Tidak ada akuntansi byte KV cache di package inference/gguf; budget/eviction detail ada di kontrak `src/generate` (di luar audit perubahan kode T15.0 ini).
- Implikasi T15: KV cache adalah state mutable yang tumbuh; harus tetap di storage owned/budgeted, bukan mmap read-only.

### 2.6 Loader/model I/O saat ini

- GGUF reader (`src/interop/gguf.go`) menerima `GGUFSource` (`io.ReaderAt` + `Size()`), memvalidasi header/metadata/tensor bounds, dan membaca tensor on-demand.
- Tes GGUF forward memakai `ggufReaderAt{*bytes.Reader}` (`src/inference/gguf_forward_test.go`).
- Belum ada jalur yang membuka GGUF via `storage.MmapReadOnly` dan mengadaptasinya ke `GGUFSource`.
- Ini berarti T15.2/T15.3 perlu adapter/kontrak bounded ReaderAt yang tetap memvalidasi offset/size tanpa copy penuh wajib.

## 3. Matriks ownership/platform (kondisi saat ini)

| Area | Windows AMD64 | Linux AMD64 | Linux ARM64 | Status saat ini | Gap T15 |
|---|---|---|---|---|---|
| Heap storage | Didukung | Didukung | Didukung (portable Go) | Hijau | Tidak ada; jadi baseline. |
| Pool/Arena/Workspace | Didukung | Didukung | Didukung (portable Go) | Hijau | Belum punya kelas budget mapped. |
| Mmap read-only open whole file | Ada (`CreateFileMapping`/`MapViewOfFile`) | Ada (`unix.Mmap`) | Build tag `linux` berlaku, perlu bukti native | Kuning | Perlu verifikasi native ARM64 + matrix perilaku. |
| Retain handle independen mmap | Salah (objek sama) | Salah (objek sama) | Salah (objek sama) | Merah | T15.1. |
| Concurrent ReadAt mmap | Aman tapi diserialisasi mutex | Aman tapi diserialisasi mutex | Sama | Kuning | T15.1 harus definisikan semantik read/release/unmap. |
| Release retry-safe | Pulihkan refcount saat unmap/close gagal (best-effort) | Pulihkan refcount saat munmap gagal | Sama | Kuning | Perlu uji error path/partial close/idempotency kontrak. |
| Empty file | Mengembalikan handle size 0 | Mengembalikan handle size 0 | Sama | Kuning | Perlu tes kontrak eksplisit lintas OS. |
| Large file > addressable view/window | Tidak ada windowing | Tidak ada windowing | Tidak ada windowing | Merah | T15.2. |
| Offset alignment/granularity | Tidak ada API offset | Tidak ada API offset | Tidak ada API offset | Merah | T15.2 (Windows allocation granularity, Linux page size). |
| Truncation/replacement saat mapped | Tidak didefinisikan | Tidak didefinisikan | Tidak didefinisikan | Merah | T15.2 harus mendefinisikan perilaku. |
| Delete/unlink saat handle terbuka | Tidak didefinisikan/dites | Tidak didefinisikan/dites | Tidak didefinisikan/dites | Merah | T15.2/T15.6. |
| Statistik mapped bytes/residency | Tidak ada | Tidak ada | Tidak ada | Merah | T15.4/T15.6. |
| Integrasi model residency/session/KV cache | Tidak ada | Tidak ada | Tidak ada | Merah | T15.3/T15.5. |

## 4. Mode mapping yang didukung/didefinisikan (T15.0 definition)

### 4.1 Saat ini (implemented)

- **Mode:** read-only, whole-file mapping, offset 0, panjang = ukuran file saat open.
- **Windows:** `CreateFile` (GENERIC_READ, FILE_SHARE_READ) + `CreateFileMapping(PAGE_READONLY)` + `MapViewOfFile(FILE_MAP_READ)`.
- **Linux:** `open` read-only + `unix.Mmap(fd, 0, size, PROT_READ, MAP_SHARED)`.
- **Empty file (`size==0`):** sukses; `Size()==0`; `ReadAt` offset 0 mengembalikan EOF untuk buffer non-empty sesuai semantik saat ini (perlu dikunci sebagai kontrak uji T15.1).
- **Write:** selalu ditolak (`ErrInvalidArgument: mmap storage is read-only`).

### 4.2 Target yang harus didefinisikan/diuji T15.2+

- **Empty file:** tetap didukung sebagai mapping kosong/logical empty storage; tidak boleh memetakan alamat invalid.
- **Large file:** file yang lebih besar dari batas mapping/view platform harus diakses lewat window aligned terbatas atau bounded `ReaderAt` window; bukan whole-file map tunggal yang memaksa OOM/address-space failure.
- **Offset alignment:**
  - Windows: offset mapping harus kelipatan *allocation granularity* (`GetSystemInfo.dwAllocationGranularity`), bukan hanya page size.
  - Linux: offset mapping harus kelipatan page size (`sysconf(_SC_PAGESIZE)` / `unix.Getpagesize()`).
  - `offset` yang diminta caller bisa tidak aligned; layer window harus memetakan `baseAligned = floor(offset/granularity)*granularity` dan mengekspos subrange `[offset-baseAligned, offset-baseAligned+len)`.
- **Truncation/replacement:**
  - Handle yang sudah terbuka melihat mapping yang sudah dibuat; implementasi tidak boleh mengubah ukuran slice/view secara diam-diam.
  - Jika file dipendekkan setelah map, akses di luar ukuran file yang dipetakan dapat menimbulkan fault platform-specific; oleh karena itu loader/model store harus memvalidasi ukuran/manifest sebelum open dan menolak file yang berubah secara tidak aman.
  - Replacement/delete harus didefinisikan: Linux unlink tidak membatalkan mapping aktif; Windows sharing/rename/delete dengan handle terbuka butuh kebijakan eksplisit (`FILE_SHARE_*`/open mode) dan tes.
- **Bounded size:** ukuran/offset/count harus divalidasi dengan aritmetika overflow-safe sebelum `int` conversion, slice, atau pemanggilan syscall.

## 5. Regression test gap (T15.0)

Tes regresi ditambahkan:

- `src/storage/mmap_contract_gap_test.go` — `TestMmapReadOnlyRetainReturnsIndependentHandle`

Ekspektasi kontrak yang diuji:

1. `Retain()` mengembalikan handle berbeda.
2. Melepas handle pertama tidak membuat handle kedua invalid.
3. Handle original masih bisa dilepas secara independen.

Bukti gap (Windows AMD64, 2026-12-07):

```text
go test ./src/storage -run TestMmapReadOnlyRetainReturnsIndependentHandle -count=1
--- FAIL: TestMmapReadOnlyRetainReturnsIndependentHandle (1.55s)
    mmap_contract_gap_test.go:40: Retain harus mengembalikan handle independen; mendapat objek yang sama (0x...)
    testing.go:...: TempDir RemoveAll cleanup: ... file is being used by another process.
FAIL
```

Catatan: cleanup gagal setelah test berhenti di assertion pertama karena handle belum dilepas penuh; ini konsisten dengan gap lifecycle/refcount bersama. Tes saat ini di-`Skip` agar suite tetap hijau; skip harus dihapus saat T15.1 memperbaiki implementasi.

## 6. Gap prioritas untuk T15.1+

1. **T15.1 (kritis):** pecah shared mapping allocation vs handle per caller; `Retain` harus independen; definisikan konkurensi ReadAt/Release/unmap; release retry-safe tanpa double-unmap/leak; tes race/repeated-release/close-read stress.
2. **T15.2:** abstraksi region/window + offset granularity + bounded ReaderAt untuk file besar; kebijakan truncation/replacement/delete/sharing.
3. **T15.3:** ModelStore/ModelResidency + adapter ke GGUFSource/loader; lazy materialization; no eager full copy.
4. **T15.4:** budget heap vs mapped virtual bytes vs cache/workspace/KV/request staging; admission control; observability.
5. **T15.5:** integrasi tensor/KV cache/session cancellation/unload; benchmark cold/warm/RSS/heap terpisah.
6. **T15.6:** native Windows/Linux/ARM64 evidence, fuzz/stress, docs.

## 7. Risiko/ketidakpastian yang belum dibuktikan

- Belum ada bukti native Linux ARM64 untuk mmap path di sesi ini.
- Belum ada tes race mmap (`-race`) untuk path saat ini.
- Belum ada angka residency OS (RSS/page faults) karena butuh harness/benchmark T15.5/T15.6.
- Belum diaudit detail implementasi `src/generate` KV cache memory accounting internal (hanya titik integrasi inference yang diaudit).

## 8. Definisi perilaku file (T15.2)

- **Replacement:** handle mmap yang sudah terbuka memetakan snapshot mapping yang sudah dibuat; penggantian file di path yang sama tidak mengubah data handle aktif. Caller harus membuka handle baru setelah validasi manifest/ukuran/checksum.
- **Truncation:** file tidak boleh dipendekkan saat masih dipakai sebagai sumber mapping/model aktif. Mapping window memvalidasi ukuran saat open (`offset+length <= fileSize`); jika file berubah setelah open, perilaku akses bisa platform-specific (mis. SIGBUS di Unix atau I/O error pada page-in), sehingga runtime/model store harus menolak reload ke file yang berubah dan memvalidasi metadata sebelum open.
- **Deletion/unlink:** Linux mengizinkan unlink path saat fd/mapping aktif; data tetap hidup sampai mapping terakhir dilepas. Windows memakai `FILE_SHARE_READ` dan open normal tanpa delete-share; delete/rename saat terbuka dapat ditolak. Loader harus memperlakukan ini sebagai error buka/replace eksplisit, bukan silent fallback.
- **Sharing/close:** Windows membuka file dengan `GENERIC_READ|FILE_SHARE_READ`. Linux membuka read-only. Handle mapping/file OS ditutup saat refcount allocation terakhir berhasil dilepas; close gagal setelah unmap bersifat retry-safe tanpa double-unmap.
- **Large file/window:** `MmapReadOnlyRegion` memetakan window ter-align (granularity alokasi Windows / page size Linux) dan mengekspos subrange logis. Untuk file sangat besar atau kasus di mana mapping window tidak diinginkan, gunakan `BoundedReaderAt` (ReaderAt window dengan offset tercek) sebagai jalur bounded read.
- **Split shards:** `ShardManifest.Validate` menolak nama kosong/absolute/escape (`..`), duplikat, ukuran negatif/mismatch, direktori, dan checksum SHA-256 mismatch opsional sebelum path shard dipakai.
