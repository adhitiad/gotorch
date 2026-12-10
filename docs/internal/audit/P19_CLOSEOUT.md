# P19 Closeout — Off-Heap Memory & Model Residency Verification

Tanggal: 2026-12-09. Scope: sisa P19-004, P19-007, P19-008 di atas
bukti TASK_15 (T15.0–T15.6) yang sudah ada di `TASK_15.md`. Dokumen
ini adalah catatan verifikasi penutup; status tugas tetap di
`TASK.md` dan `TASK_15.md`.

## 1. P19-004 — Model residency lifecycle: terverifikasi, ditandai selesai

Klaim yang diverifikasi ulang pada sesi ini terhadap kode yang ada:

- Kontrak `storage.Residency` (`OpenResidency`/`Acquire`/`Close`/
  `Stats` di `src/storage/residency.go`): residency memiliki satu
  handle dasar immutable; `Acquire` mengembalikan handle independen;
  `Close` residency tidak menginvalidasi handle yang sudah
  di-acquire.
- Loader GGUF dapat membuka bobot dari storage read-only (mmap bila
  diminta/tersedia, fallback file `ReaderAt`) tanpa kode mmap spesifik
  format (`interop.ParseGGUFFileReadOnly`, `LoadGGUFModelReadOnly`).
- Materialisasi lazy per-parameter: storage lazy dipasang langsung ke
  parameter untuk target F32 sehingga dekuantisasi terjadi pada akses
  kernel pertama, bukan salinan heap penuh file; mode eager dan jalur
  cache F64 tetap ada sebagai jalur terpisah yang dinyatakan.
- Lifecycle sesi: model menolak unload saat sesi aktif, cache idle
  dipangkas saat sesi ditutup, dan handle storage yang masih
  di-retain pemakai tetap valid sesudah model ditutup.

Test yang dijalankan ulang: `go test ./src/inference/ -run
"Lazy|Residency|Materialization|Unload|Session" -count=1` lulus, dan
`go test ./src/storage/ -count=1` lulus (termasuk residency dan lazy).

Sisa yang **tetap** dinyatakan apa adanya dan tidak disembunyikan
di balik tanda centang ini: (1) wiring jalur packed-quantized ke
konstruksi transformer masih tertunda (kernel `compute.PackedDot`/
`PackedMatVec` dan `nn.PackedLinear` ada dan teruji diferensial;
binding loader belum), dan (2) pemicu eviction langsung dari
lifecycle KV-cache generation ke cache materialisasi model belum
ter-wire (eviction sadar budget+sesi di dalam cache sudah ada).
Keduanya tercatat di evidence T15.3 `TASK_15.md` dan tidak termasuk
dalam redaksi P19-004 ("define lifecycle; map immutable weights
without mandatory full-file heap copies"), yang kini terpenuhi.

## 2. P19-007 — Platform, race, stress, fuzz, benchmark: terverifikasi

- **Windows AMD64 native**: suite penuh `go test ./... -count=1`
  lulus native pada host ini (sesi review TASK_24, exit 0).
- **Linux AMD64 native**: job CI `test (ubuntu-latest, amd64)`
  sukses pada run 48221952966 (commit basis `2c6d159`); sesi
  sebelumnya juga mencatat lulus native di guest WSL2 Ubuntu.
  Percobaan WSL pada sesi ini tidak menemukan biner `go` pada PATH
  guest, jadi bukti Linux yang dipakai dokumen ini adalah CI
  tersebut, bukan WSL sesi ini.
- **Linux ARM64 native**: job CI `test (ubuntu-24.04-arm, arm64)`
  **sukses** pada run yang sama — eksekusi perangkat keras asli,
  menggantikan status qemu-emulasi sebelumnya
  (`accel-contract` ARM64 pada run yang sama juga sukses). Kode
  `src/storage` tidak berubah oleh sesi TASK_24/P17 sesudah commit
  basis itu (hanya `max_backend_kind*.go` dan dokumen yang berubah
  sesudahnya; verifikasi ulang lokal di bawah menutup celah itu
  untuk Windows).
- **Race**: `CC=gcc go test -race ./src/storage/ -run
  "Stress|Concurrent|Mmap|Residency|Lazy" -count=1` lulus pada
  Windows AMD64 (exit 0). Race CI Linux tetap gerbang standar.
- **Stress**: `TestMmapLoadUnloadParallelReadStress` lulus; stress
  load/unload paralel sesi inference sudah ada di `src/inference`
  dan lulus sebagai bagian suite paketnya.
- **Fuzz**: `go test ./src/storage/ -fuzz FuzzMmapReadOnlyRegion
  -fuzztime=15s` — 16.080 eksekusi, PASS tanpa temuan crash.
- **Benchmark memori**: `go test ./src/memory/ -bench . -benchtime=10x
  -benchmem` lulus smoke (pool/arena/workspace); benchmark startup/
  cold/warm terpisah ada di `src/inference/gguf_bench_test.go`
  (dijalankan sebagai smoke pada evidence T15.5).

Catatan kegagalan CI lain pada run basis yang sama (job test
Windows gagal pada step gofmt karena pemformatan pada commit basis,
dan job SIMD gagal pada step testnya) adalah temuan baseline
terpisah yang tidak terkait storage/memory; keduanya bukan bukti
untuk atau melawan P19 dan tidak diubah oleh dokumen ini. Working
tree sesi ini terverifikasi `gofmt` bersih.

## 3. P19-008 — Dokumentasi platform & akuntansi: dilengkapi dan ditandai selesai

`KNOWN_LIMITATIONS.md` diperbarui pada sesi ini karena dua
pernyataannya sudah stale terhadap implementasi T15.3–T15.5:

- Baris lama "belum ada lazy runtime materialization penuh" dan
  "eviction belum terintegrasi" diganti dengan keadaan sebenarnya
  (lazy per-parameter ada; eviction sadar sesi+budget terpasang;
  wiring packed ke transformer dan pemicu KV langsung yang masih
  tertunda dinyatakan eksplisit).
- Baris lama "ARM64 baru teremulasi qemu; native belum dijalankan"
  diganti dengan bukti CI native di §2.

`MEMORY_MODEL.md` dilengkapi catatan platform yang sebelumnya hanya
ada di audit internal T15.0 §8: perilaku truncation (SIGBUS Unix /
error page-in Windows sesudah pemendekan file), deletion/sharing
(Linux unlink tetap hidup sampai unmap terakhir; Windows
delete-share ditolak), dan akuntansi budget (`mapped_virtual`
sebesar ukuran file terpisah dari heap; `ResidentBytes` best-effort
bukan invariant). Fallback `OpenReadOnly` → `OpenFileReadOnly` →
`BoundedReaderAt` sudah terverifikasi di kode
(`src/storage/file_storage.go`) dan tetap dinyatakan di kedua
dokumen publik.

## 4. Penutup

Dengan bukti di atas, P19-004, P19-007, dan P19-008 ditandai selesai
di `TASK.md`, dan dua item platform di `TASK_15.md` (T15.6 dan
Definition of Done) ditandai selesai dengan bukti CI yang sama.
Sisa yang tetap terbuka secara dinyatakan: wiring packed ke
konstruksi transformer, pemicu eviction dari lifecycle KV, dan
job CI Windows/SIMD pada commit basis yang gagal karena alasan
non-storage di luar cakupan P19.
