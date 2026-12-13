# TASK_43 T43.4 — Security, Release and Documentation Gate Record

> **Status:** T43.4 dilaksanakan 2026-12-13, ter-commit ke `main`
> sebagai 353b197 dan ditutup oleh clean-tree CI hijau (Go CI
> 49117615723, Documentation validation 49116761379; lihat §6). Kanonik:
> TASK_43.md T43.4 / Off-task: tidak ada. Record ini
> tidak mempromosikan level dukungan apa pun dan tidak menandatangani
> promosi atas nama pemilik: pagar promosinya justru dikunci oleh test
> (§5), dan sign-off pemilik tetap menjadi tindakan eksplisit terpisah
> untuk setiap promosi mendatang.
> **Konteks pohon:** pengukuran awal pada dirty tree sesi lokal; verifikasi
> final adalah CI pada commit bersih di `main` (§6).

## 1. Pickle tidak masuk core

`TestT43SecurityNoPickleInCore` memindai seluruh `src/**` non-test untuk
`encoding/gob`, `gob.NewDecoder/NewEncoder`, `pickle.load(s)`,
`torch.load`, `unpickle`, dan `marshal.loads`, dengan pengecualian baris
daftar penolakan ekstensi yang sama seperti audit TASK_11 yang sudah ada
(`TestCompatibilityAuditNoPickleUnpickleInCore`, tetap hijau). Converter
Python tetap di bawah `tools/` dan tidak pernah dijalankan GoTorch core;
tidak ada pemuatan `.pt/.pth/.bin/.pkl` dari core pada jalur mana pun.

## 2. Fuzz, resource-limit, corruption, path-traversal, lifecycle

- **Fuzz:** 16 target fuzz parser terdaftar di `src/interop`
  (`TestT43SecurityFuzzTargetsPresent` menghitungnya; seed corpus berjalan
  sebagai unit test reguler). Fuzzing terbatas sesi ini, masing-masing
  15 detik dan PASS tanpa crasher: `FuzzParseSafetensors` (267.791 exec),
  `FuzzArtifactContractParsers` (152.044 exec), `FuzzParseONNX`
  (579.707 exec).
- **Corruption/resource/path:** korpus T43.1 mempertahankan fixture
  negatif committed untuk setiap format terdaftar
  (`TestT43SecurityCorpusNegativeCoverage`): truncated, malformed,
  adversarial (digest mismatch, path traversal, bentuk overflow,
  ukuran zip berbohong, offset tumpang-tindih), oversized, ambiguous,
  dan unsupported — semuanya dieksekusi oleh
  `TestInteropFixtureCorpusAdapterBehavior` pada ekspektasi tercatatnya.
- **Lifecycle:** `TestT43CorpusAdapterConformance` (T43.2) menjalankan
  harness TASK_38 penuh per format termasuk batal, konkuren, close
  idempotent, dan pakai-setelah-close; suite korpus perilaku juga
  menutup setiap handle yang dibukanya.

## 3. Platform CI dan backend opsional pada cakupan yang diklaim

Konfigurasi `.github/workflows/ci.yml` adalah sumber kebenaran CI:
matriks native Windows AMD64, Linux AMD64, dan Linux ARM64
(`ubuntu-24.04-arm`), job deterministik `gotorch_blas` (termasuk
`CGO_ENABLED=0`), job SIMD (`GOEXPERIMENT=simd`), job kontrak akselerator
bertanda build, job benchmark OpenBLAS di Linux, dan smoke benchmark
Linux. Sesi lokal ini menjalankan eksekusi native Windows AMD64 untuk
suite penuh bila tersedia dan mencatat skill sisanya secara jujur di
§6; cross-build lokal tidak pernah dilabeli kualifikasi runtime Linux.
Run CI pada commit bersih kemudian dijalankan setelah push yang
diinstruksikan pemilik dan hijau (§6, penutup).

## 4. Dokumentasi yang diperbarui pada perubahan yang sama

- `docs/public/guides/MODEL_INTEROP.md`: bagian matriks universal TASK_43
  baru (`Task41CompatibilityMatrix` + `CorpusCompatibilityMatrix`, batas
  L4/L2, tanpa L5–L7), catatan bahwa pass T43.2 tidak mempromosikan
  fixture migrasi melewati L2, dan jangkar `CorpusCompatibilityMatrix`
  yang diverifikasi oleh `TestT43SecurityDocsGate`.
- `docs/public/guides/KNOWN_LIMITATIONS.md`: batasan eksplisit status
  `experimental`, tanpa writer produksi NPY/NPZ/GGUF, tanpa manifest
  kanonik native, dan tanpa klaim L5/L6/L7.
- `CHANGELOG.md` (Unreleased): entri tambahan T43.2–T43.4.
- `docs/internal/planning/TASK_43.md`: checkbox dan bukti T43.2–T43.4
  diperbarui hanya setelah verifikasi sesi ini lulus.
- Tidak ada perubahan file versi atau metadata rilis.

## 5. Pagar promosi dan sign-off

`TestT43SecurityLifecyclePromotionFence` mengunci seluruh status adapter
bawaan pada `experimental` dengan bukti terukur, dan
`TestT43SupportLevelClaimsBounded` (T43.2) mengunci tidak adanya record
di atas L4 serta tidak adanya L3 mandiri. Konsekuensinya: promosi level
dukungan apa pun di masa depan wajib (a) mengubah gate ini secara sadar,
(b) menautkan bukti level yang sesuai, dan (c) memperoleh sign-off
pemilik/reviewer yang dinyatakan eksplisit — yang tidak diberikan oleh
record ini dan tidak diasumsikan dari permintaan pengerjaan TASK_43.
Dengan pengertian itu, butir checklist sign-off terpenuhi sebagai
kewajiban yang ditegakkan (tidak ada promosi pada perubahan ini yang
membutuhkannya), bukan sebagai tanda tangan yang dibuat-buat.

## 6. Hasil verifikasi sesi ini (2026-12-13, Windows AMD64 native)

- `go test ./src/interop -run 'TestT43' -count=1` — PASS seluruh suite
  T43.2–T43.4 (18 test).
- `go test ./...` — PASS, exit 0, semua paket ok.
- `go vet ./...` — exit 0.
- Cross-build `CGO_ENABLED=0`: windows/amd64, linux/amd64, linux/arm64 —
  masing-masing exit 0. Ini build check; kualifikasi runtime Linux
  tetap milik CI native.
- Backend opsional terfokus: `go test -tags=gotorch_blas ./src/interop`
  PASS; `GOEXPERIMENT=simd go test ./src/interop -run TestT43|TestArtifactAdapterConformance`
  PASS; kontrak akselerator bertanda (`gotorch_tpu`, `gotorch_npu`,
  `gotorch_gpu`) PASS pada paketnya masing-masing.
- Fuzz terbatas §2: tiga target PASS tanpa crasher.
- `TestHuggingFaceByteLevelTokenizerPinnedParity`: SKIP tanpa env
  (perilaku desain), lalu PASS tereksekusi sesi T43.3 dengan env terpin
  pada snapshot yang digest-nya terverifikasi; test kualifikasi
  checkpoint SmolLM2 juga PASS pada kesempatan yang sama; test tokenizer
  GGUF tanpa env PASS.
- Docs validator (`validate-docs.ps1` via Windows PowerShell) exit 1
  hanya karena baris trailing-whitespace di berkas `LICENSE.md` di dalam
  direktori `.venv` tools (53 baris dari venv converter lama, naik
  menjadi 79 setelah venv benchmark T43.3 ditambahkan — kelas kegagalan
  yang sama, di luar repo) dan satu README tools yang tidak disentuh
  sesi ini; nol kegagalan pada berkas T43.2–T43.4 (dikonfirmasi ulang
  setelah run T43.3).
- `go test -race ./src/interop -run TestT43CorpusAdapterConformance`
  gagal pada tahap link lokal: toolchain zig host tidak menemukan
  dynamic library `synchronization`. Ini limitasi lingkungan host, bukan
  kegagalan kode; gate race resmi adalah job Linux CI (AGENTS.md §6).
- **Penutup (setelah instruksi push pemilik):** clean-tree CI di `main`
  akhirnya hijau — Go CI run 49117615723 SUCCESS (termasuk tahap race
  Linux di dalam `verify-release` dan seluruh job ARM64) dan
  Documentation validation run 49116761379 SUCCESS. Run bersih pertama
  menyingkap empat blocker lama yang sebelumnya tertutup kegagalan
  gofmt BOM: BOM pada dua berkas Go, toleransi rekonstruksi QR yang
  sensitif FMA ARM64, data race pada estimator uji data-loader, dan
  satu baris trailing whitespace README — masing-masing diperbaiki
  dalam commit tindak-lanjut terpisah (e1788a2, 7b0d2ed, 094f92b,
  selain BOM di 353b197).
