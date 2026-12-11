# Audit TASK_36 T36.2 — Direct Packed CPU Kernel Integration for Q6_K

> **Status:** T36.2 selesai 2026-12-11. Q6_K kini dapat dieksekusi sebagai
> bobot packed langsung (opt-in `LoadOptions.PackedWeights`) lewat
> `compute.PackedMatVec` → `nn.PackedLinear`/`PackedEmbedding`, dan secara
> default tetap lewat jalur dekuantisasi referensi T36.1. Kualifikasi
> checkpoint nyata penuh, conformance lanjutan, dan benchmark end-to-end
> adalah T36.3/T36.4 dan **tidak** diklaim di sini.
> **Kanonik:** TASK.md: tidak ada ID Pxx untuk T36 / TASK_36.md: T36.2 /
> Off-task: tidak ada. Prasyarat: `TASK_36_AUDIT_T36.0.md`, `TASK_36_AUDIT_T36.1.md`.

## 1. Integrasi kernel (butir 1)

Perubahan representasi packed terbatas dan aditif:

- `src/compute/packed.go`: konstanta baru `PackedGGMLQ6_K = 14` (nilai enum
  GGUF persis, sama seperti preseden enam tipe lama), entri
  `packedTypeInfos` {256 elemen, 210 byte}, dan pelebaran buffer blok
  `PackedDot` dari `[32]float32` menjadi `[256]float32` (tipe blok-32 hanya
  memakai irisan depan; urutan akumulasi dan semantiknya tidak berubah —
  dibuktikan seluruh tes packed lama tetap hijau dan `BenchmarkPackedMatVecQ4_0`
  tidak berubah alokasinya: 22 allocs/op sebelum dan sesudah, waktu dalam
  pita drift sesi ±10% yang sudah dikenal dari TASK_28).
- File baru `src/compute/packed_q6k.go`: `decodePackedQ6KBlock` meniru
  struktur loop upstream ggml (dua paruh × 32 × empat kelompok). Duplikasi
  decoder interop↔compute mengikuti pola enam tipe lama secara sadar:
  paket compute tidak mengimpor interop (dan tes compute tidak bisa,
  karena interop mengimpor compute — siklus impor di `onnx_capability.go`,
  terverifikasi saat pengembangan). Equivalensi keduanya dijaga dua lapis
  tes: formula per-elemen independen di `compute` dan diferensial
  lintas-paket sejati di `inference` (§3).
- `PackedMatVec`/`PackedDot`/`DecodePackedRow` tidak berubah tanda tangan
  maupun perilaku untuk tipe lama; jalur paralel atas baris output
  (`≥2^18` elemen) berlaku sama untuk Q6_K.
- Benchmark kernel bentuk nyata `ffn_down` Qwen2.5-0.5B
  (`BenchmarkPackedMatVecQ6K`, in=4864 out=896): ~1,73–1,88 ms/op,
  ~1,9–2,06 GB/s packed, 22 allocs/op pada host audit. Ini angka kernel
  terisolasi untuk konteks T36.4, bukan klaim speedup end-to-end.

## 2. Binding ke model dan hot path tanpa materialisasi F32 (butir 2–3)

- `src/inference/gguf_packed.go`: `packedGGMLTypeOf` += Q6_K, dijaga gerbang
  baru `packedRowEligible` — hanya tensor yang panjang baris logisnya habis
  dibagi blok (256 untuk Q6_K) yang diikat packed, baik untuk proyeksi
  (`prepare`, memakai `inDim` proyektor) maupun embedding (memakai
  `logical[1]`). Yang tidak eligible jatuh ke jalur dense eksplisit,
  bukan gagal load. Ini menutup kasus tepi yang ditemukan saat pengujian:
  fixture sintetis inter=64 memang dapat didekode datar T36.1, tetapi
  barisnya 64 sehingga binding packed wajib menolaknya ke dense.
- Hot path eksekusi packed tidak membangun salinan float32 matriks:
  `PackedLinear` hanya memegang byte packed terformat (salinan defensif
  sekali saat konstruksi, pola lama) plus bias opsional; `PackedMatVec`
  mendekode satu blok 256 ke buffer tumpukan per baris. Bukti di tes:
  `PackedBytes()` pada proyektor terikat sama persis dengan byte blok
  sumber fixture (840 byte untuk 4 blok), dan tidak ada parameter bobot
  F32 untuk proyeksi itu. Salinan transien saat bind (`TensorBytes` lalu
  salinan konstruktor) adalah perilaku lama untuk semua tipe packed dan
  dicatat sebagai utang akuntansi memori T36.3, bukan disembunyikan.
- Jalur tensor-source berbagi decoder interop T36.1 (`DotGGMLTensorFloat32`
  sudah menahan blok 256), sehingga `MatVecPackedFloat32` untuk Q6_K
  melaporkan `usedPacked=true` tanpa implementasi ketiga
  (`TestGGUFTensorSourcePackedQ6K`).

## 3. Backend dan alasan fallback yang terekspos (butir 4)

- Backend terpilih dapat diperiksa pemanggil tanpa menebak: tipe konkret
  proyektor model terikat (`*nn.PackedLinear` vs `*nn.Linear`) dan
  `PackedLinear.PackedType()` (baru: dapat bernilai `PackedGGMLQ6_K`).
  `LoadOptions.PackedWeights` (opt-in, default dense) adalah sakelarnya;
  komentar opsi di `model_artifact_part2.go` kini memuat Q6_K dalam daftar.
- Fallback eksplisit dan teruji: (a) baris tak-eligible → dense
  (`TestGGUFQ6KPackedRowFallbackDense`, inter=128); (b) mode default tanpa
  `PackedWeights` → dense untuk semua tipe termasuk Q6_K; (c) jalur
  sumber-tensor melaporkan `usedPacked=false` + error bila tak didukung.
  Tidak ada fallback diam-diam: ketiganya adalah perilaku jalur yang sama
  dengan enam tipe lama dan teramati lewat tipe proyektor/hasil tes.
- Manifest kompatibilitas: catatan "packed binding pending T36.2" pada
  daftar `Unsupported` dihapus karena sudah tidak berlaku; level entri
  Q6_K tidak berubah (executable, parity belum diklaim).

## 4. Verifikasi lifecycle, konkuren, budget (butir 5)

- **Determinisme berulang & paritas packed-vs-dense**: fixture sintetis
  yang sama dimuat dua kali (dense vs packed) menghasilkan token identik;
  generate ulang pada model packed yang sama juga identik
  (`TestGGUFLoadQ6KPackedWeightsMatchesDense`). Diferensial level-nn
  `TestPackedLinearQ6KMatchesInteropReference` membandingkan
  `PackedLinear` Q6_K dengan dekuantisasi penuh interop pada payload acak
  ber-seed (toleransi terdeklarasi |selisih| ≤ 1e-9; aktual persis 0), dan
  `TestPackedEmbeddingQ6K` membuktikan lookup embedding Q6_K.
- **Konkuren**: 4 goroutine `GenerateIDs` pada satu generator/model packed
  menghasilkan hasil sama dengan sekuensial
  (`TestGGUFQ6KPackedConcurrentCancelReuse`), dan keduanya lulus di bawah
  `-race` (`CC=gcc`, gcc 16.2.0): `go test -race ./src/inference -run Q6K`
  dan `go test -race ./src/compute -run TestPacked` — PASS. Ini sekaligus
  melatih jalur paralel baris `PackedMatVec`.
- **Pembatalan**: konteks yang sudah dibatalkan pada `GenerateIDs`
  menghasilkan error dan tidak mengotori generator/model (tes yang sama).
  Kernel packed itu sendiri tidak menerima `context.Context` — kontrak
  lama untuk semua tipe packed, tidak diubah di T36.2; pembatalan dihormati
  pada batas langkah generate oleh lapisan generator eksisting.
- **Close & budget**: `TestGGUFLoadQ6KBudgetPacked` — budget kecil menolak
  load packed Q6_K dengan `ErrMemoryLimit` dan reservasi kembali nol;
  budget cukup ter-reserve (`MappedVirtualBytes` = ukuran file persis,
  heap > 0) dan terlepas bersih setelah `Close` (kedua nilai 0). Serupa
  dengan jalur error binding lama, kegagalan saat memasang slot menutup
  semua pengganti yang sempat dibuat (`gguf_packed.go` jalur `slots`),
  tidak berubah untuk Q6_K.
- **Checkpoint nyata terpilih**: smoke env-gated
  `TestGGUFRealQ6KPackedBindSmoke` pada fixture §5.4 audit T36.0
  (SHA-256 terverifikasi di dalam tes): seluruh tipe file ∈ {F32, Q8_0,
  Q6_K}, tepat 24 tensor Q6_K, dan **24/24 `ffn_down` terikat sebagai
  `PackedLinear` Q6_K**, lalu generate berhasil. Durasi tes tercatat
  7,90 dtk termasuk hash 650 MB + parse + load + generate — smoke
  fungsional, bukan pengukuran benchmark (pemisahan fase adalah T36.4).

## 5. Verifikasi lain dan non-klaim

- `go test ./src/compute ./src/interop ./src/nn -count=1` — PASS;
  `go test ./src/inference -count=1` — PASS (paket penuh);
  `go vet` keempat paket bersih; `gofmt -l` bersih.
- Kegagalan awal selama pengembangan (siklus impor tes compute→interop;
  fixture inter=64 yang benar ditolak gerbang eligible) diperbaiki pada
  penyebabnya dan menjadi bagian dari bukti di atas, bukan di-loosen.
- **Tidak diklaim**: kecepatan end-to-end vs dense (T36.4), conformance
  numerik lintas platform native (matriks CI di T36.4; kode Pure Go
  portabel dan tidak bergantung SIMD), fuzz decoder berdurasi penuh
  (T36.3), embedding Q6_K pada file nyata (fixture terpilih memakai
  embedding Q8_0 yang sudah lama didukung; jalur embedding Q6_K teruji
  di level `nn.PackedEmbedding` dan gerbang binding-nya berbagi helper
  yang sama dengan proyeksi), dan dukungan GPU/TPU/NPU apa pun.
