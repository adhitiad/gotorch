# Audit TASK_36 T36.1 — Q6_K Format Contract, Reference Decoder, Golden Fixtures, Manifest

> **Status:** T36.1 selesai 2026-12-11. Q6_K kini terdekode lewat jalur
> dekuantisasi referensi Pure Go (`DequantizeGGMLTensor`, `TensorFloat32`,
> `DotGGMLTensorFloat32`). **Tidak ada** eksekusi packed langsung (T36.2),
> tidak ada kualifikasi checkpoint nyata (T36.4), dan tidak ada klaim
> paritas terhadap runtime eksternal. Tipe K lain tetap size-registered.
> **Kanonik:** TASK.md: tidak ada ID Pxx untuk T36 / TASK_36.md: T36.1 /
> Off-task: tidak ada. Keputusan pemilihan: `TASK_36_AUDIT_T36.0.md` §5.4–§6.

## 1. Kontrak format Q6_K (butir 1)

Sumber spesifikasi: struct `block_q6_K` pada `ggml-common.h` dan fungsi
`dequantize_row_q6_K` pada `ggml-quants.c` (llama.cpp), diambil 2026-12-11
dari branch master (HEAD saat audit: `2fff9e6bad31c9f8aaa1473424705a5ee62fd831`).
Layout lengkap ditulis ulang di sini dan di komentar `src/interop/ggml_q6k.go`
agar tidak bergantung pada ketersediaan upstream.

Satu blok = **256 nilai dalam tepat 210 byte**, tanpa padding antar-blok:

| Offset byte | Isi | Makna |
| --- | --- | --- |
| 0..127 | `ql[128]` | Nibble rendah/tinggi (4 bit) kode 6-bit |
| 128..191 | `qh[64]` | 2 bit tertinggi kode 6-bit per byte, empat bidang 2-bit |
| 192..207 | `scales[16]` | Skala `int8` per sub-blok 16 nilai (sub-blok = 16 elemen berurutan dalam kelompok 32-nya) |
| 208..209 | `d` | Skala super-blok `float16` little-endian |

Rekonstruksi per posisi (rumusan per-elemen, setara dengan loop upstream):
untuk nilai ke-`i` (0..255), tulis `half=i/128`, `r=i%128`, `quarter=r/32`,
`l=r%32`, `is=l/16`:

- byte `ql` di `half*64 + l + (32 bila quarter ganjil)`; nibble rendah bila
  `quarter<2`, nibble tinggi bila `quarter>=2`;
- byte `qh` di `half*32 + l`, bidang 2-bit mulai bit `2*quarter`;
- `code = nibble | ((bidang2bit) << 4)` ∈ 0..63;
- indeks skala `s = half*8 + is + 2*quarter`;
- **`y = d * float32(scales[s]) * float32(code-32)`** dievaluasi
  kiri-ke-kanan dalam float32 (sama seperti ekspresi C upstream).

Konstrain tensor/dimensi/aritmetika byte:

- Elemen tensor harus kelipatan 256; payload = `elemen/256 * 210` byte.
  Penegakan ini sudah ada untuk semua tipe di `GGMLTensorBytes`
  (`src/interop/ggml.go`) — termasuk pemeriksaan overflow generik. Untuk
  Q6_K khusus, cabang overflow itu tidak tercapai oleh elemen `int64` positif
  yang sah (210 < 256), tetapi pemeriksa generik tetap dipertahankan apa adanya.
- Pemakaian per-baris (jalur packed T36.2) kelak juga mewajibkan panjang
  baris kelipatan 256; decoder referensi datar T36.1 hanya mewajibkan total
  elemen. Pada fixture terpilih seluruh baris Q6_K memang kelipatan 256
  (sensus T36.0 §5.4: nol masalah keterbagian baris).
- Alignment: blok 210 byte tidak diselaraskan per blok; tensor mulai pada
  offset `general.alignment` GGUF (bawaan 32) yang sudah ditegakkan parser
  (`src/interop/gguf.go` offset alignment + rentang file). Di dalam tensor,
  blok-blok berurutan rapat.

## 2. Implementasi decoder referensi (butir 2)

File baru `src/interop/ggml_q6k.go` (di bawah batas 395 baris bersama
ujiannya) berisi `decodeQ6KBlock`, yang meniru struktur loop upstream
(dua paruh × 32 posisi × empat kelompok) dan menolak panjang blok/keluaran
yang salah dengan `ErrInvalidArgument`. Perubahan pada `src/interop/ggml.go`
terbatas pada: `decodable: true` untuk Q6_K di registry, penambahan Q6_K ke
`GGMLTypes()` (jumlah tipe terdekode naik 8 → 9; pin regresi di
`regression_suite_test.go` diperbarui secara sadar dengan komentar), dan
satu cabang `case GGMLTypeQ6_K` pada `decodeGGMLBlock`.

Penolakan malformed/truncated/overflow yang sudah ditanggung lapisan
eksisting dan kini berlaku untuk Q6_K (diuji di `TestQ6KRejections`):
payload terpotong/kelebihan → `ErrInvalidSerialization`; elemen bukan
kelipatan 256 atau negatif → `ErrInvalidArgument`; blok pendek pada decoder
→ `ErrInvalidArgument`. Setiap pola bit `ql/qh/scales` adalah kode yang sah
secara struktural; kode 0..63 selalu terdekode (rentang `(code-32)` ∈
[-32, 31]), sehingga tidak ada kelas malformed per-bit selain ukuran.
Fuzz format penuh adalah pekerjaan T36.3; run 10 detik dilakukan sebagai
smoke pada §5.

## 3. Golden fixture dan toleransi terdeklarasi (butir 3)

`src/interop/ggml_q6k_test.go` memuat fixture yang diturunkan **dengan
aritmetika tangan dari rumus §1**, bukan dengan menyalin keluaran
implementasi produksi:

- **Golden dyadic persis**: (a) `d=1`, semua skala 1, kode ekstrem 0/63/48/33
  di posisi-posisi batas (0, 1, 32, 64, 127, 128, 255) → nilai eksak
  31, −32, 16, 1, 0; (b) `d=2` dengan sub-skala beragam termasuk negatif
  (skala indeks 0, 1, 5, 9) → 48, 64, 64, 62, 192 tepat; (c) `d=0` → semua
  nol untuk kode/skala acak-pola; (d) `d` subnormal terkecil `2^-24` →
  `31·2^-24` eksak.
- **Diferensial acak bitwise**: 64 blok byte-acak (PRNG ber-seed tetap
  `20261211`, `d` dari himpunan dyadic) dibandingkan terhadap formula
  per-elemen yang ditulis terpisah di berkas uji (`q6KExpectedValueFormula`,
  indeksasi langsung per posisi — formulasi berbeda dari loop produksi).
  Toleransi: kesamaan `Float32bits` persis.
- **Multi-blok + dot**: payload 2 blok (512 elemen) dan
  `DotGGMLTensorFloat32` vs jumlah manual sekuensial float64,
  |selisih| ≤ `1e-6 * max(1, |jumlah|)` (hasil aktual 0).
- **Penolakan**: seperti §2, ditambah penegasan bahwa Q2_K/Q3_K/Q4_K/Q5_K/Q8_K
  tetap `ErrUnsupportedOperation`.

Toleransi paritas terhadap runtime eksternal pada level logit/token model
utuh **tidak** dideklarasikan di T36.1; itu milik kualifikasi T36.4.

## 4. Manifest dan konstrain (butir 4)

`GGMLTypes()` yang kini memuat Q6_K secara otomatis mengekstensi tiga hal —
semuanya hanya untuk tipe terpilih ini:

1. `BuildQuantizedCompatibilityManifest` (`src/inference/gguf_compat.go`):
   entri `gguf/<arch llama|mistral|qwen2>/Q6_K/float32` kini ada dengan
   level executable (jalur dekuantisasi referensi), `parity_verified=false`
   (tidak berubah untuk semua entri GGUF), evidence ditambah
   `TestQ6KGoldenDyadicBlocks` + `TestGGUFLoadQ6KReferenceForward`.
   Daftar `Unsupported`: Q6_K dihapus dari kalimat size-registered dan
   diganti catatan eksplisit "direct packed execution pending T36.2".
2. `batchCompatibleQuantTypes` (`gguf_batch.go`): Q6_K kini batch-compatible
   pada level tipe terdekode (Q4_K tetap tidak, diuji).
3. Bukti executable baru: `TestGGUFLoadQ6KReferenceForward`
   (`src/inference/gguf_q6k_test.go`) — fixture sintetis bergaya qwen2 dengan
   tepat satu tensor Q6_K (blok seragam terhitung tangan: semua nilai 4,0),
   dimuat loader dan di-forward sampai generate 3 token. Tanpa bukti ini,
   level executable tidak akan dinaikkan.

Konstrain bentuk/dtype yang melekat: komputasi float32 (preseden semua
entri GGUF), elemen tensor kelipatan 256 (parser), dan — untuk packed di
T36.2 kelak — panjang baris kelipatan 256 per tensor yang diikat.

Koreksi dokumen publik minimal pada `MODEL_INTEROP.md` (registry kini
memuat Q6_K; kalimat K-quant dan kalimat batch-compatibility diperbarui;
klaim packed tetap tertulis sebagai pending T36.2).

## 5. Verifikasi

Host: Windows AMD64, Go `go1.27.4`, HEAD `c58eaf0` + perubahan T36.0/T36.1.

- `go test ./src/interop -run TestQ6K -v -count=1` — PASS (golden dyadic,
  diferensial acak, multi-blok+dot, penolakan, registry). Satu kegagalan
  awal `TestT117ReferenceFixturesPinVersionsAndTolerances` (pin jumlah
  tipe 8) diperbaiki sadar menjadi 9 pada §2, lalu PASS.
- `go test ./src/interop -count=1` — PASS (paket penuh).
- `go test ./src/inference -count=1` — PASS (paket penuh, termasuk
  `TestGGUFLoadQ6KReferenceForward`, manifest, batch-compatibility).
- Smoke file nyata: `TestGGUFRealFileSmoke` pada fixture §5.4 T36.0 kini
  melaporkan `decodableDecoded=289` dari 291 tensor (24 tensor Q6_K kini
  terdekode; 2 tensor melewati batas ukuran harness smoke, seperti sebelumnya
  untuk tipe lain).
- `go test ./src/interop -run=NONE -fuzz=FuzzDequantizeGGMLTensor -fuzztime=10s`
  — PASS, 634.779 execs (fuzzer memilih tipe dari `GGMLTypes()`, sehingga
  Q6_K ikut terfuzz).
- `gofmt -l` bersih; `go vet ./src/interop ./src/inference` bersih.
- Client Ollama 0.40.15 terdeteksi terpasang di host (server tidak jalan
  saat audit) — runtime referensi itu tersedia untuk golden model-level
  T36.4, tidak dipakai pada tahap ini.

Tidak dijalankan di T36.1: race detector, benchmark, kualifikasi checkpoint
nyata end-to-end, dan fuzz berdurasi penuh (milik T36.3/T36.4).
