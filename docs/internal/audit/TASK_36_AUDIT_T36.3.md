# Audit TASK_36 T36.3 — Numerical/Security/Memory Conformance for Q6_K Packed Execution

> **Status:** T36.3 selesai 2026-12-11. Konformance Q6_K untuk decoder
> referensi dan kernel packed terverifikasi bitwise terhadap formula
> independen dan decoder interop, termasuk nilai khusus; fuzz dan
> penolakan malformed lulus; akuntansi memori terukur pada fixture
> sintetis dan checkpoint nyata terpin. Benchmark end-to-end dan matriks
> platform adalah T36.4 (tidak diklaim di sini).
> **Kanonik:** TASK.md: tidak ada ID Pxx untuk T36 / TASK_36.md: T36.3 /
> Off-task: tidak ada. Prasyarat: `TASK_36_AUDIT_T36.0.md`–`T36.2.md`.

## 1. Konformance numerik kernel packed vs referensi (butir 1)

Cakupan baru tahap ini (di luar diferensial acak T36.1/T36.2):

- **Nilai khusus skala super-blok** (`TestPackedQ6KSpecialValuesVsFormula`
  di compute; `TestPackedQ6KSpecialValuesMatchInterop` di inference):
  `d` = +Inf, −Inf, NaN, −0, subnormal terkecil (2^-24), subnormal atas,
  finite maksimum (65504), dan normal — atas blok byte-acak ber-seed,
  dibandingkan terhadap formula per-elemen dan terhadap
  `interop.DequantizeGGMLTensor`. Ini melatih cabang Inf/NaN/subnormal
  pada kedua konversi half (compute dan interop sama-sama mengimplementasikan
  konversi IEEE binary16 yang sama, termasuk tanda nol).
- **Blok tepi kode/skala**: semua kode 0 dengan skala −128, semua kode 63
  dengan skala 127, selang-seling ekstrem, kode tengah dengan skala
  negatif; spot-check konstanta tangan `0.5 · −128 · −32 = 2048`.
- **Dimensi dan ekor**: baris 256, 768, dan 4864 elemen (19 blok, bentuk
  `ffn_down` nyata) terhadap formula; `PackedMatVec` bentuk
  (256×1), (512×3), (768×2), (256×7) dan jalur paralel 1024 baris
  (T36.2); input ekstrem untuk `PackedDot` (1e30, −1e30 berurutan,
  subnormal float32 terkecil, nol).
- **Semantik tipe lama tidak berubah**: suite packed penuh (Q4_0/F32/validasi)
  tetap hijau; pelebaran buffer 32→256 di T36.2 tidak mengubah keluaran.

## 2. Toleransi per-format dan per-operasi (butir 2)

Ditetapkan dari konstruksi aritmetika yang sama dan bukti diferensial
di atas — bukan dari pengamatan satu contoh:

| Operasi | Pembanding | Toleransi terdeklarasi | Dasar |
| --- | --- | --- | --- |
| `decodeQ6KBlock` / `DecodePackedRow` (compute) | formula per-elemen independen; `interop.DequantizeGGMLTensor` | **bitwise persis** untuk finite; **kelas NaN sama** untuk NaN (payload/tanda NaN tidak diasertakan) | urutan operasi float32 identik (`d·skala·(code−32)` kiri-ke-kanan) pada kedua implementasi |
| `PackedDot` (compute) | jumlah manual float64 sekuensial atas nilai terdekode | **persis (selisih 0)** | akumulator float64 urutan yang sama |
| `PackedMatVec` (compute) | referensi per baris, termasuk jalur paralel | **persis setelah cast float32** | paralelisme hanya di antara baris; urutan dalam baris tidak berubah |
| `DotGGMLTensorFloat32` (interop) | jumlah manual | \|selisih\| ≤ `1e-6·max(1,\|jumlah\|)` | deklarasi T36.1; aktual terukur 0 |
| `PackedLinear.Forward` Q6_K | dekuantisasi penuh interop | \|selisih\| ≤ `1e-9` absolut pada input yang terepresentasi eksak di float32 (aktual 0) | `PackedLinear` mengonversi input float64→float32 per elemen — kontrak lama semua tipe packed; untuk input float64 arbitrer, batasnya adalah galat kuantisasi konversi itu, bukan dekode Q6_K |
| `PackedEmbedding.Forward` Q6_K | baris terdekode referensi | persis | memakai `DecodePackedRow` yang sama |

Toleransi paritas **token/logit terhadap runtime eksternal** tetap belum
dideklarasikan; itu milik kualifikasi T36.4 dengan golden baru untuk
file Q6_K (golden Q4_0 TASK_30 tidak dapat dipindahkan, audit T36.0 §3).

## 3. Fuzz, malformed, overflow, budget (butir 3)

Fuzz yang dijalankan pada host audit (Windows AMD64, Go 1.27.4), tanpa
temuan dan tanpa polusi corpus baru di repo:

| Target | Durasi | Eksekusi | Hasil |
| --- | --- | --- | --- |
| `FuzzDequantizeGGMLTensor` (interop; memilih tipe dari `GGMLTypes()`, kini termasuk Q6_K) | 60 dtk | 3.528.465 | PASS |
| `FuzzPackedQ6KDecode` (compute; baru di T36.3 — invariant: tak panic, panjang tepat, nilai = formula) | 30 dtk | 4.749.718 | PASS |
| `FuzzGGUFParse` (interop; metadata + info tensor) | 30 dtk | 1.204.012 | PASS |

Penolakan teruji (selain kasus T36.1: payload 209/211 byte, elemen
255/negatif, blok pendek):

- **Metadata malformed** (`TestGGUFQ6KMalformedMetadataRejected`):
  tensor Q6_K berdimensi 100×4 (400 elemen, bukan kelipatan 256) ditolak
  parser dengan `ErrInvalidArgument`; tipe tak dikenal (id 99) ditolak;
  berkas valid yang terpotong 16 byte terakhir ditolak.
- **Overflow aritmetika** (`TestPackedQ6KOverflowArithmetic`): elemen
  terbesar yang sah (kelipatan 256 ≤ MaxInt64) menghasilkan byte-size
  tepat tanpa panic; `PackedMatVec` dengan `outDim` raksasa ditolak
  `ErrShapeOverflow` **sebelum** alokasi keluaran; baris negatif ditolak.
  (Cabang overflow `elemen/256·210` sendiri tidak tercapai untuk Q6_K
  karena 210 < 256 — dicatat sejak T36.1 dan penjaga generiknya tetap ada.)
- **Budget exhaustion**: selain heap kecil (T36.2), ditambah fase budget
  *mapped* kecil (8 byte) pada load packed Q6_K: ditolak
  `ErrMemoryLimit` dan kedua reservasi kembali nol
  (`TestGGUFLoadQ6KBudgetPacked` kini dua fase gagal + satu fase cukup +
  pelepasan bersih setelah `Close`).

## 4. Pengukuran memori (butir 4)

Metode: jumlah deterministik dari parser/proyektor untuk resident;
`runtime.MemStats` untuk heap Sys/TotalAlloc; `storage.ResidentBytes`
untuk RSS. Angka RSS/alokasi request bersifat observasional (satu host,
satu run) dan tidak dijadikan ambang CI.

### 4.1 Sintetis deterministik (selalu teruji di CI)

`TestGGUFQ6KPackedResidentAccounting`: proyektor `ffn_down` Q6_K terikat
memegang **840 byte** resident (4 blok × 210) vs ekuivalen F32
**4.096 byte** (1024 elemen × 4) untuk tensor yang sama; model dense
menghitung 0 proyektor packed.

### 4.2 Checkpoint nyata terpin (env-gated, dijalankan 2026-12-11)

`TestGGUFRealQ6KMemoryMeasurement` pada file §5.4 audit T36.0
(650.379.104 byte):

| Ukuran | Nilai terukur |
| --- | --- |
| Payload per tipe (parser) | F32 286.208 B; Q6_K 85.800.960 B; Q8_0 558.344.192 B (total 644.431.360 B, 630.167.424 elemen) |
| Proyektor packed terikat (paruh blok q/k/v/o + ffn gate/up/down × 24 lapis) | 168 |
| **Resident packed proyektor tersebut** | **354.859.008 B** |
| Ekuivalen F32 aritmetik tensor yang sama (elemen×4) | 1.431.306.240 B (packed = 24,8% darinya) |
| `HeapAlloc` proses sesudah load packed | 898.440.152 B |
| `Sys` (virtual obtained, **bukan RSS**) sesudah load | 5.696.682.232 B |
| Kumulatif `TotalAlloc` selama jendela load (termasuk salinan transien) | 10.327.091.832 B / 199.369 malloc |
| RSS (`storage.ResidentBytes`) | **tidak tersedia di Windows**: helper repo di platform ini adalah stub yang mengembalikan `ErrUnsupportedBackend` (`src/storage/resident_windows.go`); delta tercatat −1. Implementasi Linux membaca `/proc/self/statm` untuk dijalankan CI nanti |

Pembacaan jujur atas angka-angka itu:

- `HeapAlloc` sesudah load (≈898 MB) terurai konsisten menjadi resident
  packed 355 MB + tensor embedding tied yang tetap dense (±544,5 MB =
  136.134.656 elemen × 4) + sisanya. Traversal parameter pada pengukuran
  ini hanya menemukan 286.208 B parameter norms/bias — traversal
  `Parameters()` tidak menghitung embedding tied tersebut, jadi dekomposisi
  ini labelnya **inferensi aritmetik**, bukan hasil traversal. Intinya
  tetap: mode packed menghilangkan salinan F32 untuk 168 proyektor,
  bukan untuk embedding tied.
- Churn kumulatif 10,3 GB selama load adalah **byte transien kumulatif**
  (salinan `TensorBytes` per tensor + salinan konstruktor packed +
  dekuantisasi embedding dense + cache materialisasi), bukan resident.
  Menguranginya adalah pekerjaan optimasi lanjutan; di sini ia dicatat
  agar tidak ada yang mengklaim load packed "tanpa salinan sama sekali".
- **Alokasi level request**: request generate kedua (sesudah warmup)
  3 token tercatat `TotalAlloc` delta 2.916.523.800 B (~972 MB/token,
  2.656.725 malloc). Ini **bukan** biaya kernel packed: workspace kernel
  per `PackedMatVec` hanya 5.576 B/op, 22 allocs/op (benchmem bentuk
  4864×896, T36.2). Delta generator itu didominasi mesin di luar kernel
  (konstruksi generator di dalam jendela ukur + tape/transformer
  per-langkah) dan berlaku untuk jalur dense maupun packed pada
  generator yang sama. Penyebab pastinya (profil alokasi) adalah
  pekerjaan T36.4; angka ini dicatat sebagai temuan pengukuran terbuka,
  bukan diatribusikan ke Q6_K.
- Workspace sementara kernel: keluaran `outDim×4` B + buffer blok
  tumpukan 256×4 B (tidak heap per benchmem) +, pada `PackedLinear`,
  buffer konversi baris `inDim×4` B yang dipakai ulang per baris.

## 5. Verifikasi

- `go test ./src/compute -run TestPackedQ6K -v -count=1` — PASS (termasuk
  nilai khusus, blok tepi, dimensi/ekor, input ekstrem, overflow).
- `go test ./src/inference -run Q6K -v -count=1` — PASS (termasuk
  khusus-vs-interop, metadata malformed, resident accounting, budget
  dua fase). Suite penuh ketiga paket dijalankan pada penutupan tahap.
- Fuzz: tiga target di §3 — PASS tanpa temuan.
- Pengukuran nyata: `TestGGUFRealQ6KMemoryMeasurement` — PASS, angka §4.2.

Tidak dijalankan di T36.3: benchmark end-to-end dan profil alokasi
generator (T36.4), matriks platform native (CI di T36.4), dan fuzz
semalam/berdurasi panjang.
