# Audit TASK_36 T36.0 — Existing Packed-Path Trace, Rejection Inventory, and Format Selection

> **Status:** T36.0 selesai 2026-12-11. Keputusan: **GO — pilih tepat satu tipe: Q6_K**,
> dengan fixture checkpoint nyata yang terpin pada §5. T36.1–T36.4 belum dimulai;
> dokumen ini tidak mengklaim dukungan Q6_K apa pun (decoder, kernel packed, dan
> eksekusi end-to-end adalah pekerjaan T36.1–T36.4).
> **Kanonik:** TASK.md: tidak ada ID Pxx untuk T36 (terindeks di §3.2) /
> TASK_36.md: T36.0 / Off-task: tidak ada.
> **Baseline kode:** `main` @ `c58eaf0` (working tree bersih sebelum audit ini).
> **Dependensi:** TASK_28 selesai (2026-12-09), TASK_30 selesai (2026-12-10).

## 1. Ruang lingkup dan metode

T36.0 hanya audit dan keputusan desain. Tidak ada kode produksi yang diubah.
Metode: penelusuran sumber per file:baris, sensus tensor tiga file GGUF nyata
dengan parser GoTorch sendiri (`interop.ParseGGUFFile`, env-gated, alat sensus
sementara yang dihapus setelah pengukuran), dan verifikasi hash SHA-256 file kandidat.

## 2. Jejak enam tipe packed yang sudah ada (T36.0 butir 1)

Jalur produksi penuh untuk Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q8_1, dari file ke eksekusi:

1. **Parser/registry** — `src/interop/gguf.go:280-284` menghitung `byteSize` tiap
   tensor via `GGMLTensorBytes`; tipe di luar registry 14 entri di
   `src/interop/ggml.go:46-61` ditolak di sini (parse gagal). Enam tipe di atas
   `decodable=true` (`ggml.go:49-54`); enam tipe-K `decodable=false` (butir §4).
2. **Referensi dekuantisasi Pure Go** — `DequantizeGGMLTensor` (`ggml.go:172-240`)
   dan `DotGGMLTensorFloat32` (`ggml.go:246-272`, buffer blok `[256]float32` di
   baris 257) adalah acuan kebenaran dan jalur dense saat ini.
3. **Binding packed (opt-in)** — `GGUFModelLoader.bindPackedWeights`
   (`src/inference/gguf_packed.go:59`): `packedGGMLTypeOf` (baris 20-37) memetakan
   tepat enam tipe ke `compute.PackedGGMLType`; hanya bila
   `LoadOptions.PackedWeights` true (baris 76), proyeksi rank-2 (q/k/v/output,
   ffn gate/up/down, LM head untied baris 207-220) diganti `nn.PackedLinear`,
   dan `token_embd.weight` untied diganti `nn.PackedEmbedding` (baris 110-141).
   Tensor yang kembali "tidak eligible" tetap jalur dense.
4. **Modul nn** — `nn.NewPackedLinear` (`src/nn/packed.go:46-63`) memvalidasi
   panjang persis `PackedRowBytes(Type,In)*Out` (overflow-checked) lalu
   **menyalin** byte packed (`append([]byte(nil), ...)`, baris 80);
   `NewPackedEmbedding` (`src/nn/packed_embedding.go:39-76`) sama (salinan baris 73).
   Keduanya inference-only: output adalah leaf non-differentiable; tidak ada
   gradien yang mengalir ke input lewat bobot packed.
5. **Kernel** — `compute.PackedMatVec` (`src/compute/packed.go:173-239`) memanggil
   `PackedDot` per baris (paralel atas baris output untuk pekerjaan besar,
   akumulator float64 per baris, hasil bit-identik jalur sekuensial);
   `decodePackedBlock` (baris 241-315) mendekode satu blok 32 elemen.
   Forward `PackedLinear` membaca snapshot input lalu
   `PackedMatVec` per langkah waktu (`src/nn/packed.go:138-170`).
6. **Jalur sumber tensor (terpisah dari binding di atas)** —
   `GGUFTensorSource.DotPackedFloat32`/`MatVecPackedFloat32`
   (`src/inference/gguf_tensor_source_part2.go:92-191`) memakai
   `interop.DotGGMLTensorFloat32` per baris dari sumber mmap/`ReadTensorRow`
   dengan fallback eksplisit `usedPacked=false` + error untuk tipe/shape yang
   tidak didukung. Ini jalur level-sumber, bukan jalur yang dipakai
   `bindPackedWeights` (jalur binding memakai `compute.PackedMatVec` langsung
   atas byte dari `TensorBytes`). Keduanya harus diperhitungkan di T36.2 agar
   tidak ada dua implementasi decoder K yang berbeda.

**Implikasi ukuran baris untuk T36.2:** `src/compute/packed.go` 345 baris dan
`src/interop/ggml.go` 351 baris (batas praktis 395). Decoder Q6_K 256-elemen
tidak muat sebagai tempelan nyaman; T36.1/T36.2 harus memakai file baru
(mis. `ggml_q6k.go` / `packed_q6k.go`) dan menyelesaikan asumsi blok-32,
terutama `blockValues [32]float32` di `PackedDot` (`packed.go:103`) dan
`decodePackedBlock` yang menolak panjang segmen ≠ `blockElems` (`packed.go:246-248`).

## 3. Rekonsiliasi bukti TASK_28 dan TASK_30 (T36.0 butir 2)

- **TASK_28 (selesai)** sudah menetapkan kebijakan baseline: kolektor
  `.github/scripts/collect-benchmarks.ps1` pada commit bersih teridentifikasi,
  median + dispersi dari banyak sampel, gerbang regresi
  `PERFORMANCE_BASELINES.md:133-135` (regresi median ≥10% pada CV ≤20% =
  hard failure; alokasi >10% = hard failure; baseline tidak maju saat gagal).
  T36.4 mewarisi kebijakan ini persis; **tidak ada harness benchmark baru**.
- **TASK_30 (selesai)** sudah mengimplementasikan dan mengkualifikasi jalur
  packed Q4_0 end-to-end pada checkpoint nyata Qwen2.5-0.5B-Instruct Q4_0
  (file 428.730.208 byte, SHA-256 `7671c0c3…ed`, 291 tensor: Q4_0×169, F32×121,
  Q8_0×1; kualifikasi packed-mode 52,55 dtk, kualitas 4/4 prompt, paritas token
  pertama 3/4 vs Ollama 0.40.15 terpin — `TASK_30.md` §T30.4). **Implementasi dan
  tes Q4_0/Q8_0 yang sudah ada itu bukan pekerjaan TASK_36** dan tidak dihitung
  ulang di sini.
- **Golden TASK_30 tidak dapat dipindahkan ke fixture T36.** Token emas tersebut
  terpin pada byte file Q4_0; file Q6_K adalah kuantisasi berbeda dari model
  yang sama sehingga outputnya tidak wajib identik. T36.4 wajib membuat golden
  referensi independen baru untuk file Q6_K (runtime referensi terpin atau
  paritas packed-vs-referensi-dekuantisasi GoTorch + cek kualitas), bukan
  memakai ulang golden Q4_0.

## 4. Inventarisasi penolakan K-quant/IQ saat ini (T36.0 butir 3)

| Lapisan | Lokasi | Perilaku untuk Q2_K…Q8_K / IQ |
| --- | --- | --- |
| Parser GGUF | `src/interop/gguf.go:281-284` via registry `ggml.go:46-61` | K (`10–15`): lolos enumerasi karena terdaftar ukuran-saja. IQ/BF16/di luar registry: `GGMLTensorBytes` menolak → **seluruh parse gagal**. |
| Dekuantisasi referensi | `src/interop/ggml.go:177-179`, `decodeGGMLBlock:279-281` | `decodable=false` → `ErrUnsupportedOperation` ("size-registered… no decoder"). `TensorFloat32` (`gguf_part2.go:168-177`) meneruskannya. |
| Kernel packed | `src/compute/packed.go:40-49, 59-65` | ID K tidak ada di `packedTypeInfos` → `ErrUnsupportedOperation`; `PackedRowBytes`/`PackedDot`/`PackedMatVec`/`new PackedLinear` semua menolak di pintu yang sama. |
| Binding loader | `src/inference/gguf_packed.go:20-37, 76` | `packedGGMLTypeOf=false` → tensor jatuh ke jalur dense. |
| LoadWeights (dense) | `src/inference/gguf_model_part4.go:76-118` → `GGUFTensorSource.Materialize` (`gguf_tensor_source.go:53`) → `TensorFloat32` | Satu tensor-K saja menggagalkan **seluruh load** (kedua mode: `PackedWeights` on/off, karena binding menolaknya ke dense). Model K-quant saat ini tidak bisa dimuat sama sekali, bukan "dimuat dengan fallback". |
| Jalur sumber packed | `gguf_tensor_source_part2.go:116-121, 184-187` | `DotGGMLTensorFloat32` menolak → fallback eksplisit `usedPacked=false`+error ke pemanggil (materialisasi penuh, yang ikut gagal di baris atas). |
| Manifest kompatibilitas | `src/inference/gguf_compat.go:169-188, 239-246` | Entri dibangun dari `interop.GGMLTypes()` (`ggml.go:84-89`, tepat 8 tipe); K tertulis di `Unsupported` baris 240; IQ baris 241. Konsekuensi desain: menambahkan Q6_K ke `GGMLTypes()` otomatis menambah entri manifest — T36.1/T36.4 harus menaikkan levelnya hanya dengan bukti eksekusi, dan hanya untuk tipe terpilih. |
| Batch compatibility | `src/inference/gguf_batch.go:73-80, 170-171` | Himpunan dibangun dari `GGMLTypes()` yang sama; tipe-K ditolak dengan alasan eksplisit (diuji di `gguf_batch_test.go:151-152`). |
| Dokumen publik | `MODEL_INTEROP.md:218`; `gguf_compat.go:240`; `KNOWN_LIMITATIONS.md:61`; `MEMORY_MODEL.md:43` | Matriks dukungan saat ini jujur soal K ("no decoder yet"). **Dua dokumen terakhir tertinggal dari kode**: masih menulis wiring transformer/loader packed "tertunda" padahal `gguf_packed.go` + bukti TASK_30 membuktikan sudah terikat. Koreksi dokumen publik adalah pekerjaan butir T36.4 (support matrix), tidak dilakukan di T36.0. |

## 5. Sensus checkpoint nyata dan seleksi (T36.0 butir 4)

Sensus memakai parser GoTorch sendiri pada byte file yang terunduh persis
(bukan metadata iklan repo). Agregat per tipe (payload = byte tensor menurut
layout blok registry):

### 5.1 Baseline yang sudah didukung — Qwen2.5-0.5B Q4_0 (TASK_30, blob lokal)

File baseline (sha `7671c0c3…ed`) berukuran 428.730.208 B; 291 tensor; total 630.167.424 elemen:
Q4_0×169 (78,39% elemen), Q8_0×1 (21,60%), F32×121 (0,01%). Semua terdekode;
tidak ada masalah keterbagian baris. Ini baseline yang **tidak** dihitung
sebagai pekerjaan baru.

### 5.2 Kandidat awal yang digugurkan — Qwen2.5-0.5B `q4_k_m` (repo sama, revisi sama)

File `qwen2.5-0.5b-instruct-q4_k_m.gguf`, 491.400.032 B,
SHA-256 `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`:
291 tensor, 630.167.424 elemen — Q5_0×133 (61,57% elemen, 54,95% payload),
Q8_0×13 (21,82%), **Q6_K×12 (8,30%)**, **Q4_K×12 (8,30%, 6,06% payload)**, F32×121.
Kedua belas tensor Q4_K dan kedua belas Q6_K adalah `ffn_down.weight` lapis
tertentu. Penyebabnya terukur: dimensi baris 896 (hidden) tidak habis dibagi
blok K 256, sehingga resep K-quant llama.cpp menurunkan tensor-tensor itu ke
Q5_0/Q8_0 dan hanya `ffn_down` (baris 4864 = 19×256) yang bertahan sebagai K.

**Kesimpulan keras:** memilih Q4_K dari file ini **tidak** membuat file bisa
dieksekusi end-to-end dengan "tepat satu tipe baru", karena 12 tensor Q6_K
tetap menggagalkan load (§4). Ini persis jebakan campuran-tipe yang
diperingatkan TASK_36 §1.

### 5.3 Blob lokal lain yang digugurkan — qwen3vl (Ollama, digest lokal saja)

Blob `sha256-ebabfa59…de` (1.889.496.384 B): arsitektur `qwen3vl` (tidak ada di
`ggufArchitectureSet` `src/inference/gguf_model.go:46`, yang hanya
llama/mistral/qwen2), multimodal; 721 tensor: Q4_K×180 (57,22% elemen),
Q6_K×41 (24,83%), F16×130 (17,93%), F32×370. Q4_K memang prevalen di sini,
tetapi: provenance lokal hanya digest blob tanpa revisi upstream/lisensi
terpin, arsitektur vision tidak didukung loader, dan memilihnya mencampur dua
pekerjaan (dukungan arsitektur + kuantisasi) melanggar irisan vertikal
terkecil. **Digugurkan untuk irisan pertama**; dicatat sebagai bukti bahwa
prevalensi Q4_K nyata ada di ekosistem, bukan sebagai fixture T36.

### 5.4 Tipe terpilih — Q6_K pada `qwen2.5-0.5b-instruct-q6_k.gguf`

| Atribut | Nilai |
| --- | --- |
| Repo / revisi | `Qwen/Qwen2.5-0.5B-Instruct-GGUF` @ `9217f5db79a29953eb74d5343926648285ec7e67` (revisi yang sama dengan fixture TASK_30) |
| File | `qwen2.5-0.5b-instruct-q6_k.gguf`, 650.379.104 B |
| SHA-256 (terukur dari byte terunduh) | `2f82233630c349ccf6b8daccf48f9a7865713d9f08a2eadfa456cebe9b97c7f5` |
| Lisensi | Apache-2.0 (tag `license:apache-2.0` pada metadata repo terpin) |
| Arsitektur | `qwen2` — sudah didukung loader dan jalur TASK_30 (tokenizer, tied head, biases) |
| URL (revisi terpin) | `https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q6_k.gguf` |

Sensus file ini (parser GoTorch, 291 tensor, 630.167.424 elemen,
payload tensor total 644.431.360 B):

| Tipe | Tensor | % elemen | % payload | Status GoTorch kini |
| --- | --- | --- | --- | --- |
| Q8_0 | 146 | 83,39 | 86,64 | Sudah terdekode + packed |
| **Q6_K** | **24** | **16,60** | **13,31** | **Baru — objek T36.1/T36.2** |
| F32 | 121 | 0,01 | 0,04 | Sudah terdekode |

24 tensor Q6_K itu persis `blk.0…blk.23.ffn_down.weight` (satu per lapis,
baris storage 4864, habis dibagi 256). Tidak ada masalah keterbagian baris
pada tipe mana pun di file ini. **Sifat penentunya:** semua tipe selain Q6_K
sudah dapat dieksekusi hari ini, sehingga menambah tepat satu decoder Q6_K
membuat checkpoint ini dapat dimuat dan dieksekusi end-to-end — kriteria
"gugus tepat satu tipe" TASK_36 terpenuhi secara harfiah, yang tidak
dipenuhi kandidat Q4_K pada §5.2 maupun §5.3.

Cakupan operator baru: proyeksi yang terikat packed baru adalah
`ffn_down` ×24 (dari 170 proyeksi rank-2 yang terkuantisasi); sisanya tetap
packed lewat Q8_0 yang sudah ada. Embedding/head `qwen2` bertumpu pada
Q8_0/F32 yang sudah didukung. Jadi manfaat langsung Q6_K secara struktural
terbatas dan terukur (bukan klaim kernel "K-quant umum").

## 6. Keputusan (T36.0 butir 5)

**GO. Tipe pertama yang dipilih: Q6_K. Fixture kualifikasi: §5.4.**
Alasan ringkas: (1) checkpoint nyata terpin + Apache-2.0 + revisi sama dengan
fixture TASK_30 (provenance dan jalur loader/arch/tokenizer sudah teruji);
(2) tepat satu tipe baru membuka eksekusi end-to-end karena tipe lain sudah
didukung — tidak ada tipe-K kedua yang menggagalkan load; (3) cakupan
operator jelas (`ffn_down` semua lapis) dengan baris yang terbukti habis
dibagi 256; (4) layout blok Q6_K (256 elemen/210 byte, registry `ggml.go:59`)
tidak membawa minimum terpisah dan bidang skala 6-bit sekompleks
Q4_K — risiko salah tafsir terendah di keluarga-K untuk irisan pertama
(rincian byte-packing tetap wajib dipin dari referensi independen di T36.1,
belum diasumsikan benar di dokumen ini).

Manfaat yang **diharapkan** (hipotesis untuk diverifikasi T36.3/T36.4, bukan
klaim hasil): payload packed tensor Q6_K adalah 210/256 = 0,8203 B/elemen
dibanding 4 B/elemen untuk salinan F32 hasil dekuantisasi referensi
(−79,5% pada tensor-tensor itu) dan 34/32 = 1,0625 B/elemen dibanding
encoding Q8_0 (−22,8%); payload seluruh file 644.431.360 B dibanding
±2,52 GB dekuantisasi F32 penuh 630.167.424 elemen. Apakah jalur packed
Q6_K mengalahkan jalur referensi-dekuantisasi pada beban perwakilan dengan
ambang materialitas TASK_28 (≥10%, CV ≤20%, tanpa regresi alokasi >10%)
hanya boleh diklaim dari pengukuran T36.4.

**Pemicu NO-GO / berhenti yang disepakati di muka** (baru dicatat di sini,
putusan tetap di tahapnya): golden independen Q6_K tidak bisa dipin di
T36.1; census fixture berubah (hash menyimpang); T36.4 tidak mencapai
ambang materialitas apa pun dan tidak ada manfaat memori terukur —
dalam kasus itu hasil yang jujur adalah mendukung Q6_K hanya pada level
yang benar-benar terverifikasi atau menunda, bukan menaikkan klaim.

**Tidak dipilih sekarang:** Q4_K (§5.2 tidak membuka file; §5.3 salah
arsitektur/provenance), Q2_K/Q3_K/Q5_K (file ada di repo yang sama tetapi
tidak disensus; tidak ada bukti prevalensi yang lebih baik dari Q6_K pada
arsitektur yang didukung, dan Q5_K/Q2_K membawa kompleksitas layout lebih
tinggi), Q8_K (tipe aktivasi llama.cpp; tidak ditemukan sebagai tensor bobot
pada file kandidat), IQ-family (tidak terdaftar di parser; banyak varian +
importance matrix; di luar irisan satu-tipe).

## 7. Ruang lingkup lanjutan yang diturunkan dari audit (bukan pekerjaan T36.0)

- **T36.1:** kontrak format Q6_K (layout blok 210 B: skala super-blok,
  sub-skala, kode 6-bit — dipin bit-per-bidang dari referensi ggml
  independen), decoder referensi Pure Go baru (file terpisah; `decodable`
  hanya untuk Q6_K; penolakan truncated/overflow tetap), fixture golden
  per-blok dari referensi independen dengan toleransi per-operasi.
  Manifest: menaikkan Q6_K dari `Unsupported` hanya setelah eksekusi
  terverifikasi T36.2/T36.4, bukan saat decoder selesai.
- **T36.2:** jalur packed `compute` untuk blok 256 (perbaiki asumsi
  `[32]float32` tanpa mengubah semantik enam tipe lama), satu titik
  implementasi decoder yang dipakai bersama jalur binding dan jalur
  sumber-tensor (§2 butir 6), alias `packedGGMLTypeOf` += Q6_K saja,
  fallback referensi eksplisit dengan alasan terlihat, uji cancel/
  konkuren/close/budget.
- **T36.3/T36.4:** konformansi numerik vs decoder referensi (nilai tepi,
  ekor, dimensi), fuzz decoder, akuntansi memori terpisah
  (resident packed vs salinan dekuantisasi vs workspace vs RSS),
  benchmark end-to-end file §5.4 vs jalur dekuantisasi pada host yang sama
  memakai kolektor TASK_28, matriks Windows AMD64/Linux AMD64/Linux ARM64
  lewat CI native, dan koreksi dua dokumen publik yang tertinggal di §4.

## 8. Bukti verifikasi T36.0

Host: Windows AMD64, Go `go1.27.4`, HEAD `c58eaf0`, tree bersih sebelum audit.

- Sensus ketiga file di §5 via `interop.ParseGGUFFile` (test env-gated
  sementara, output `CENSUS …`); hash §5.2/§5.4 dari `Get-FileHash` atas byte
  yang diunduh dari URL revisi-terpin §5.4; ukuran hasil unduhan sama persis
  dengan metadata LFS repo (650.379.104 B dan 491.400.032 B).
- `go test ./src/compute -run TestPacked -count=1` — PASS.
- `go test ./src/inference -run Packed -count=1` — PASS (termasuk
  `TestPackedLinearMatchesDequantizedReference`).
- `go test ./src/interop -run 'TestGGMLRegistry|TestDequantize|TestDotGGML' -count=1` — PASS.
- `go test ./src/inference -run 'TestBuildQuantizedCompatibilityManifest|TestQuantizedCompatibilityManifestDeterministicAndTamper' -v -count=1` — PASS.
- `gofmt -l` bersih dan `go vet ./src/interop ./src/compute ./src/inference` bersih
  pada keadaan audit (termasuk file sensus sementara, yang kemudian dihapus).
- File checkpoint tidak di-vendor ke repo (unduhan lokal di luar repo, pola
  yang sama dengan fixture TASK_30); pin SHA-256 di §5.4 adalah mekanisme
  provenance-nya untuk T36.1/T36.4.
