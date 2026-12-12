# Audit TASK_41 T41.0 — Existing Quantization Audit, Pinned Fixture Selection, Scope Record, and Shared/Specific Separation

> **Status:** T41.0 selesai 2026-12-12. Keputusan: **GO bersyarat per format** dengan
> fixture terpin di §3 — syaratnya sensus byte-file terunduh di awal T41.2/T41.3
> (§6). Dokumen ini adalah audit gerbang: tidak menulis kode produksi, tidak
> mengubah decoder yang ada, dan **tidak mengklaim dukungan GPTQ/AWQ/EXL2 apa pun**
> (adapter registry, metadata contract, checkpoint assembly, dan eksekusi model
> tetap pekerjaan T41.1–T41.5).
> **Kanonik:** TASK.md: tidak ada ID Pxx untuk T41 (terkait lewat P18/TASK_14 T14.8) /
> TASK_41.md: T41.0 / Off-task: tidak ada.
> **Baseline kode:** `main` @ `02d0063`. Working tree kotor dari pekerjaan lain
> (TASK_39/TASK_40 dkk.), tetapi file yang diaudit di sini
> (`src/quantization/{gptq,awq,exl2}.go`, `src/interop/{gptq,quantized_linear}.go`,
> `TASK_41.md`) tidak termodifikasi; verifikasi §8 dijalankan pada keadaan itu.
> **Dependensi:** TASK_4 (kebijakan FP8/dtype), TASK_14/T14.8 (subset decoder —
> lihat §2), TASK_28 selesai, TASK_30 selesai, TASK_32 selesai (subset llama
> SmolLM2 saja), TASK_36 selesai (Q6_K), TASK_38 selesai, TASK_39 dinyatakan
> selesai di dokumennya.

## 1. Ruang lingkup dan metode

T41.0 hanya audit dan keputusan desain, sesuai acceptance-nya: rencana tidak
boleh menduplikasi decoder yang sudah ada dan tidak boleh mengklaim semua
varian producer. Metode: penelusuran sumber per file:baris atas
`src/quantization`, binding `src/interop`, jalur packed TASK_36, loader HF
TASK_32, dan kontrak artefak TASK_38; eksekusi test yang sudah ada sebagai
bukti perilaku kini (§8); verifikasi metadata fixture lewat Hugging Face Hub
API pada 2026-12-12 (repo, revisi, `config.json` pada revisi terpin, dan
tree LFS per file). **Byte weight belum diunduh di T41.0** — sensus tensor
per file adalah langkah pertama T41.2/T41.3 dan sekaligus pemicu NO-GO di
§6, bukan pekerjaan yang diasumsikan selesai di sini.

## 2. Audit existing (T41.0 butir 1)

### 2.1 Decoder Pure Go yang sudah ada (TASK_14 T14.8)

Ketiga format sudah memiliki decoder referensi Pure Go di `src/quantization`
(bukan pekerjaan baru T41), dengan subset eksplisit dan penolakan varian di
luar subset:

| Aspek | GPTQ (`gptq.go`, 199 baris) | AWQ (`awq.go`, 126 baris) | EXL2 (`exl2.go`, 205 baris) |
|---|---|---|---|
| Fungsi | `DequantizeGPTQWeight` (`gptq.go:42`) | `DequantizeAWQWeight` (`awq.go:45`) | `DequantizeEXL2Weight` (`exl2.go:42`) |
| Tensor masuk | `qweight`, `scales`, `qzeros` opsional, `g_idx` opsional | `qweight`, `qzeros`, `scales` (semua wajib) | `q_weight`, `q_scale`, `q_scale_max`, `q_groups`, `q_invperm` (semua wajib) |
| Bit width | 2/4/8 (`gptq.go:46`) | 2/4/8 (`awq.go:51`) | Per grup 2/3/4/5/6/8, dibaca dari `q_groups` (`exl2.go:143-146`) |
| Group size | Harus membagi input; `-1` = satu grup penuh (`gptq.go:73-79`) | Sama (`awq.go:72-79`) | `GroupSizes` per grup dari config pemanggil (`exl2.go:55-61`) |
| Sumbu packing | Sepanjang **input** (`qweight` `[in/pf, out]`) | Sepanjang **output** (`qweight` `[in, out/pf]`) | Bitstream per **kolom** per grup (`pack_columns`) |
| Konvensi zero | Asimetris: tersimpan +1 (`gptq.go:140-141`); simetris bila `qzeros` nil: `2^(bits-1)` | Tersimpan apa adanya, tanpa +1 (`awq.go:120`) | Simetris: `2^(bits-1)` per grup (`exl2.go:156`) |
| Fitur khusus | `desc_act`+`g_idx` per baris (`gptq.go:118-137`) | Interleave 4-bit `[0,2,4,6,1,3,5,7]` di-undo (`awq.go:25-31,101-108`) | `q_invperm` unscrambling (`exl2.go:87-98`); skala `qscale²·q_scale_max/256` half upstream (`exl2.go:199-205`) |
| Ditolak eksplisit | Sparse; bits lain; `g_idx` tanpa `desc_act`; `g_idx` di luar rentang | Packing non-GEMM (`gemv`/`gemv-fast`/`llm-awq`/`marlin`/`awq_marlin`) | Sparse; bits 7/lain; `q_invperm` bukan permutasi; `qscale` di luar [1,16] |

Syarat dtype dan bentuk divalidasi terhadap metadata tensor sebelum nilai
dibaca: `qweight`/`qzeros`/`g_idx` I32, `scales` F16/F32 dengan penolakan
non-finite (`gptq.go:162-199`, dipakai bersama GPTQ+AWQ), `q_scale_max` F16,
`q_groups` I16. Token-token ini didukung pada level storage
(`src/interop/dtype_matrix.go:61-68`: I16/I32/F16 experimental-direct). Hasil
ketiga decoder selalu F32 `[out, in]`. Fixture yang ada bersifat buatan
tangan (hand-computed golden): GPTQ 2/4/8-bit + desc_act + simetris
(`gptq_test.go:55-221`), AWQ interleave 4-bit + natural 8-bit
(`awq_test.go:22-128`), EXL2 permutasi 4-bit + 3-bit lintas kata
(`exl2_test.go:59-168`), plus penolakan antar-skema
(`scheme_rejection_test.go:14-144`). Semua lulus pada keadaan audit (§8).
**Tidak ada satu pun fixture dari checkpoint nyata terpin** — celah utama
inilah yang ditutup T41.2/T41.3, bukan decoder-nya.

### 2.2 Binding per-Linear di interop

`DequantizeGPTQLinearWeight` (`src/interop/gptq.go:20`) dan
`DequantizeAWQLinearWeight`/`DequantizeEXL2LinearWeight`
(`src/interop/quantized_linear.go:36,65`) mengambil tensor dari peta bernama
berdasarkan `<prefix>.qweight` dsb. tanpa membuka file apa pun. Kontrak
ownership-nya sudah dinyatakan di doc comment-nya: hasil **owned** (pemanggil
menutup), input **borrowed** (tidak ditutup). Dua catatan audit:

- Penelusuran `DequantizeGPTQ|AWQ|EXL2` di seluruh `src/` menemukan pemanggil
  **hanya di test** — tidak ada wiring produksi ke loader, inference, atau
  transformer mana pun. Binding ini adalah komponen, bukan jalur eksekusi.
- Doc comment decoder di `src/quantization` sendiri belum menyatakan kelas
  ownership secara eksplisit (baru lapisan interop yang menyatakan).
  T41.1/T41.2 wajib menambahkannya per `.agent/rules/02-tensor-memory.md`.

### 2.3 Jalur packed-weight (TASK_36) — terpisah, bukan untuk format ini

Jalur packed yang sudah ada adalah packed **GGML block** untuk GGUF:
`packedGGMLTypeOf` (`src/inference/gguf_packed.go:20-37`, termasuk Q6_K dari
TASK_36), kernel `compute.PackedMatVec`/`PackedDot`
(`src/compute/packed.go:92,177`), dan modul `nn.PackedLinear`. Jejak penuhnya
sudah tercatat di audit TASK_36 T36.0 §2 dan tidak diulang di sini.
Kesimpulan untuk T41: **tidak ada kernel packed GPTQ/AWQ/EXL2**; satu-satunya
jalur eksekusi format-format ini hari ini adalah dekuantisasi penuh ke F32
lalu Linear dense. T41.4 hanya boleh menambah kernel packed bila beban kerja
target membenarkannya (§5 TASK_41), dengan decoder Pure Go tetap sebagai
referensi kebenaran.

### 2.4 Celah integrasi (bukan celah decoder)

1. **Metadata config tidak pernah dibaca otomatis.** Pencarian
   `quantization_config`/`qparams` di `src/` kosong di luar komentar EXL2.
   Bits/group size/`desc_act`/`sym` (GPTQ), `version` packing (AWQ), dan
   `GroupSizes`+`OutFeatures` (EXL2) semuanya disuplai manual pemanggil.
   Sumber metadata per format pada checkpoint nyata dicatat di §3 — baru
   GPTQ/AWQ yang terverifikasi berasal dari `config.json`; asal-usul
   `GroupSizes` EXL2 dari byte checkpoint belum ditelusur dan wajib
   dibuktikan pada sensus T41.3, tidak diasumsikan.
2. **Registry adapter TASK_38 belum mengenal format-format ini.**
   `ArtifactQuantization` (`src/interop/artifact_refs.go:74-80`) hanya
   mencatat `Encoding/Bits/GroupSize/WeightDType/ComputeDType` — cukup untuk
   mendeklarasikan "gptq", tidak cukup untuk memvalidasi scales/zero/index/
   permutasi sebelum alokasi seperti yang dituntut T41.1. Tidak ada adapter,
   tidak ada entri `Statuses()`, tidak ada conformance harness untuk
   ketiganya.
3. **Loader ketat TASK_32 menolak key terkuantisasi** (nama key yang
   diharapkan adalah nama bobot dense; `qweight` dsb. adalah unexpected key),
   dan manifest kompatibilitas (`src/inference/gguf_compat.go`) tidak
   memiliki entri GPTQ/AWQ/EXL2 sama sekali. Tidak ada jalur
   checkpoint→model untuk format ini hari ini.
4. **Fuzz dan benchmark decoder belum ada.** `src/quantization/fuzz_test.go`
   hanya menjangkau `DoubleQuantParams`/`QuantParams`/`NF4`; benchmark di
   paket yang sama hanya int8. T41.5 harus menambah keduanya — bukan
   menemukan yang sudah ada.

## 3. Seleksi fixture terpin (T41.0 butir 2)

Kriteria seleksi: basis model yang sama untuk ketiga format (agar perbandingan
dan wiring arsitektur tidak bercampur dengan variabel lain), ukuran kecil
(0.5B), lisensi terverifikasi, producer resmi bila tersedia, dan metadata
config yang dapat dibandingkan langsung dengan subset §2.1. Ketiganya
berbasis **Qwen2.5-0.5B-Instruct** (qwen2, hidden 896, intermediate 4864,
24 layer, 14 head / 2 KV-head, vocab 151936, tied embeddings — terverifikasi
dari `config.json` masing-masing pada revisi terpin). Ketiga repo membawa
LICENSE dengan oid LFS/git yang sama (`6634c8cc…8ab`, teks Apache-2.0).

| Format | Repo @ revisi terpin | File bobot (ukuran, SHA-256 LFS oid) | Lisensi | Producer / konvensi tercatat |
|---|---|---|---|---|
| GPTQ | `Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4` @ `c34a4a91629f09f73a285f32dbd26106b033c654` | `model.safetensors`, 459.383.592 B, `44a35e86a46fe9735e3d8bc85a3c015a6d5d51dbf9917f907b18593dbe8bac3a` | Apache-2.0 (tag repo + file LICENSE) | Resmi Qwen (AutoGPTQ). `config.json`: bits 4, group_size 128, `desc_act=false`, `sym=true`, damp 0,01 — **persis di dalam subset §2.1** (896 dan 4864 habis dibagi 128) |
| AWQ | `Qwen/Qwen2.5-0.5B-Instruct-AWQ` @ `db09cd27ead7fee40cdee309693cf83601b9c899` | `model.safetensors`, 730.652.248 B, `c50d807b7bed7ff314308972e0f4bcf4e5a70bc60ad88fc7df53940831ed0c1b` | Apache-2.0 (tag repo + file LICENSE) | Resmi Qwen (llm-awq). `config.json`: bits 4, group_size 128, `version="gemm"`, `zero_point=true` — **cocok harfiah dengan satu-satunya packing yang didukung decoder** (§2.1); tag repo: 4-bit |
| EXL2 | `cgus/Qwen2.5-0.5B-Instruct-exl2` @ `658760235749b52278d7dbc7523626b6dd32fc8c` | `output.safetensors`, 563.693.276 B, `169b98d8f6c82690a2dd9b06789b2b802c466d81d820e3fce020b140e0f35207` | Apache-2.0 (tag repo; LICENSE identik oid dengan repo Qwen di atas; `license_link` menunjuk LICENSE model dasar) | Komunitas di atas ExLlamaV2. `config.json`: `quant_method="exl2"`, `version="0.2.4"`, bits 4.0, **`head_bits=6`**, calibration rows 115×2048; `library_name=Exllamav2`; tag repo: 4-bit |

URL terpin mengikuti pola revisi-eksplisit HF, contoh:
`https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4/resolve/c34a4a91629f09f73a285f32dbd26106b033c654/model.safetensors`
(analog untuk dua repo lain dengan nama file di tabel).
Ukuran dan SHA-256 di atas berasal dari HF tree API
(`/api/models/{repo}/tree/{revisi}`) pada 2026-12-12 — oid LFS adalah
SHA-256 konten file, sehingga pin ini dapat diverifikasi persis saat file
diunduh di T41.2/T41.3 tanpa memercayai nama file "terbaru".

Catatan provenance yang jujur:

- GPTQ dan AWQ adalah rilis resmi Qwen dari model dasar yang sama —
  provenance terkuat yang tersedia untuk format-format ini.
- EXL2 **tidak memiliki rilis resmi produsen** di HF untuk basis ini;
  kandidat terpilih adalah unggahan komunitas yang memakai ExLlamaV2
  (`library_name` + field `version` producer di config adalah bukti alatnya,
  bukan bukti identitas pengunggah). Kandidat alternatif dari pencarian yang
  sama (`async0x42/Qwen2.5-0.5B-exl2_4.0bpw`, `Volko76/…-4.5bpw-exl2`) tidak
  dipilih karena tidak menyatakan producer ExLlamaV2 sejelas kandidat ini.
  Konsekuensinya dicatat di §6: bila sensus byte-file menyimpang dari subset
  §2.1, format EXL2 berhenti dan fixture dipilih ulang — bukan decoder
  dilenturkan agar cocok dengan file yang salah.
- `head_bits=6` pada EXL2 berarti lm_head dapat memakai alokasi bit berbeda
  dari badan model. Decoder kini membaca bits per grup dari `q_groups` per
  tensor, sehingga ini tertampung secara struktural — tetapi wajib dibuktikan
  oleh sensus, termasuk apakah ada tensor head yang memakai nama/group yang
  berbeda bentuknya.
- GPTQ `sym=true` pada config: apakah checkpoint menyimpan tensor `qzeros`
  atau tidak adalah fakta byte-file yang belum diverifikasi. Decoder
  mendukung keduanya (nil = simetris), tetapi T41.1 tidak boleh menulis
  kontrak metadata berdasarkan asumsi — sensus T41.2 yang memutuskan.

## 4. Ruang lingkup tercatat (T41.0 butir 3)

Scope yang masuk T41 (di luar scope ini = ditolak eksplisit, bukan "belum
sempat"):

| Dimensi | GPTQ | AWQ | EXL2 |
|---|---|---|---|
| Arsitektur fixture | qwen2 (Qwen2ForCausalLM) | qwen2 | qwen2 |
| Bit width fixture | 4 | 4 | 4.0 badan, 6 head |
| Group size fixture | 128 (config) | 128 (config) | Per-grup dari `q_groups` (sensus) |
| Dtype tensor terpaket | I32; scales F16 (dikonfirmasi sensus) | I32; scales F16 (sensus) | I32/F16/I16 per §2.1 (sensus) |
| Konvensi producer | AutoGPTQ `sym=true`, `desc_act=false` | llm-awq `version=gemm`, `zero_point=true` | ExLlamaV2 0.2.4, `q_invperm` + skala half upstream |
| Di luar scope | Sparse, bits 3/16, group tak membagi input, producer GPTQ lain dengan packing berbeda | Packing `gemv`/`gemv-fast`/`llm-awq`/`marlin`/`awq_marlin`, bits 3 | Sparse, bits 7, `q_groups` dengan start-row tak berurutan |
| Subset decoder yang sudah mendukung varian lain (tetap boleh diklaim hanya per bukti T41.2/T41.3) | Bits 2/8, `desc_act`, asimetris | Bits 2/8 natural-order | Bits 2/3/5/6/8 per grup |

Risiko arsitektur yang tercatat (bukan blocker seleksi, blocker assembly):
TASK_32 menyelesaikan hanya llama/SmolLM2 dan mencatat mapping bias atensi
Qwen2 belum terhubung lewat HF builder. Fixture §3 semuanya qwen2, jadi
T41.4 wajib memverifikasi jalur assembly qwen2 untuk checkpoint dense dasar
yang setara sebelum mengikat tensor terkuantisasi — atau mencatat persis
sub-bagian mana yang gagal. Mengganti fixture ke llama demi menghindari ini
tidak dipilih: tidak ada triplet llama GPTQ/AWQ/EXL2 sekecil dan sejelas
lisensinya untuk basis yang sama, dan risiko qwen2 adalah risiko wiring yang
sudah dikenal, bukan risiko kuantisasi.

## 5. Primitive bersama vs spesifik format (T41.0 butir 4)

Yang **bersama** (dipakai ulang apa adanya, tidak ditulis ulang per format):

- Validasi bentuk/dtype tensor dan pembacaan nilai terbatas
  (`tensor.Read`, helper `gptqTensorDims`/`exl2Dims`).
- Pembacaan scales F16/F32 + penolakan non-finite (`gptqScaleValues`,
  dipakai GPTQ dan AWQ).
- Aritmetika jumlah elemen F32 tercek-overflow (`checkedFloat32Count`).
- Pencarian tensor bernama ber-prefix + validasi prefix
  (`quantizedTensor`/`validateQuantizedPrefix` di interop; binding GPTQ
  masih memakai logikanya sendiri — duplikasi kecil yang boleh
  disatukan di T41.2 tanpa mengubah semantik).
- Kontrak penolakan: `ErrUnsupportedOperation` untuk varian di luar subset,
  `ErrInvalidArgument` untuk bentuk/indeks salah, tidak pernah menafsir
  ulang packing satu skema sebagai skema lain (diuji
  `TestCrossSchemeTensorsRejected`).
- Lapisan container: SafeTensors (TASK_32/TASK_39) dan kontrak artefak
  TASK_38 tidak berubah oleh T41; T41 hanya menambah lapisan encoding
  kuantisasi di atasnya.

Yang **spesifik format** (tidak boleh disatukan secara paksa):

- Sumbu dan urutan packing (input vs output vs bitstream kolom), interleave
  lane AWQ 4-bit, permutasi `g_idx` (GPTQ) dan `q_invperm` (EXL2).
- Konvensi zero point yang berbeda satu sama lain (stored+1, apa adanya,
  simetris-midpoint) — menyatukannya adalah bug klasifikasi, bukan refactor.
- Rekonstruksi skala EXL2 berbasis `q_groups`/`q_scale_max` half, yang tidak
  punya padanan di GPTQ/AWQ.
- Sumber metadata config: `config.json` (GPTQ/AWQ) vs metadata di dalam artefak
  EXL2 (belum ditelusur, §2.4 butir 1).

## 6. Keputusan (T41.0 butir 5: gerbang GO/NO-GO)

**GO bersyarat untuk ketiga format**, dengan fixture §3, untuk dilanjutkan ke
T41.1 (kontrak metadata). Syarat yang disepakati di muka — kegagalan satu
syarat menghentikan format terkait (status tetap unsupported, alasan
dicatat), bukan melonggarkan acceptance:

1. Unduhan byte-file pada T41.2/T41.3 cocok **persis** dengan SHA-256 LFS di
   §3 untuk revisi terpin; ketidakcocokan = fixture tidak terpin, berhenti.
2. Sensus tensor file nyata cocok dengan subset §2.1 (nama tensor, dtype,
   bentuk, kehadiran `qzeros` untuk GPTQ `sym=true`, `head` EXL2, asal
   `GroupSizes` EXL2). Penyimpangan = NO-GO format itu sampai fixture/
   scope dipilih ulang secara eksplisit.
3. Differential test terhadap referensi independen terpin dapat dibuat untuk
   format itu (output dekuantisasi runtime referensi pada tensor yang sama,
   dengan toleransi per-operasi dinyatakan di muka). Tanpa referensi
   independen, klaim berhenti pada level komponen — pola yang sama dengan
   gerbang TASK_36.

Manfaat yang diharapkan (hipotesis untuk T41.4/T41.5, bukan klaim): ketiga
format membawa tensor Linear yang sama dalam byte terpaket jauh lebih kecil
dari salinan F32 hasil dekuantisasi; apakah jalur dekuantisasi eksplisit
cukup untuk irisan pertama (tanpa kernel packed khusus) adalah keputusan
T41.4 berdasarkan pengukuran, bukan asumsi di dokumen ini.

## 7. Ruang lingkup lanjutan yang diturunkan dari audit (bukan pekerjaan T41.0)

- **T41.1:** skema metadata kuantisasi berversi di atas `ArtifactQuantization`
  (peluasan aditif, bukan schema kedua), ekstraksi `quantization_config`
  GPTQ/AWQ dari config checkpoint, penelusuran asal metadata EXL2, validasi
  packing/scale/zero/index sebelum alokasi, dan doc ownership eksplisit pada
  decoder `src/quantization`.
- **T41.2/T41.3:** unduh + verifikasi SHA fixture §3, sensus tensor, golden
  dari checkpoint nyata per tensor perwakilan, differential vs referensi
  independen, fuzz decoder, integrasi adapter registry TASK_38 (status
  `Statuses()` naik hanya sejauh bukti per level: readable ≠ assemblable ≠
  executable).
- **T41.4:** verifikasi assembly qwen2 (§4) lalu binding tensor terkuantisasi
  ke model; fallback dekuantisasi eksplisit dengan trade-off memori tertulis.
- **T41.5:** benchmark load/decode/matmul via TASK_28/TASK_12, matrix
  format × arsitektur × dtype × backend.
- **T41.6:** FP8/MXFP4/NVFP4 tetap **planned, tidak dikerjakan di T41.0–T41.5**
  dan tidak terpengaruh keputusan §6; token FP8 saat ini tetap
  `StatusUnsupported` (`dtype_matrix.go:54-55,71-72`).

## 8. Bukti verifikasi T41.0

Host: Windows AMD64, Go `go1.27.4`, HEAD `02d0063` (file audit tidak
termodifikasi di working tree kotor, §header).

- `go test ./src/quantization/ -run 'TestDequantizeGPTQ|TestDequantizeAWQ|TestDequantizeEXL2|TestGPTQRejects|TestAWQRejects|TestEXL2Rejects|TestCrossScheme' -count=1 -v`
  — PASS (seluruh golden GPTQ 2/4/8-bit, desc_act, simetris; AWQ interleave
  4-bit + 8-bit; EXL2 permutasi + 3-bit; seluruh penolakan skema).
- `go test ./src/interop/ -run 'TestDequantizeGPTQLinearWeightBinding|TestDequantizeAWQLinearWeightBinding|TestDequantizeEXL2LinearWeightBinding' -count=1 -v`
  — PASS.
- `go vet ./src/quantization/ ./src/interop/` — bersih; `gofmt -l` atas
  kelima file decoder/binding — bersih.
- Metadata fixture: HF Hub API (`/api/models/{repo}`,
  `/api/models/{repo}/tree/{revisi}`, `config.json` pada revisi terpin)
  diambil 2026-12-12 untuk ketiga repo di §3; SHA-256 adalah oid LFS dari
  tree API revisi terpin. Byte weight **tidak** diunduh di T41.0 (syarat §6
  butir 1–2 untuk T41.2/T41.3); tidak ada file fixture yang di-vendor ke repo.
- Pencarian pemanggil produksi `DequantizeGPTQ|AWQ|EXL2` di `src/` hanya
  menemukan definisi dan test (§2.2); pencarian `quantization_config` di
  `src/` kosong di luar komentar (§2.4).
