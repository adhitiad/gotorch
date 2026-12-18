# TASK_49 T49.8 — GPTQ/AWQ/EXL2 Packed CPU Execution (Audit & Plan)

> **Status:** In Progress — audit read-only selesai; implementasi kernel packed belum dimulai. T49.8 **tidak** menunggu gate TASK_48 T48.5, tetapi kernel baru tetap tunduk pada aturan profil-sebelum-optimasi TASK_49 §3 butir 2.
> **Prioritas:** P0
> **Tanggal:** 2026-12-17
> **Aturan keras:** dequantizer benar ≠ packed execution benar. Dense F32 dequantization tetap reference/fallback eksplisit. Packing tak dikenal ditolak, tidak pernah ditebak dari nama file.

## 1. State saat ini: dequantize→dense F32 saja

| Jalur | File | Perilaku sekarang |
|---|---|---|
| GPTQ dequantizer | `src/quantization/gptq.go` `DequantizeGPTQWeight` | → tensor float32 `[out,in]`; tidak ada forward packed |
| AWQ dequantizer | `src/quantization/awq.go` `DequantizeAWQWeight` | → tensor float32 `[out,in]`; tidak ada forward packed |
| EXL2 dequantizer | `src/quantization/exl2.go` `DequantizeEXL2Weight` | → tensor float32 `[out,in]`; tidak ada forward packed |
| Binding per-linear | `src/interop/quantized_linear.go` | `Dequantize{GPTQ,AWQ,EXL2}LinearWeight` → bobot dense |
| Assembly checkpoint | `src/interop/hf_checkpoint_quantized.go` `BuildAndLoadQuantizedDecoderOnlyModel` | **Dequantize dulu** (`dequantizeCheckpointTensors` di `hf_checkpoint_quantized_decode.go`) lalu bind ke builder dense |
| Metadata ternormalisasi | `src/interop/quantized_metadata.go` | Skema v1 per format (GPTQ/AWQ/EXL2) + fuzz tests; ini kontrak yang harus di-reuse kernel packed |

Komentar di `hf_checkpoint_quantized.go:22` menyatakan eksplisit: *"fallback dekuantisasi eksplisit — tidak ada kernel packed di jalur ini"*. Matrix TASK_41 mencatat hal yang sama: AWQ/EXL2/GPTQ pada L4 sebagai `purego-cpu-dequantized-f32` (bukan packed kernel).

### 1.1 Yang sudah ada dan BOLEH di-reuse (jangan duplikasi)

| Aset | Lokasi | Reuse untuk T49.8 |
|---|---|---|
| Packed GGML matvec + `nn.PackedLinear` | `src/compute/packed.go` (`PackedMatVec`), `src/nn/packed.go`, `packed_q6k.go` | **Pola arsitektur saja** (inference-only module, forward tanpa materialisasi F32 penuh, differential vs dequantized). **BUKAN** formatnya: `PackedGGMLType` adalah block GGUF (Q4_0/Q6_K/...), GPTQ/AWQ/EXL2 memakai int32 packing yang berbeda total |
| Benchmark packed exist | `packed_bench_test.go` (Q4_0), `gguf_q6k_perf_test.go` | Pola pengukuran: bytes/read, tokens/s |
| Benchmark quantized exist | `quantized_benchmark_test.go` (parse config, load sintetik, decode+forward GPTQ) | Titik awal; **belum** mengukur packed kernel (memang belum ada) |
| differential harness | `quantized_pinned_*_test.go`, `TestPackedLinearMatchesDequantizedReference`, `TestPackedLinearQ6KMatchesInteropReference` | Pola wajib untuk kernel packed baru |

## 2. Varian persis yang dideklarasikan (dari dequantizer yang ada)

Kernel packed T49.8 hanya boleh untuk kombinasi di tabel ini. Di luar ini = tolak eksplisit.

### 2.1 GPTQ (`GPTQConfig`, `DequantizeGPTQWeight`)

| Aspek | Nilai terdeklarasi |
|---|---|
| Bits | 2, 4, 8 saja (`packFactor = 32/bits`); lain ditolak |
| GroupSize | Membagi `inFeatures`, atau `-1` (= per-channel/satu grup penuh); tidak membagi → ditolak |
| qweight | int32 `[in/packFactor, out]`; elemen input `row` ada di slot `row%packFactor` dari kata `qweight[row/packFactor, col]` |
| scales | `[groups, out]`, float16 atau float32 |
| qzeros (default) | `[ceil(groups/packFactor), out]`, terpaket sepanjang sumbu grup; `zeroPoint = stored+1` |
| qzeros (varian producer `QzerosPackedAlongOutput`) | `[groups, out/packFactor]`, terpaket sepanjang sumbu output; wajib `out % packFactor == 0`; `zeroPoint = stored+1` juga |
| Symmetric (qzeros nil) | `zeroPoint = 1<<(bits-1)` |
| DescAct | `g_idx` int32 `[in]` **wajib** bila DescAct; bila g_idx ada tapi DescAct=false → **ditolak** (tidak ditebak) |
| Sparse | Ditolak eksplisit (`ErrUnsupportedOperation`) |
| Semantik bobot | `w(row,col) = float32(int(code)-zeroPoint) * scale[group(col), col]`, hasil `[out,in]` |

### 2.2 AWQ (`AWQConfig`, `DequantizeAWQWeight`)

| Aspek | Nilai terdeklarasi |
|---|---|
| Bits | 2, 4, 8 saja; `packFactor = 32/bits` |
| GroupSize | Membagi `inFeatures`, atau `-1` |
| Packing | Hanya `""`/`"gemm"`. `"gemv"`, `"gemv-fast"`/`"llm-awq"`, `"marlin"`/`"awq_marlin"` **ditolak** (urutan lane berbeda) |
| qweight | int32 `[in, out/packFactor]`; per kata melayani 8 kolom output |
| Lane 4-bit | Interleave `awqPackOrder4=[0,2,4,6,1,3,5,7]` (inverse di unpack); 2/8-bit lane order berbeda |
| qzeros | int32 `[groups, out/packFactor]`, unpack sama; **`zero = unpacked value` langsung** (tanpa +1 — beda GPTQ, jangan disatukan) |
| Semantik bobot | `w(inRow,outCol) = float32(code-zero) * scale[group,outCol]`, hasil `[out,in]` |
| Catatan assembly | Bobot AWQ memakai folded norms checkpoint sendiri; norm checkpoint lain tidak boleh dicampur |

### 2.3 EXL2 (`EXL2Config`, `DequantizeEXL2Weight`)

| Aspek | Nilai terdeklarasi |
|---|---|
| GroupSizes | Daftar eksplisit per grup; kosong ditolak; tiap grup punya bits sendiri |
| Bits per grup | 2, 3, 4, 5, 6, 8 saja; lain ditolak per grup |
| q_weight | int32 per kolom, bitstream little-endian **per grup** (`pack_columns`): nilai ke-t dalam grup di bit `[t*bits,(t+1)*bits)` |
| q_scale | int32 `[groups, paddedOut/8]`, 8 skala 4-bit/kata, kolom dipad ke kelipatan 32, nilai tersimpan `qscale-1 ∈ [0,15]` |
| q_scale_max | `[groups]` float16 |
| q_groups / q_invperm | `[2*len(GroupSizes)]`; invperm memetakan urutan kolom |
| Sparse | Ditolak eksplisit |

## 3. Keputusan desain T49.8 (butir 2 — varian persis per kernel)

### 3.1 Kernel pertama yang dibenarkan (urutan berdasarkan risiko)

| Prioritas | Kernel | Alasan | Bentuk shape |
|---|---|---|---|
| 1 | **GPTQ packed GEMV** (decode, x vektor) | Packing paling sederhana (per-kolom, slot input); pinned fixture ada (Int4 output-packed qzeros) | `[out,in] × [in] → [out]` |
| 2 | **AWQ packed GEMV** (packing GEMM saja) | Lane interleave 4-bit adalah satu-satunya kejutan; pinned fixture ada | `[out,in] × [in] → [out]` |
| 3 | **EXL2 packed GEMV** | Bitstream per-grup + invperm paling kompleks; kerjakan terakhir | `[out,in] × [in] → [out]` |
| 4 | Packed GEMM (prefill, batch>1) | Hanya jika GEMV terbukti material dan profil menuntut; jangan mulai dari GEMM | `[out,in] × [in,batch] → [out,batch]` |

**Bukan** kernel pertama: GEMM besar, batched, atau varian GEMV-fast/marlin AWQ. T49.2 (GEMV umum) dan T49.8 (packed quantized) adalah pekerjaan berbeda — T49.8 tidak boleh menunggu T49.2, dan tidak boleh diklaim sebagai T49.2.

### 3.2 Kontrak ownership/lifetime yang wajib

| Aspek | Aturan |
|---|---|
| Packed bytes | Dimiliki modul inference-only (pola `nn.PackedLinear` GGUF); **bukan** `Parameter`, tidak masuk autograd |
| Input forward | Borrowed per panggilan; kernel tidak menahan slice setelah `Forward` kembali |
| Output | Owned oleh pemanggil; tidak alias dengan packed storage |
| Fallback | Varian di luar §2 → jalur dense F32 existing **dengan alasan terlihat** (bukan diam-diam); varian yang bentuk tensornya ambigu → **tolak**, bukan fallback |
| Backward | Tidak didukung (inference-only); sama seperti PackedLinear GGUF |

### 3.3 Perbedaan format yang PALING sering tertukar (wajib dijaga)

1. Konvensi qzeros: GPTQ `stored+1`, AWQ langsung. Satu kernel generik dengan flag konvensi eksplisit, atau dua kernel terpisah — jangan satu rumus diam-diam.
2. Sumbu packing: GPTQ mempaket sepanjang **input**, AWQ mempaket sepanjang **output**, EXL2 bitstream per **grup kolom**. Arah loop GEMV berbeda untuk tiap format.
3. Activation ordering: hanya GPTQ DescAct+g_idx; kernel AWQ/EXL2 tidak boleh menerima/mengabaikan field itu secara senyap.

## 4. Gap analysis (butir 1, 4, 5, 6)

| # | Gap | Detail | Penutup |
|---|---|---|---|
| K1 | Tidak ada tipe packed GPTQ/AWQ/EXL2 | `PackedGGMLType` hanya GGUF blocks; tidak ada representasi packed bytes + scales + zeros + gidx/invperm untuk HF quantized | Definisikan tipe packed baru di compute/quantization mengikuti pola `PackedMatVec` (validasi byte-length, overflow, kelipatan) — extend, jangan paksa ke enum GGUF |
| K2 | Tidak ada binding packed di assembly | `BuildAndLoadQuantizedDecoderOnlyModel` selalu dequantize→dense | Tambahkan jalur binding packed sebagai **opt-in eksplisit** per varian §2; default tetap dense fallback; laporkan mode di `ModelLoadReport` |
| K3 | Tidak ada differential packed vs dequantized | Acceptance butir 4 belum ada sama sekali untuk format ini | Tes per varian (§3.1): packed output/logits vs dequantized reference **dan** vs referensi pinned (corr tercatat TASK_41: GPTQ 0.971, AWQ 0.974, EXL2 0.976 vs BF16 base — tolerance harus dideklarasikan, bukan diturunkan dari corr) |
| K4 | Tidak ada pengukuran packed | Benchmark yang ada hanya parse/decode+forward dense | Ukur: load time, peak/resident memory, bytes read, tokens/s, latency/token — **termasuk** overhead dequantize jalur fallback sebagai pembanding |
| K5 | Penolakan belum seragam | Dequantizer sudah menolak banyak varian; jalur packed baru tidak boleh lebih longgar | Reuse validasi `quantized_metadata.go` + validasi bentuk di §2; nama file/ekstensi bukan bukti varian |
| K6 | EXL2 invperm + bitstream | Paling berisiko salah tafsir | Kerjakan terakhir; fixture sintetik per bits (2..8) sebelum fixture pinned |

## 5. Rencana implementasi bertahap

1. **GPTQ GEMV packed** + tipe packed + binding opt-in + differential vs `DequantizeGPTQWeight` (sintetik semua bits 2/4/8, kedua varian qzeros, DescAct±g_idx, symmetric) → fixture pinned Int4.
2. **AWQ GEMV packed** (GEMM packing saja) + differential vs `DequantizeAWQWeight` (lane 4-bit interleave dites eksplisit) → fixture pinned GEMM.
3. **EXL2 GEMV packed** + differential vs `DequantizeEXL2Weight` per bits unik → fixture pinned.
4. **Pengukuran** per format: packed vs dense-fallback (load, memori puncak, bytes read, tokens/s, latency/token) pada fixture pinned yang sama; catat overhead konversi di jalur dense.
5. **GEMM packed** hanya bila langkah 1–4 menunjukkan manfaat untuk prefill; dengan profil TASK_49 §3 butir 2.

Setiap langkah: varian di luar §2 ditolak dengan `ErrUnsupportedOperation`/`ErrInvalidArgument` yang sudah dipakai dequantizer, bukan error baru yang tidak stabil.

## 5b. Implementasi & pengukuran (2026-12-17)

| Langkah | Status | Bukti |
|---|---|---|
| Konteks decode bersama | Selesai | `newGPTQDecodeContext` di `gptq.go` dipakai `DequantizeGPTQWeight` dan `PackGPTQWeight` — validasi tidak mungkin lebih longgar di salah satu jalur; golden test lama tetap lulus |
| Tipe packed GPTQ | Selesai | `GPTQPackedWeight` (`gptq_packed.go`): qweight asli, skala f32, zero point final [groups,out] (nil = simetris), g_idx; `PackedBytes`/`DenseBytes` |
| Kernel GEMV packed | Selesai | `MatVec` inference-only, akumulasi float64, pembulatan bobot f32 per elemen sama dengan dequantizer |
| Differential vs dequantized | Selesai | `TestGPTQPackedMatVecMatchesDequantized`: 36 varian (bits 2/4/8 × group 4/-1 × desc_act × kedua layout qzeros × simetris/asimetris), hasil **identik** dengan dequantize-lalu-matvec |
| Penolakan varian | Selesai | `TestGPTQPackedRejectsOutsideSubset` (bits 3, group tidak membagi, sparse) |
| Pengukuran packed vs dense | Selesai | `BenchmarkGPTQPackedMatVec` in=out=1024 bits=4 group=128 (count=3): packed GEMV ~3.716.000 ns/op vs dense f32 GEMV ~761.000 ns/op (**~4,9× lebih lambat per panggilan**, 0 allocs keduanya); memori packed ~557 KB vs dense ~4,19 MB (**~7,5× lebih kecil**) |

**Kesimpulan terukur:** packed GPTQ GEMV adalah trade-off memori/load, **bukan** percepatan per token pada bentuk ini. Karena itu ia tidak dipromosikan sebagai jalur default assembly; dense F32 tetap fallback eksplisit. Optimasi packed (group-hoisting, intrinsik) hanya dibenarkan bila profil berikutnya menunjukkan manfaat.

### 5c. Optimasi packed GEMV (2026-12-18)

Group-hoisting: untuk g_idx nil (grup monoton), skala dan zero point diambil sekali per grup di luar loop baris, bukan dua lookup slice per elemen. Varian g_idx tetap loop per baris.

| Tahap | median ns/op | allocs/op | Verdict |
|---|---:|---:|---|
| Packed GEMV awal | ~3.716.000 | 0 | baseline |
| Packed GEMV + group-hoisting | ~2.121.000 | 0 | **~1,75× lebih cepat — dipertahankan** |
| Packed GEMV + unpack per kata (batas grup ditangani) | ~1.619.000 | 0 | **~1,31× lagi — dipertahankan** |
| Dense f32 GEMV (pembanding) | ~761.000 | 0 | masih lebih cepat |

Parity 36 varian (`TestGPTQPackedMatVecMatchesDequantized`) tetap identik setelah kedua optimasi.

### 5d. AWQ packed GEMV (2026-12-18)

`AWQPackedWeight` (`awq_packed.go`) dibangun dari `newAWQDecodeContext` bersama dengan `DequantizeAWQWeight` (kontrak validasi sama; golden AWQ lama tetap lulus). `MatVec` inference-only mengakumulasi float64 urutan `inRow` menaik dan membulatkan bobot f32 per elemen seperti dequantizer; kata qweight/qzeros di-unpack sekali per blok.

| Bukti | Hasil |
|---|---|
| Parity vs dequantized (`TestAWQPackedMatVecMatchesDequantized`) | Identik untuk bits 2/4/8 × group 4/-1 (6 varian), termasuk lane interleave 4-bit |
| Penolakan (`TestAWQPackedRejectsOutsideSubset`) | packing gemv/gemv-fast/marlin dan bits 3 ditolak |
| Benchmark in=out=1024 bits=4 group=128 | packed ~2,92 ms/op (1 alloc) vs dense f32 ~0,80 ms/op → ~3,6× lebih lambat |
| Memori | packed ~1,09 MB vs dense ~4,19 MB → ~3,8× lebih kecil |

Pre-unpack zero point dicoba lalu **direvert**: tidak ada manfaat material (~2,96 vs ~2,92 ms). Sama seperti GPTQ, AWQ packed adalah trade-off memori/load, bukan percepatan per token, dan tidak dipromosikan sebagai jalur default.

### 5e. Metrik level-linear (2026-12-18)

`BenchmarkGPTQPackedMatVec` diperluas dengan sub-benchmark load dan `SetBytes` (in=out=1024 bits=4 group=128, count=3, host sama):

| Metrik | Nilai |
|---|---|
| Load/pack (`PackGPTQWeight`) | median ~1,49 ms/op, ~1,64 MB/op, 16 allocs/op |
| Bytes dibaca per decode (packed) | `PackedBytes()` → ~328 MB/s throughput |
| Decode throughput | ~586 matvec/s (0 allocs/op) |
| Decode latency | median ~1,71 ms/op |
| Dense f32 GEMV pembanding | median ~0,78 ms/op |

### 5g. EXL2 packed GEMV (2026-12-18)

`EXL2PackedWeight` (`exl2_packed.go`) dibangun dari `exl2Context` bersama dengan `DequantizeEXL2Weight` (golden EXL2 lama tetap lulus). `MatVec` inference-only: skala efektif [groups,out] dihitung sekali saat pack (termasuk pembulatan half), bitstream dibaca berurutan per baris terpermutasi, akumulasi float64, pembulatan bobot f32 per elemen seperti dequantizer.

| Bukti | Hasil |
|---|---|
| Parity vs dequantized (`TestEXL2PackedMatVecMatchesDequantized`) | Dalam toleransi 1e-5 untuk bits 3/4/6 (urutan penjumlahan packed berbeda, bukan bitwise) |
| Benchmark in=256 out=64 bits=4 group=32 | packed awal ~88 µs/op → setelah precompute skala + akses berurutan **~31 µs/op (2,8×)**, 1 alloc; dense f32 ~11,5 µs → packed ~2,7× lebih lambat |
| Memori | packed ~9 KB vs dense ~64 KB (~7× lebih kecil) |

Sama seperti GPTQ/AWQ: trade-off memori/load, bukan percepatan per token.

### 5h. Binding packed ke modul model (2026-12-18)

`nn.PackedLinearFromWeight` (`NewPackedLinearFromWeight`) ditambahkan di atas `nn.PackedLinear` yang ada (bukan modul baru): kontrak `PackedMatVecWeight` (`InFeatures`/`OutFeatures`/`MatVec`) dipenuhi struktural oleh `GPTQPackedWeight`, `AWQPackedWeight`, dan `EXL2PackedWeight`. `Forward` berbagi loop baris yang sama dengan varian GGML, inference-only, dengan bias opsional.

| Bukti | Hasil |
|---|---|
| Tes binding (`src/nn/packed_generic_test.go`) | `y = W x` packed identik dengan perhitungan dense (termasuk bias nol), dimensi tervalidasi, weight nil ditolak |

**Masih terbuka:** wiring `PackedLinearFromWeight` ke `BuildAndLoadQuantizedDecoderOnlyModel` (assembly memilih modul packed sebagai opt-in), dan benchmark model-level pada checkpoint GPTQ/AWQ/EXL2 terpin (checkpoint tidak tersedia di host ini).

**Bukti binding (2026-12-18):**
- Mekanisme: `src/interop/packed_lm_head_test.go` (`TestPackedLMHeadBindingParity`) — bobot GPTQ packed → `nn.NewPackedLinearFromWeight` → `transformer.LMHead.ReplaceLinear` → forward sama dengan dense dequantized. `LMHead` sudah memakai interface `Projector`, tanpa perubahan transformer.
- Assembly: `ModelBuildOptions.PackedQuantizedWeights` (opt-in, default dense fallback) + `bindPackedLMHead` (`packed_quantized_bind.go`, memakai `gptqEffectiveConfig` bersama dengan jalur dense). Tes `packed_lm_head_assembly_test.go`: `TestBuildQuantizedPackedLMHeadParity` (checkpoint GPTQ sintetis dengan lm_head untied: logits packed ≈ dense dalam 1e-5) dan `TestBuildQuantizedPackedLMHeadRejectsTied` (head tied ditolak eksplisit).
- **Terverifikasi end-to-end: GPTQ LM head.** AWQ/EXL2 memakai jalur yang sama (kernel packed dan `PackedLinear`-nya teruji di paket masing-masing) tetapi belum punya tes assembly; proyeksi selain LM head belum dibind.

**Rencana binding assembly (slice berikut):**
1. `transformer.DecoderOnlyModel` menyimpan proyeksi sebagai modul konkret dari StateDict dense; perlu abstraksi modul linear (interface `Forward`/dims) agar `nn.PackedLinearFromWeight` dapat menggantikannya per proyeksi.
2. `interop.BuildAndLoadQuantizedDecoderOnlyModel` menerima opsi opt-in (`PackedQuantizedWeights bool`); default tetap dense fallback eksplisit. Bila aktif, tiap proyeksi GPTQ/AWQ/EXL2 dibangun dari `{GPTQ,AWQ,EXL2}PackedWeight` dan dilaporkan di `ModelLoadReport` (mode packed vs dense).
3. Varian di luar subset tetap ditolak (sudah), bukan fallback diam.
4. Parity gate: logits/token packed vs dense pada fixture sintetik (checkpoint terpin tidak tersedia di host), lalu benchmark model-level pada checkpoint terpin bila tersedia.
5. GEMM packed hanya bila GEMV terbukti material (aturan G2).

### 5f. Penolakan varian tak didukung (2026-12-18)

Tidak ada penebakan dari nama file/ekstensi: `PackGPTQWeight`/`PackAWQWeight` hanya menerima tensor dan `GPTQConfig`/`AWQConfig` eksplisit. Bukti penolakan:

| Jalur | Ditolak eksplisit |
|---|---|
| GPTQ (`TestGPTQPackedRejectsOutsideSubset`, `TestGPTQPackedRejectsMalformedVariants`) | bits 3; group tidak membagi input; sparse; desc_act tanpa g_idx; g_idx tanpa desc_act; bentuk qzeros/skala salah; rank qweight salah |
| AWQ (`TestAWQPackedRejectsOutsideSubset`) | packing gemv/gemv-fast/marlin; bits 3; group tidak membagi; bentuk qzeros/skala salah |

Kombinasi arsitektur belum ada untuk ditolak: binding packed ke model (assembly) belum diimplementasikan, sehingga tidak ada jalur yang bisa menebak arsitektur dari nama file. EXL2 packed juga belum ada — tidak ada aproksimasi senyap karena tidak ada jalur packed EXL2 yang diekspos.

**Masih Blocked (tidak diukur, tidak diperkirakan):** model-level tokens/s, per-token latency dan peak/resident memory untuk checkpoint GPTQ/AWQ/EXL2 terpin — checkpoint terpin tidak tersedia di host ini (hanya jalur env-gated di CI/pengguna). Perbandingan terhadap serving reference terpin juga Blocked untuk alasan yang sama; perbandingan terhadap dequantized reference sudah ada (§5b–§5d). Unpack per kata: untuk tiap grup, slot tak-sejajar kata diproses scalar, kata penuh di-unpack sekali untuk `packFactor` baris, sisa slot scalar — benar untuk `groupSize` yang bukan kelipatan `packFactor` (bahkan grup lebih kecil dari satu kata). Gap vs dense menyempit dari ~4,9× ke ~2,1× (kumulatif ~2,3× lebih cepat dari baseline awal).

## 6. Acceptance checklist (tetap terbuka)

- [ ] Setiap kombinasi encoding/producer/shape: parity kernel packed **dan** bukti benchmark — belum ada.
- [ ] Dequantizer correctness tidak diklaim sebagai packed execution — **terjaga** (jalur saat ini dinyatakan dense fallback).
- [ ] Varian tak didukung dilaporkan, tidak pernah diaproksimasi senyap — **sebagian** (dequantizer sudah ketat; jalur packed belum ada sehingga belum bisa dinilai).
- [ ] Dense F32 tetap reference/fallback eksplisit — **terpenuhi** saat ini; wajib dipertahankan setelah packed masuk.

---
*T49.8 status: [x] Audit dequantizer & varian persis · [x] Keputusan urutan kernel (GPTQ→AWQ→EXL2 GEMV) · [x] Gap analysis K1–K6 · [ ] Tipe packed + kernel GEMV GPTQ · [ ] Kernel AWQ · [ ] Kernel EXL2 · [ ] Differential vs dequantized + pinned · [ ] Pengukuran packed vs dense · [ ] Acceptance terpenuhi*

