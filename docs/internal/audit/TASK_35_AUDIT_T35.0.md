# TASK 35 — Audit T35.0: Adapter Implementation Inventory

> **Status:** Audit selesai 2026-12-11. Dokumen ini adalah inventaris
> source-backed untuk T35.0; ia bukan bukti kualifikasi. Checklist
> T35.1–T35.5 tetap terbuka sampai implementasi dan pengujiannya lolos.
>
> **Klasifikasi:** Kanonik `TASK_35.md` T35.0 / `TASK.md` §3.2 baris PEFT.
> Dependensi: TASK_32 Complete, TASK_34 Complete — gate eksekusi terbuka.

## 1. Inventaris implementasi yang sudah ada

Semua jalur berikut sudah terimplementasi dan teruji; audit ini tidak
menemukan alasan untuk membuat abstraksi kedua.

| Area | Lokasi | Bukti tests |
| --- | --- | --- |
| LoRA linear (A/B, scaling `alpha/rank`, B nol) | `src/peft/lora.go` (`NewLoRALinear`, `Forward`, `Merge`/`Unmerge`) | `TestLoRAForwardFrozenBaseAndGradients`, `TestLoRAMergeUnmergeAndIdempotence`, `TestLoRAConstructionValidationAndDeterministicInit` |
| Injeksi ke decoder | `src/peft/inject.go` (`InjectLoRAIntoDecoderOnly`, `DefaultLoRATargets`) | `TestInjectLoRAIntoDecoderOnly`, rejeksi duplikat/closed/quantized |
| Targeting + freeze/unfreeze | `src/peft/contract.go` (`Projector`, `LinearLike`, `Freeze`, `TrainableParameters`) | `targeting_test.go`, `peft_test.go` |
| Koleksi adapter + merge transaksional | `src/peft/adapter.go` (`Adapter.Merge/Unmerge`, rollback) | `TestAdapterMergeRollbackWhenSecondWrapperFails`, `TestAdapterUnmergeRollbackWhenSecondWrapperFails` |
| State adapter | `src/peft/adapter.go` (`MarshalState`/`LoadState`, flag `__merged`) | `TestAdapterStateRoundTrip`, `TestAdapterLoadStateRejectsInvalidData` |
| Bundle model+adapter | `src/interop/model_export.go`, `model_export_part2.go` (`ExportDecoderOnlyModel`/`LoadModelBundle` memakai `MarshalState`+injeksi ulang) | `model_export_test.go` |
| Prototipe lain (non-goal T35) | `src/peft/ia3.go`, `prompt.go`, `prefix.go`; `src/quantization` `QLoRALayer`; `src/peft/quantized_lora_test.go` | test terpisah per keluarga |
| CLI contoh | `cmd/lora/main.go` | hanya Linear manual satu langkah (lihat §2) |

`go test ./src/peft/ -count=1` lulus pada audit ini (2026-12-11).

Pemetaan TASK.md P5: P05-016 (targeting/freeze), P05-017 (injeksi LoRA),
P05-018 (state + merge/unmerge) sudah `[x]` dengan bukti tests di atas.
TASK_35 **tidak** mengklaim ulang bukti itu sebagai kualifikasi
model-backed; tugasnya menutup gap integrasi di §3.

## 2. Trace jalur yang ada

1. **Single-linear:** `Adapter.WrapLinear` → `NewLoRALinear` (A diisi
   `Norm/sqrt(fan_in)`, B nol, parameter trainable) → `Forward` =
   `base(x) + scale·(xAᵀ)Bᵀ` lewat `nn.Context`. `cmd/lora` memakai
   jalur ini pada satu `nn.Linear(4,2)` dengan backward manual —
   sesuai catatan TASK_35 §1, ini bukan training checkpoint decoder.
2. **Decoder:** `InjectLoRAIntoDecoderOnly` membungkus proyektor
   `*nn.Linear` terpilih (glob atas nama logis
   `layers.{i}.attention.{query,key,value,output}` dan
   `layers.{i}.feed_forward.{first,second,gate,up,down}`; default
   query+value), mendaftarkan wrapper pada submodul `layer{i}` di
   pohon `Adapter`, membekukan bobot base yang dibungkus, dan dengan
   `KeepBaseTrainable=false` membekukan seluruh pohon model.
   Fase persiapan atomik: kegagalan sebelum swap meninggalkan model
   utuh (teruji untuk pola rusak, target tanpa match, nama wrapper
   duplikat, injeksi kedua ke adapter yang sama, parameter model
   tertutup, proyektor terkuantisasi).
3. **Gradient:** `TestLoRAForwardFrozenBaseAndGradients` mempin
   gradien analitik A/B (`[-8,-12]`, `[-8,-8]`) dan ketiadaan gradien
   pada base beku, untuk fixture `Float64` manual.
4. **Persistensi:** `MarshalState` adalah `nn.StateDict` biner dari
   pohon adapter ditambah entry `__merged`; `LoadState`
   merekonsiliasi flag merge terhadap base target secara nyata
   (unmerge lama → timpa parameter → merge baru) dengan rollback
   parsial. Bundle export menulis payload yang sama ke file adapter.
5. **Training (TASK_7/TASK_34):** `SFTTrainer` + `LoadedModelRecipe`
   teruji untuk full fine-tuning (TASK_34 Complete), termasuk
   frozen-parameter, akumulasi, clipping, checkpoint v3. Tidak ada
   satu pun referensi ke `peft` di `src/training` (grep kosong).

## 3. Gap terhadap checklist T35

- **G1 — Binding training putus (T35.2, T35.5).** `SFTTrainer.getParameters()`
  hanya mengembalikan `model.Parameters()`; parameter A/B hidup di
  pohon `Adapter` yang terpisah (disengaja, agar model StateDict
  hanya memuat bobot base). Akibatnya LoRA SFT lewat
  `LoadedModelRecipe` gagal di `requireAnyGradient`
  (`ErrNoGradient`) pada step pertama, dan optimizer tidak akan
  pernah menyentuh A/B walau gradien tape ada. Ini bukan gap
  pengujian melainkan gap wiring.
- **G2 — Identitas adapter tidak tercatat (T35.1, T35.3).** Wrapper
  hanya menyimpan `Scale`; rank/alpha tidak disimpan eksplisit,
  nama target logis dari injeksi hilang setelah swap, dan tidak ada
  enable/disable. Manifest T35.3 (base revision, arsitektur, target,
  rank, alpha, scaling, dtype, digest tensor) belum punya sumber data.
- **G3 — Persistensi tanpa manifest (T35.3).** `MarshalState` tidak
  terikat revisi model apa pun: adapter bisa dimuat ke model/shape
  yang salah asal nama parameter cocok, dan tidak ada digest untuk
  mendeteksi payload yang tertukar sebagian antar tensor.
- **G4 — Validasi config (T35.1).** `NewLoRALinear` menerima alpha
  negatif (scale negatif diam-diam), alpha=`0` berarti `rank` tanpa
  tercatat, dan `DType` invalid diam-diam menjadi `Float64`.
  `InjectLoRAIntoDecoderOnly` tidak memeriksa kesamaan dtype
  base↔A/B sebelum swap.
- **G5 — Checkpoint training (T35.5).** Format checkpoint saat ini
  v3 tidak punya field state adapter; state optimizer recipe juga
  diturunkan dari `optim.Parameters(r.model)` (pohon model saja).
- **G6 — Unload (T35.3).** Tidak ada operasi mengembalikan proyektor
  model ke `*nn.Linear` asalnya; satu-satunya jalan keluar adalah
  menutup adapter dan membuang model.
- **G7 — Dropout (T35.1).** `LoRAConfig` tidak punya dropout;
  kontraknya harus dinyatakan eksplisit tidak didukung, bukan
  diimplementasikan setengah.

## 4. Keputusan reuse (mengikat T35.1–T35.5)

1. **Satu implementasi LoRA.** Semua pekerjaan memakai `src/peft`
   yang ada; tidak ada paket/adaptor LoRA kedua. `QLoRALayer`
   (`src/quantization`) dan keluarga IA3/prompt/prefix tetap di luar
   scope sesuai §4 TASK_35.
2. **Target pertama sempit dan eksplisit:** query + value attention
   setiap layer (`DefaultLoRATargets`) pada arsitektur terpin
   TASK_32 — llama/LlamaForCausalLM (HuggingFaceTB/SmolLM2-135M
   terpin). FFN tetap dapat diinjeksi (sudah didukung injektor),
   tapi matriks kualifikasi pertama adalah q+v.
3. **Parameter training untuk LoRA disuntikkan eksplisit ke
   `SFTTrainer`** sebagai daftar `optim.Param` dari
   `peft.TrainableParameters(adapter)` melalui opsi konstruktor
   aditif — bukan dengan mendaftarkan A/B ke pohon model (itu akan
   mengubah kontrak StateDict model dan memecah bundle interop).
4. **Checkpoint training naik ke format v4 aditif**: field
   `AdapterState` setelah field v3, trailer SHA-256 dipertahankan,
   v1–v3 tetap bisa dibaca (migrasi dibaca sebagai nol). Penolakan
   diam-diam tidak diizinkan: resume recipe LoRA atas checkpoint
   tanpa adapter state adalah error eksplisit.
5. **Persistensi adapter mandiri adalah file berversi baru di
   `peft`** (manifest JSON terikat + payload `MarshalState` yang ada
   + digest), bukan perubahan format `MarshalState` — jalur bundle
   interop lama tidak pecah. `LoadState` lama tetap ada dengan
   kontraknya sendiri; jalur file menolak dulu sebelum mutasi.
6. **Determinisme RNG:** jalur injeksi tetap boleh tanpa RNG
   eksplisit hanya lewat default terdokumentasi yang ada
   (`nn.NewRNG(1)`); kualifikasi memakai RNG seed eksplisit dan
   mencatat seed-nya.
