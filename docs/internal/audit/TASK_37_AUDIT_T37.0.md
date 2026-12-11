# Audit TASK_37 T37.0 — Integration Scope and Benchmark Audit

> **Status:** T37.0 selesai 2026-12-11 sebagai audit dan protokol. Dokumen ini
> mendefinisikan cakupan T37.1–T37.4; dokumen ini **tidak** mengambil data
> benchmark baru, tidak mengklaim hasil kompetitif apa pun, dan tidak menandai
> T37.1–T37.4 selesai.
> **Kanonik:** TASK.md §3.2 baris TASK_37 / TASK_37.md: T37.0 /
> Off-task: tidak ada.
> **Baseline kode saat audit:** `main` @ `c58eaf0`, working tree **kotor**
> (112 entri `git status --porcelain` pada awal audit, termasuk perubahan
> TASK_35/TASK_36 yang belum ter-commit). Akibatnya audit ini berbasis telusur
> sumber dan bukti yang sudah tercatat; syarat publishable baseline
> (`git_dirty=false` pada runner native) belum terpenuhi untuk pengukuran baru
> mana pun sampai tree bersih dan CI native mengonfirmasi TASK_35/TASK_36.
> **Dependensi:** TASK_32 selesai (native CI hijau `066ef30`), TASK_33 selesai
> (native CI hijau `5fa1fee`; jalur compiled functional tetapi tidak lebih
> cepat dari eager), TASK_34 selesai (native CI hijau `0a5a34c`), TASK_35
> implemented + locally qualified di working tree (native CI belum
> dikonfirmasi), TASK_36 header complete tetapi bukti lokal dirty-tree dan
> ARM64 masih cross-build. TASK_12 selesai sebagai pemilik infrastruktur
> benchmark.

## 1. Ruang lingkup dan metode

T37.0 hanya audit, pemetaan, seleksi model, klasifikasi komparabilitas, dan
definisi protokol pengukuran. Tidak ada kode produksi dan tidak ada harness
benchmark baru yang dibuat pada tahap ini — sesuai larangan TASK_37 §4 untuk
membangun sistem benchmark kedua di samping TASK_12.

Metode: penelusuran `docs/internal/planning/TASK_12.md` dan audit T12.0–T12.7,
`.github/scripts/collect-benchmarks.ps1` / `compare-benchmarks.ps1` /
`generate-performance-report.ps1`, `.github/workflows/benchmarks.yml`,
`docs/public/guides/PERFORMANCE_BASELINES.md` dan `TESTING_BENCHMARKS.md`,
`tools/pytorch-benchmark/`, audit kualifikasi TASK_32–TASK_36, dan matriks
interim `docs/internal/audit/PERF_MATRIX_20261211.md`. Semua rujukan file:baris
adalah keadaan working tree saat audit.

## 2. Audit infrastruktur TASK_12 (T37.0 butir 1)

| Komponen | Lokasi | Fakta terverifikasi | Status untuk T37 |
|---|---|---|---|
| Kolektor baseline | `.github/scripts/collect-benchmarks.ps1` | Mencatat metadata host, `git_head`, status dirty, build tags, `GOFLAGS`, `GOEXPERIMENT`, `GOTORCH_OPENBLAS_LIBRARY`, `machine.json` (snapshot `gotorch env`), profil CPU dan heap; hasil `results.json` schema `gotorch-benchmark/1` berisi setiap sampel mentah (ns/op, B/op, allocs/op, custom metrics) plus median dan CV% per benchmark. Default: `-Benchtime 200ms -Count 5`. | **Dipakai ulang apa adanya.** Syarat publishable: `git_dirty=false` pada runner native target yang sama; cross-build tidak pernah menjadi baseline. |
| Cakupan paket kolektor default | `collect-benchmarks.ps1` daftar `$packages` | Hanya `./src/compute ./src/memory ./src/scheduler ./src/tensor ./src/compiler ./src/data ./src/quantization`, dengan filter nama eksplisit (subset stabil kernel + cold-start/compile). | **Celah terukur:** paket `inference`, `transformer`, `nncompile`, `training`, `peft`, `interop` **tidak** termasuk cakupan default. Workload E2E T37.1 tidak tercakup hanya dengan menjalankan kolektor default; T37.1 harus memanggil benchmark/test yang ada dengan filter eksplisit atau memperluas daftar secara sadar — keputusan itu pekerjaan T37.1, bukan penambahan diam-diam di T37.0. |
| Gerbang regresi | `.github/scripts/compare-benchmarks.ps1`; workflow `.github/workflows/benchmarks.yml` | Regresi median waktu ≥10% = hard failure (`exit 2`) hanya bila CV kedua sisi ≤20%; band CV 20–35% = warning; CV >35% = noisy/inconclusive (`exit 3`, baseline tidak maju, job tidak gagal). Kenaikan `allocs/op` dan `B/op` >10% = hard failure terlepas dari CV. Laporan schema `gotorch-benchmark-compare/1`. Workflow terjadwal mingguan (`47 3 * * 1`), matriks native Windows AMD64 / Linux AMD64 / Linux ARM64, artifact `baseline-<os>-<arch>` retensi 90 hari, baseline sebelumnya disimpan via cache dan hanya maju saat compare pass. | **Dipakai ulang apa adanya**, termasuk ambang materialitas yang sama (≥10% pada CV ≤20%) untuk verdict per-workload T37.2. |
| Laporan komparatif | `.github/scripts/generate-performance-report.ps1`; `tools/pytorch-benchmark/performance-report.json` (schema `gotorch-performance-report/1`) | Menggabungkan `results.json` Go (`gotorch-benchmark/1`, seri reference dan SIMD terpisah) dengan harness PyTorch (schema `pytorch-benchmark/1`) menjadi tabel berpasangan per-workload kernel: elementwise, matmul, MLP kecil, reduction, decoder shape-equivalent-approximate. | Dipakai ulang untuk strata kernel bersama (§5 W1). Generator ini adalah **tabel kernel**, bukan skema E2E model; bidang E2E T37 (§6) wajib dibawa oleh record harness per-workload pada tahap T37.2 tanpa membuat format kedua yang bersaing — record tersebut memakai blok lingkungan yang sama dan dirujuk dari laporan, bukan menggantikannya. |
| Harness PyTorch terisolasi | `tools/pytorch-benchmark/pytorch_benchmark.py`, `requirements.txt`, `results.json` | Di luar modul Go, tidak diimpor kode Go atau CI; memuat eager dan `torch.compile` per workload dengan verifikasi keluaran sendiri, waktu compile dicatat terpisah, kegagalan per-workload dicatat di JSON. | Satu-satunya harness eksternal yang artefaknya tertahan di repo. Dipakai ulang dan diperluas opsinya pada T37.2 untuk workload model; tidak ada framework eksternal yang menjadi dependensi inti GoTorch. |
| Benchmark Go yang sudah ada | Suite T12.1–T12.4 (audit TASK_12 T12.1–T12.4) | Kernel CPU (`src/compute`), compiler/eksekusi (`src/compiler`), training generik (`src/training/benchmark_t12_3_test.go`), inference/LLM generik (`src/inference/benchmark_t12_4_test.go`, `src/transformer/model_bench_t12_4_test.go`), nncompile decoder (`src/nncompile/decoder_bench_test.go`), LoRA (`src/peft/lora_bench_test.go`), GGUF (`src/inference/gguf_bench_test.go`, `benchmark_t30_test.go`). Seluruhnya mengikuti protokol T12.0: kebenaran sebelum timing, timer direset setelah konstruksi fixture, median + CV dari ≥5 sampel. | Inventaris benchmark per kapabilitas ada di §3. Ini bukti internal, bukan bukti kompetitif. |
| Baseline platform tercatat | `PERFORMANCE_BASELINES.md` | Tabel Windows AMD64 clean TASK_28 (`git_dirty=false`, `GOAMD64=v1`, `CGO_ENABLED=0`, tanpa `GOEXPERIMENT`, 200ms × 5, power scheme High performance), seri SIMD terpisah yang tidak boleh dibandingkan sebagai konfigurasi yang sama, dan aturan "compare only within same target/Go/CPU-features/thread configuration". | Aturan dan tabel ini yang mewarisi definisi "clean" untuk T37. Accounting drift antar-sesi ±10% pada host referensi tercatat di sana dan menjadi dasar pita CV §6. |
| Perbandingan eksternal sebelumnya — PyTorch | Audit TASK_12 T12.5; `PERFORMANCE_BASELINES.md` §External comparison | PyTorch eager lebih cepat pada setiap workload berpasangan yang terukur di host referensi. `torch.compile` Inductor CPU sebagian besar gagal di host Windows referensi (probe compiler membutuhkan toolchain MSVC yang tidak terpasang); hanya matmul yang ter-compile dan di sana lebih lambat dari eager sebelum waktu compile dihitung. Baris decoder hanya shape-equivalent-approximate, bukan arsitektur identik. | Fakta historis strata kernel. **Tidak** dapat dipakai sebagai bukti E2E model T37 karena workload decoder-nya tidak identik dan jalur compile-nya gagal di host yang sama. |
| Perbandingan eksternal sebelumnya — Candle/Burn (interim 2026-12-11) | `docs/internal/audit/PERF_MATRIX_20261211.md` (belum ter-commit, tree kotor) | Satu host Windows; GoTorch Pure Go tidak menang pada elementwise-add, matmul 64×64, maupun MLP kecil melawan PyTorch 2.12.0+cpu / Candle 0.11.1 CPU / Burn 0.19 NdArray. TensorFlow **tidak terukur** (tidak terpasang; instalasi ~600 MB sengaja tidak dilakukan sesi itu). Skrip Candle/Burn adalah proyek sekali pakai di luar repo dan **tidak tertahan di repo**; skrip tersebut timing-only tanpa verifikasi numerik silang; pairing MLP Go memakai dtype campuran sehingga hanya mendekati, bukan identik. | Status bukti: **interim, tidak publishable** sebagai perbandingan T37. Nilainya untuk T37.0 adalah daftar celah yang harus ditutup T37.2: skrip tertahan di repo, verifikasi keluaran sebelum timing, TensorFlow dicatat eksplisit, dan tree bersih. Angka-angkanya tidak dikutip sebagai hasil T37. |
| Perbandingan sebelumnya — jalur GGUF | `PERFORMANCE_BASELINES.md` §GGUF Q6_K (TASK_36 T36.4); audit T36.4 | Internal saja: Go packed vs Go dense pada checkpoint Qwen2.5-0.5B Q6_K dengan token identik, dan paritas token greedy vs referensi Ollama/llama.cpp terpin. Diukur dari dirty tree dan dinyatakan sendiri sebagai bukan baseline bersih. Konteks audit PERF_MATRIX: decode packed GoTorch sesudah fix churn ≈263 ms/token vs ≈20 ms/token llama.cpp pada file yang sama. | Baris internal dan referensi runtime, **bukan** baris kompetitif empat framework (§5 W6). |

## 3. Peta kapabilitas TASK_32–TASK_36 (T37.0 butir 2)

Satu baris per kapabilitas yang akan disatukan T37.1. "Benchmark evidence"
adalah bukti pengukuran yang sudah ada; ketiadaan bukti kompetitif eksternal
ditulis terus terang, bukan diisi dengan angka internal.

| Kapabilitas | Source | Integration test | Fixture | Dokumentasi publik | Benchmark evidence yang sudah ada |
|---|---|---|---|---|---|
| **TASK_32** — SafeTensors/HF checkpoint assembly | `src/interop/hf_checkpoint*.go`, `huggingface*.go`; builder `BuildAndLoadDecoderOnlyModel`, entry `BuildAndLoadDecoderOnlyModelFromDirectory`, `LoadExecutableHuggingFaceCheckpoint` | `hf_checkpoint_load_test.go`, `hf_checkpoint_resolve_test.go`, `hf_checkpoint_executable_test.go`, `hf_checkpoint_qual_test.go` (`TestSmolLM2PinnedCheckpointQualification`, env-gated) | Snapshot eksternal terpin SmolLM2 (§4) — tidak di-vendor, diverifikasi SHA-256 per file oleh test; fixture sintetis writer-sendiri untuk tier CI | `MODEL_INTEROP.md` (matriks + paragraf kualifikasi T32.5), `KNOWN_LIMITATIONS.md` | Metrik beban per fase (`CollectLoadMetrics`: index_parse/tensor_mapping/shard_reads/conversion/binding) dari test lifecycle; belum ada pengukuran load kompetitif eksternal. |
| **TASK_33** — Decoder compiled (llama-family) | `src/nncompile/decoder*.go` (`CompiledDecoderSession`, lowering, bucketed static-shape ADR-0022), kontrak `decoder_contract*.go` | `decoder_lowering_test.go`, `decoder_kv_test.go`, `decoder_parity_t335_test.go`, `decoder_session_t334_test.go` | Model kecil sintetis in-test (tiny tied/untied, batch 1–3, float32/float64); **tidak** ada kualifikasi compiled pada checkpoint nyata | `COMPILER.md` §decoder, `MODEL_INTEROP.md`, `KNOWN_LIMITATIONS.md` | `decoder_bench_test.go`: klasifikasi **functional but not faster than eager** pada setiap workload terukur (default pipeline opt-in/off). Angka kompetitif eksternal compiled tidak ada dan tidak diasumsikan. |
| **TASK_34** — Model-backed SFT | `src/training/sft_trainer*.go`, `recipe_loaded*.go` (`LoadedModelRecipe`), `cmd/sft` | `recipe_loaded_test.go`, `recipe_loaded_checkpoint_test.go`, `recipe_loaded_resume_external_test.go`, `sft_trainer_test.go`, `cmd/sft/main_test.go` (`TestSFTCLIEndToEnd`); tier SmolLM2 env-gated `recipe_loaded_smol_test.go` | `src/training/testdata/t34_instruction_fixture.jsonl` (6 record asli, SHA-256 tercatat di TASK_34); tier CI tiny tied-Llama generated in-test; snapshot SmolLM2 terpin untuk tier env-gated | `MODEL_INTEROP.md` baris SFT, `KNOWN_LIMITATIONS.md` | Kualifikasi lokal: loss trajectory, checkpoint/restore eval identik, waktu dinding tier SmolLM2 (181 dtk, 2 step SGD — konteks, bukan benchmark kompetitif). Benchmark training generik T12.3 ada tetapi bukan SFT model-backed yang sama. |
| **TASK_35** — Model-backed LoRA lifecycle | `src/peft/lora.go`, `inject.go` (`InjectLoRAIntoDecoderOnly` baris 83), `adapter_file*.go`; recipe `src/training/recipe_loaded_lora*.go`; `cmd/lora` | `src/peft/inject_test.go`, `lora_test.go`, `adapter_file_test.go`, `recipe_loaded_lora_test.go`; tier SmolLM2 env-gated `recipe_loaded_lora_smol_test.go` | Tiny tied-Llama CI tier + snapshot SmolLM2 terpin (env-gated, 230400 elemen adapter, file 954686 byte — kualifikasi T35.5) | `MODEL_INTEROP.md`, `KNOWN_LIMITATIONS.md` (batas: dense Linear float32 eager saja; QLoRA/DoRA/dll. tidak terkualifikasi) | `src/peft/lora_bench_test.go` overhead forward mikro; kualifikasi T35.5 mencatat step time dan overhead inferensi lokal. **Tidak ada** perbandingan eksternal LoRA. Status bukti: lokal di working tree, native CI belum dikonfirmasi. |
| **TASK_36** — GGUF Q6_K packed CPU | `src/interop/ggml_q6k.go`, `src/compute/packed_q6k.go`, binding `src/inference/gguf_packed.go` (`packedGGMLTypeOf` +Q6_K), manifest `gguf_compat.go` | `ggml_q6k_test.go`, `gguf_q6k_test.go` (termasuk env-gated `TestGGUFRealQ6KPackedBindSmoke`), conformance T36.3 | File eksternal terpin `qwen2.5-0.5b-instruct-q6_k.gguf` (§4 jalur B) — tidak di-vendor | `MODEL_INTEROP.md` §GGUF (Q6_K satu-satunya tipe-K terdekode), `PERFORMANCE_BASELINES.md` §Q6_K (berlabel dirty-tree), `KNOWN_LIMITATIONS.md`, `MEMORY_MODEL.md` | Internal packed-vs-dense dan kernel `BenchmarkPackedMatVecQ6K` dengan token identik (T36.4, dirty-tree); paritas vs llama.cpp/Ollama terpin. **Tidak ada** baris PyTorch/Candle/Burn/TensorFlow untuk eksekusi GGUF packed — dan memang tidak ada yang setara (§5 W6). |

## 4. Seleksi model utama dan checkpoint terpin (T37.0 butir 3)

### 4.1 Jalur A (utama) — SafeTensors, inference, SFT, LoRA

| Atribut | Nilai |
|---|---|
| Model | `HuggingFaceTB/SmolLM2-135M-Instruct` |
| Arsitektur | `llama` / `LlamaForCausalLM`, tied embeddings, satu-satunya checkpoint nyata yang terkualifikasi penuh oleh jalur GoTorch |
| Revisi terpin | `83212e1e2b3cfd6958f3707877bb878945dea8ee` |
| File bobot | `model.safetensors` single-file BF16, 272 tensor, tanpa `lm_head.weight` terpisah |
| SHA-256 bobot | `5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c` |
| Tokenizer | `tokenizer.json` ByteLevel+Digits terpin pada revisi yang sama; paritas token-ID eksak adalah gerbang T32.5, bukan asumsi |
| Lisensi | Apache-2.0 |
| Godaan yang ditolak | Qwen2.5 SafeTensors: mapping attention-bias-nya belum ter-wire melalui HF builder (TASK_32 §T32.0), jadi memilihnya sebagai model utama akan mencampur pekerjaan mapping baru ke dalam gate integrasi. |

Alasan pemilihan: ini satu-satunya checkpoint yang sudah mempunyai rantai
bukti ujung-ke-ujung di GoTorch — loader + tokenizer parity (TASK_32), forward
dibandingkan referensi PyTorch/transformers float32 pada checkpoint yang sama
(argmax token berikut cocok), tier SFT env-gated yang sudah dieksekusi lokal
(TASK_34), dan tier LoRA env-gated yang sudah dieksekusi lokal (TASK_35).
Tidak ada kandidat lain yang dapat menutup T37.1 tanpa membuka task
pendahulunya sendiri.

Kelayakan eksekusi di framework luar **tidak diasumsikan dari seleksi ini**.
Spike kelayakan per framework adalah pekerjaan T37.2, dan verdict awalnya
didefinisikan di §5. Untuk PyTorch, jalur referensi sudah terbukti ada
(perbandingan forward T32.5 memakai PyTorch/transformers pada bobot yang sama).
Untuk Candle, Burn, dan TensorFlow, §5 menyatakan syarat bukti yang harus
dipenuhi sebelum baris apa pun boleh disebut comparable; tanpa bukti itu
barisnya tertulis unsupported/not run dengan alasan — persis perlakuan yang
dituntut TASK_37 T37.2 untuk TensorFlow, diperluas secara konsisten ke semua
framework.

### 4.2 Jalur B (sekunder) — GGUF terkuantisasi, hanya untuk TASK_36

| Atribut | Nilai |
|---|---|
| Model | `Qwen/Qwen2.5-0.5B-Instruct-GGUF` @ `9217f5db79a29953eb74d5343926648285ec7e67` |
| File Q6_K (TASK_36) | `qwen2.5-0.5b-instruct-q6_k.gguf`, SHA-256 `2f82233630c349ccf6b8daccf48f9a7865713d9f08a2eadfa456cebe9b97c7f5` |
| File Q4_0 (kontrol TASK_30) | SHA-256 `7671c0c3…ed` (lengkap di audit TASK_30/T36.0 §5.1) |
| Lisensi | Apache-2.0 |

Jalur B terpisah dari Jalur A karena kapabilitas TASK_36 (packed GGUF) secara
struktural tidak dapat dilatihkan oleh checkpoint SafeTensors, dan sebaliknya
SFT/LoRA Jalur A tidak dapat dijalankan dari file GGUF packed. Angka antar-jalur
tidak pernah dibandingkan. Prompt fixture tiap jalur di-hash terpisah dan
token-ratio prompt untuk Q6_K yang sudah tercatat
(`[785 6722 315 9625 374]`, "The capital of France is") hanya berlaku untuk
Jalur B.

## 5. Klasifikasi komparabilitas workload (T37.0 butir 4)

Verdict memakai kosakata `COMPETITIVE_TARGETS.md` §5: **comparable** /
**partially comparable** / **unsupported** / **not comparable (excluded)**,
ditambah syarat bukti yang mengubah verdict secara sah. Klasifikasi awal untuk
Candle/Burn/TensorFlow pada workload model adalah *keputusan di muka*: baris
hanya naik menjadi comparable bila spike T37.2 membuktikan syaratnya; tanpa
spike, posisi default-nya adalah not run dengan alasan tercatat, bukan
diasumsikan bisa.

| ID | Workload | GoTorch | PyTorch | Candle | Burn | TensorFlow | Syarat / alasan |
|---|---|---|---|---|---|---|---|
| W1 | Operasi tensor bersama CPU: elementwise add/relu f32, reduction-sum, matmul 64×64 dan 256×256 f32 | Pure Go (+ SIMD/OpenBLAS sebagai strata terpisah) | comparable (eager; `compile` strata terpisah termasuk waktu compile) | comparable | comparable | comparable | Semua framework dapat menjalankan operasi yang sama pada CPU. Syarat publishable yang belum dipenuhi matriks interim 2026-12-11: verifikasi numerik silang **sebelum** timing untuk semua framework (bukan hanya self-check), versi terpin, skrip tertahan, thread budget dinyatakan per strata. |
| W2 | MLP kecil forward + backward + satu langkah optimizer (spesifikasi aritmetika bersama: shape, init ter-hash, data ter-hash, seed, SGD lr) | comparable | comparable | partially comparable | partially comparable | partially comparable | Kesamaan didefinisikan pada spesifikasi numerik langkahnya, bukan pada modul NN masing-masing framework. Naik ke comparable hanya bila trajectory loss/grad-norm cocok dalam toleransi terpin; library NN yang berbeda tanpa spesifikasi bersama tetap partial. |
| W3 | Inferensi decoder Jalur A end-to-end: load SmolLM2 terpin (BF16→compute dtype dinyatakan), tokenisasi prompt ter-hash, prefill, greedy decode N token, KV incremental bila didukung | comparable (eager adalah baseline; compiled strata terpisah) | comparable | partially comparable awal | unsupported awal | not comparable (excluded) awal | Comparable mensyaratkan: bobot dan tokenizer identik terdigest, token-ID input identik, compute dtype identik (konversi BF16→F32 dinyatakan, bukan diam-diam), greedy/sampling identik, dan output token diverifikasi sebelum metrik waktu dikutip. TensorFlow tidak punya jalur native untuk checkpoint HF ini; konversi ke format TF/Keras mengubah jalur artefak dan wajib membuat waktu konversi terpisah (T37.2) — tanpa reproduksi manual op-level yang terverifikasi, barisnya excluded, bukan comparable. Candle/Burn naik dari partial/unsupported hanya melalui spike harness tertahan dengan syarat yang sama. |
| W4 | SFT terbatas Jalur A: batch token ter-hash dari fixture T34, masked loss, langkah optimizer, checkpoint save/resume | comparable internal (Go vs Go) + strata eksternal hanya bila syarat W3 terpenuhi | partially comparable | partially comparable awal | unsupported awal | not comparable (excluded) awal | Kesamaan wajib: token yang terlihat, batching/packing, mask, objective, optimizer dan hyperparameter, jumlah langkah, presisi. Hasil yang dilaporkan adalah loss trajectory + waktu; throughput tanpa trajectory yang cocok dalam toleransi adalah invalid (§5.1). |
| W5 | LoRA Jalur A: injeksi target q/v semua layer, base beku, train A/B, save/load adapter, inferensi dengan adapter | comparable internal | partially comparable | partially comparable awal | unsupported awal | not comparable (excluded) awal | Kesamaan didefinisikan secara numerik (target proyeksi, rank, alpha/scaling, inisialisasi A/B, optimizer), bukan ekuivalensi library PEFT. Library LoRA pihak lain dengan inisialisasi/default berbeda bukan head-to-head. |
| W6 | Eksekusi GGUF packed Jalur B (Q6_K/Q4_0 direct packed) | comparable internal (packed vs dense GoTorch) | not comparable (excluded) | not comparable (excluded) | not comparable (excluded) | not comparable (excluded) | Tidak ada framework pembanding yang menjalankan kernel GGUF packed yang sama; PyTorch dkk. hanya dapat men-dekuantisasi, yang merupakan jalur berbeda. Baris ini adalah kualifikasi internal + paritas token vs referensi llama.cpp/Ollama terpin (runtime referensi, bukan framework kompetitor), dan tidak masuk matriks kompetitif. |
| W7 | Eager vs compiled | comparable internal (eager vs `CompiledDecoderSession`; pipeline opt-in, compile time per spesialisasi dipisah) | partially comparable (`torch.compile` strata terpisah) | partially comparable (jalur backend/fusion Burn/Candle dinyatakan apa adanya) | partially comparable | partially comparable (graph `tf.function`) | Model capture berbeda-beda (dokumenkan, jangan pura-pura API identik — `COMPETITIVE_TARGETS.md` Lane C). Perbandingan sah hanya pada level workload: waktu compile/setup terpisah dari steady-state, output terverifikasi, fallback terlihat. GoTorch compiled saat ini functional-not-faster (TASK_33), jadi ekspektasi T37.1 adalah paritas fungsional dan pencatatan overhead, bukan klaim speedup. |

### 5.1 Perbandingan yang dinyatakan invalid dan dikeluarkan

- Model, bobot, tokenizer, dtype/kompute, sequence/batch, atau thread budget berbeda yang disajikan sebagai head-to-head.
- Waktu konversi/ekspor dicampur ke dalam waktu load atau steady-state tanpa pemisahan; atau sebaliknya konversi disembunyikan sama sekali.
- Benchmark kernel mikro disajikan sebagai eksekusi model, atau sebaliknya.
- Angka Pure Go, SIMD, dan OpenBLAS dicampur dalam satu seri; angka satu thread dibandingkan dengan angka multi-thread tanpa label strata.
- Angka dirty-tree dibandingkan dengan baseline clean, atau cross-build disajikan sebagai kualifikasi runtime native.
- Satu run tunggal, atau run tanpa verifikasi output/gradien/loss sebelumnya.
- Pairing "mendekati" (mis. MLP dtype campuran vs f32 murni) disajikan sebagai identik.
- Skor gabungan tunggal lintas workload/framework sebagai ranking keseluruhan.

## 6. Protokol pengukuran (T37.0 butir 5)

Protokol ini dikunci **sebelum** pengumpulan data T37.2. Perubahan terhadapnya
setelah data diambil harus dicatat sebagai amendemen task, bukan edit diam-diam.

### 6.1 Fase yang dipisah pada setiap workload

Konversi/ekspor artefak (bila ada) → parse → load/bind → tokenizer → kompilasi
graph/plan (bila ada) → warmup (tidak dilaporkan) → prefill → token pertama →
decode steady-state → (training: step dan checkpoint save/restore terpisah) →
close. Biaya user end-to-end (termasuk konversi) **dan** biaya runtime terisolasi
keduanya dilaporkan, tidak dicampur.

### 6.2 Definisi cold dan warm yang operasional dan jujur

- **Cold run:** proses baru; untuk load: file belum ter-map oleh proses ini;
  status OS page-cache dinyatakan sebagai `cache-state-uncontrolled` kecuali
  bila flush cache OS benar-benar tersedia dan dilakukan — di Windows host
  referensi tidak ada flush yang dapat diandalkan, jadi labelnya jujur
  "process-cold, cache-state-uncontrolled", bukan klaim cold-disk.
- **Warm/steady-state:** model sudah termuat dan ≥2 iterasi warmup yang sama
  telah dijalankan dan dibuang (kecuali untuk metrik load itu sendiri, warmup
  berfungsi memanaskan allocator/runtime, bukan mengulang load). untuk decode,
  steady-state diukur dari callback/token setelah token pertama.
- First-ever execution pada jalur compiled diukur sebagai cold-start kompilasi
  terpisah (pola `BenchmarkExecutionEngineColdStart` vs steady-state yang sudah
  ada di kolektor).

### 6.3 Repetisi dan statistik

- Kernel/mikro: mengikuti kolektor TASK_12 — `-count ≥5`, `-benchtime 200ms`,
  median dan CV% dari sampel mentah yang tertahan.
- Inferensi E2E: ≥5 measured run per konfigurasi untuk metrik load/TTFT
  (proses baru per run untuk load); decode steady-state diukur pada setiap run
  dan dimediankan. Run yang gagal correctness dibuang dari statistik waktu dan
  dicatat sebagai kegagalan, bukan sebagai sampel lambat.
- Training (W4/W5): ≥3 ulangan penuh adalah minimum karena biayanya, dengan
  syarat trajectory loss/grad-norm setiap ulangan cocok dalam toleransi
  terpin (deterministik per seed); bila trajectory tidak cocok, run dinyatakan
  invalid, bukan dirata-rata. Deviasi dari minimum mana pun dicatat per workload.
- Pelaporan: median + CV% (+ min/max pada raw), tidak pernah mean-only.
  Pita kepercayaan memakai gerbang TASK_12 apa adanya: CV ≤20% trustworthy;
  20–35% warning; >35% noisy/inconclusive — verdict kompetitif tidak boleh
  dinyatakan dari pengukuran noisy. Regresi ≥10% dari baseline seri yang sama
  mengikuti exit code gerbang (0 pass / 3 noisy / 2 hard).

### 6.4 Kontrol noise dan lingkungan

- Host yang sama untuk setiap pasangan head-to-head; power scheme/policy
  dicatat (host referensi: High performance), daya AC, dan keadaan termal
  kasar bila diketahui. Background load tidak dapat dikontrol dari repo;
  sebagai gantinya CV adalah gerbangnya — pengukuran yang bising dinyatakan
  inconclusive, bukan dipaksa menjadi verdict.
- Thread budget eksplisit dan dicatat: Go `GOMAXPROCS` disetel eksplisit pada
  invokasi (kode tidak boleh mengubahnya diam-diam secara proses-global);
  PyTorch `torch.set_num_threads` pada budget yang sama dengan strata 1-thread
  dilaporkan terpisah; thread Candle/Burn dicatat dari konfigurasi harnessnya
  (matriks interim memakai default library — T37.2 tidak boleh mengulangi itu
  tanpa label).
- Konfigurasi backend dinyatakan per angka: Pure Go / SIMD (`GOEXPERIMENT=simd`)
  / OpenBLAS (`-tags=gotorch_blas` + `GOTORCH_OPENBLAS_LIBRARY`) sebagai seri
  terpisah; commit dan flag `git_dirty` wajib ada — angka dari tree kotor
  berlabel interim dan tidak pernah masuk tabel publishable.
- Blok lingkungan minimum per record (warisan `COMPETITIVE_TARGETS.md` §5 dan
  kolektor): commit + dirty flag, versi framework dan toolchain/compiler,
  OS/CPU/RAM/topologi, build flags, backend dan jalur fallback aktual,
  repo model + revisi immutable + SHA-256 file, revisi tokenizer + hash,
  hash fixture prompt/data, dtype dan format kuantisasi, batch/sequence/
  token generate, jumlah thread, prosedur cold/warm, dan kriteria correctness
  beserta toleransinya.

### 6.5 Gerbang correctness sebelum timing

Tidak ada angka waktu yang dikutip sebelum keluaran workload itu terverifikasi
pada run yang sama: token-ID/logit untuk inferensi (toleransi per operasi dari
`TESTING_BENCHMARKS.md`), loss trajectory dan grad-norm untuk training,
output tensor untuk W1/W2. Correctness adalah gerbang terpisah dari gerbang
performa (pola gerbang regresi TASK_12): kegagalan correctness =
workload tidak comparable pada run itu, bukan angka lambat.

## 7. Ruang lingkup turunan untuk T37.1–T37.4 (bukan pekerjaan T37.0)

1. **T37.1 — harness kualifikasi E2E.** Test env-gated yang ada adalah gerbang
   correctness, bukan harness timing. T37.1 menjalankan rantai Jalur A
   (load→tokenize→prefill→decode→cancel→eager/compiled) dan Jalur B terpisah
   (packed vs dense + fallback), SFT + resume, LoRA lifecycle, dan uji
   malformed/limit/konkurensi — dengan invokasi eksplisit di luar filter
   default kolektor (§2) memakai skema dan protokol §6.
2. **T37.1 — prasyarat kebersihan bukti.** Sebelum angka publishable apa pun:
   TASK_35 dan TASK_36 terkunci pada commit bersih dengan native CI hijau.
   Sampai saat itu semua pengukuran T37 berlabel interim dirty-tree.
3. **T37.2 — harness eksternal tertahan.** Skrip PyTorch diperluas di
   `tools/pytorch-benchmark/`; harness Candle/Burn/TensorFlow dibuat sebagai
   direktori terisolasi setara (di luar modul Go, versi terpin, lisensi
   ditinjau — pola T12.5) sehingga skrip + raw JSON tertahan di repo.
   Keputusan instalasi TensorFlow (≈600 MB) adalah keputusan host/owner pada
   tahap itu; tanpa itu baris TensorFlow tetap tertulis sesuai §5.
4. **T37.2 — spike kelayakan W3–W5.** Urutan yang diusulkan: PyTorch dulu
   (jalur referensi sudah terbukti pada checkpoint yang sama), lalu Candle,
   Burn, TensorFlow — setiap spike membuktikan syarat §5 atau mencatat
   unsupported/not run dengan alasan presisi. Tidak ada substitusi model/
   presisi/dataset yang diam-diam untuk mengisi tabel.
5. **T37.2 — regimentasi strata.** W1 memakai generator laporan TASK_12;
   W2–W5 dibuktikan pada spesifikasi numerik bersama; W6 tetap internal;
   W7 memisahkan waktu compile dari steady-state di semua framework.
6. **T37.3 — platform.** Pengukuran native mengikuti workflow terjadwal yang
   sudah ada (tiga target); fixture besar yang tidak muat dinyatakan skipped
   secara eksplisit; cross-build hanya dicatat sebagai cross-build.
7. **T37.4 — rekonsiliasi.** Status TASK_35 di `TASK.md` §3.2 dan bukti
   TASK_36 ditutup hanya dengan evidence CI, bukan dengan header task.

## 8. Pemetaan checklist T37.0

| Butir T37.0 | Bukti pada dokumen ini |
|---|---|
| Audit harness, skema, baseline platform, gerbang regresi, perbandingan framework sebelumnya | §2 (kolektor, skema `gotorch-benchmark/1` + `pytorch-benchmark/1` + `gotorch-performance-report/1` + compare `gotorch-benchmark-compare/1`, gerbang CV/alokasi, workflow terjadwal, T12.5, PERF_MATRIX interim, jalur GGUF) |
| Peta kapabilitas → source, integration test, fixture, dokumentasi, benchmark evidence | §3 (TASK_32–TASK_36 per baris) |
| Seleksi satu arsitektur utama + checkpoint terpin bersama | §4.1 Jalur A SmolLM2 terpin; §4.2 Jalur B Qwen2.5 GGUF terpisah untuk TASK_36 |
| Definisi comparable / partially comparable / not comparable; eksklusi invalid | §5 (W1–W7 + syarat kenaikan verdict) dan §5.1 (daftar invalid) |
| Definisi cold/warm, repetisi, statistik, noise control sebelum pengumpulan hasil | §6 (fase, definisi cold yang jujur, repetisi minimum, median/CV + pita gerbang, kontrol lingkungan, gerbang correctness) |

## 9. Bukti verifikasi T37.0

- Telusur sumber langsung atas file dan skrip yang dikutip di §2–§3 pada
  working tree `main` @ `c58eaf0`
  (`collect-benchmarks.ps1`, `compare-benchmarks.ps1`,
  `generate-performance-report.ps1`, `benchmarks.yml`,
  `pytorch_benchmark.py`, audit T12.0–T12.7, audit/kualifikasi
  TASK_32–TASK_36, `PERF_MATRIX_20261211.md`).
- `git status --porcelain` terhitung 112 entri pada awal audit — dasar label
  dirty-tree di header dokumen ini.
- Tidak ada kode yang diubah dan tidak ada benchmark yang dijalankan pada
  T37.0; verifikasi tahap ini adalah konsistensi rujukan (file, fungsi, dan
  env-gate yang dikutip benar-benar ada pada path tersebut) plus pemeriksaan
  dokumentasi standar repo.
- Sisa keterbatasan yang dinyatakan terus terang: kelayakan Candle/Burn/
  TensorFlow untuk W3–W5 belum dibuktikan (sengaja, itu spike T37.2); status
  native-CI TASK_35/TASK_36 belum terkunci; definisi cold-cache sejati tidak
  dapat dijamin di host Windows (§6.2).
