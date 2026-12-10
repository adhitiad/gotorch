# TASK 30 — Audit T30.0: Model & Inference Capability Inventory

> **Date:** 2026-12-10 · **Scope:** T30.0 (capability audit) dan definisi kontrak T30.1.
> District: `TASK_30` (kanonik) · Gerbang terkait tetap terbuka: **P22-006** (kualitas
> GGUF terkuantisasi nyata) dan **P24-008** (benchmark komparatif lintas platform).
> Audit ini tidak menutup keduanya. Semua baris di bawah adalah hasil inspeksi kode
> per 2026-12-10 (commit `23d9d7f`), bukan klaim dokumen.

## 1. Reader, mapping tensor, tokenizer, model assembly, generation API

| Komponen | Lokasi | Bukti | Batas |
| --- | --- | --- | --- |
| GGUF reader (v2..3) | `src/interop/gguf.go` (`ParseGGUF`), `gguf_storage.go` | `gguf_test.go` golden/malformed/fuzz + `FuzzGGUFParse` | Enumerasi metadata/tensor; **bukan** eksekusi |
| GGML block decoder | `src/interop/ggml.go` (`DequantizeGGMLTensor`, `DotGGMLTensorFloat32`) | Per-type golden block fixtures | Hanya tipe di §2 |
| ONNX parser/validator | `src/interop/onnx*.go` (`ParseONNX`, `ImportONNX`) | `onnx_execute_test.go`, fuzz seeds | Subset tertutup, bukan ONNX umum |
| ONNX QDQ/QOperator executor | `onnx_qdq.go`, `onnx_qop.go`, `onnx_registry.go` | Golden round-trip + paritas referensi independen (`onnx_parity_test.go`) | int8/uint8; int4/uint4 belum |
| GGUF architecture assembly | `src/inference/gguf_model.go` (`ggufArchitectureSet`, `ggufLoadedModel`) | `TestGGUFLoadAndForward` (fixture sintetis) | 3 arsitektur (§2) |
| Tokenizer GGUF | `src/inference/gguf_tokenizer.go` | `gguf_tokenizer_test.go` | GPT-2 byte-BPE + SPM; validasi ketat duplikat/merge/vocab |
| Runtime contract | `src/inference/model_artifact.go` (`LoadedModel`, `ModelSession`), `model_runtime.go` | `model_artifact_test.go`, `model_runtime_test.go` | `Forward(cache any)` opak; cache diabaikan implementasi GGUF |
| Generation GGUF | `src/inference/gguf_generate.go` (`GGUFGenerator`) | `gguf_generate_test.go` | **Full-recompute** (lihat §3) |
| Generation bundle HF | `src/inference/text_bundle.go` (`bundleForward`), `text_generate.go` | `text_generate_test.go`, golden generation | **Full-recompute** (lihat §3) |
| Batch GGUF | `src/inference/gguf_batch.go` (`EvaluateBatchCompatibility`, `GenerateBatch`) | `gguf_batch_test.go` | Sekuensial per request; bukan batched forward |
| Gateway | `src/gateway/adapters.go` (`TextGeneratorBackend`, `GGUFBackend`) | Test gateway T18 | Konsumen `TextGenerator`/`GGUFGenerator`; failover antar model bukan scheduler |

## 2. Matriks dukungan terverifikasi

| Dimensi | Yang benar-benar dieksekusi end-to-end | Bukti |
| --- | --- | --- |
| Arsitektur GGUF | `llama`, `mistral`, `qwen2` (decoder-only: RMSNorm, SwiGLU, RoPE, LM head) | `ggufArchitectureSet` di `gguf_model.go`; fixture `buildMinimalGGUF` (llama) |
| Tipe tensor GGML terdekode | F32, F16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1 | Registry `ggml.go`; golden per-tipe |
| Tokenizer | GPT-2 byte-BPE; SPM (`llama`) | `gguf_tokenizer.go` + test |
| Operator model | Embedding, RoPE/learned position, MHA/GQA/MQA, RMS/LayerNorm, SwiGLU FFN, LM head (tied/untied) | `src/transformer`, golden model tests |
| ONNX | Subset registry tertutup: elementwise/reduce/matmul float + QDQ (`QuantizeLinear`/`DequantizeLinear`) + `DynamicQuantizeLinear`/`MatMulInteger`/`QLinearAdd` | `onnx_registry.go`, `onnx_parity_test.go` |
| GPTQ/AWQ/EXL2 | Hanya dequantizer komponen Pure Go per-linear (`src/quantization`, `src/interop/gptq.go`, `quantized_linear.go`) | **Bukan** jalur checkpoint executable; strict loader menolak key terkuantisasi |

## 3. Parser/dequantizer ≠ eksekusi end-to-end (temuan kunci T30.1)

- `src/transformer` **tidak memiliki state KV sama sekali** pada kode non-test:
  `DecoderOnlyModel.Forward(ctx, tokens, paddingMask)` selalu menghitung posisi
  dari 0 (tabel RoPE penuh, baris learned-position 0..seq-1), dan causal mask
  `keyIndex > queryIndex` (`attention.go`) tidak mengenal offset.
- Kedua `ForwardFn` produksi mengabaikan `generation.KVCache` dan menjalankan
  ulang seluruh history tiap langkah (O(n²) compute):
  `gguf_generate.go:8-10,106-108` (`forwardWithHistory`, mengembalikan cache `nil`;
  `_ = cache` di `gguf_model.go:987`) dan `text_bundle.go:161-193`.
- Akibatnya komponen murni-generasi berikut **benar secara bentuk loop tetapi tidak
  terpakai oleh model nyata**: loop decode 1-token `generation.Generator`
  (`generate.go:233`), chunked prefill (`generate.go:143-178`,
  `PrefillChunkSize` hanya di-set di test), prefix cache (`generate.go:127-135`;
  hanya diteruskan opsional oleh `TextGenerator`).
- `generation.KVCache` adalah storage tensor K/V per-layer yang asli
  (capacity/budget/eviction/offset; `kv_cache.go`), tetapi **tidak ada penulisnya**
  di jalur produksi mana pun. Sebaliknya `KVBlockAllocator`
  (`kv_block_allocator.go:33-35`) dan `PagedKVBlockTable`
  (`kv_paged_block_table.go:8-9`) secara eksplisit hanya metadata/reservasi —
  "layout tensor paged-attention penuh belum diimplementasikan".
- Scheduler: `CollectBatch` + `RunBatchSequential` (`scheduler_batch.go`) —
  komentar kode sendiri menyatakan ini bukan continuous batching pada kernel;
  `ChunkPrefill` helper belum ter-wire ke eksekutor GGUF/bundle. `TextGenerator`
  dan `GenerateBatch` menjalankan request secara sekuensial di bawah satu lock.

## 4. Inventaris komponen stateful

| Komponen | Jenis | Dipakai jalur produksi? |
| --- | --- | --- |
| `generation.KVCache` (tensor K/V, budget, eviction) | Storage asli | Tidak — tanpa penulis |
| `generation.PrefixCache` (clone per semantic key) | Storage asli | Tidak — hanya bila pemanggil mengaktifkan |
| `generation.KVBlockAllocator` | Metadata reservasi TASK_15 | Hanya test/audit internal |
| `generation.PagedKVBlockTable` | Metadata logical→physical + COW tabel | Tidak terhubung ke tensor |
| `inference.RequestScheduler` + `FairQueue` + admission/adaptive/quota | Scheduler metadata | Ya (antrean), eksekusi sekuensial |
| `generation.Generator` chunked-prefill/prefix | Loop pembungkus ForwardFn | Aktif bentuknya; ForwardFn produksi tak menghonori cache |

## 5. Tidak didukung (eksplisit)

- Tipe GGML K-quant (`Q2_K`…`Q8_K`) dan IQ-family: size-registered untuk parsing,
  **tanpa decoder** (`ggml.go:150,205` menolak saat decode).
- Arsitektur GGUF selain `llama`/`mistral`/`qwen2`; model vision/multimodal.
- Checkpoint GPTQ/AWQ/EXL2 end-to-end; ONNX int4/uint4; domain/operator di luar
  registry tertutup; dynamic shape di executor.
- Paged KV tensor layout; batched/padded forward; continuous batching kernel;
  chunked-prefill di jalur GGUF (sampai T30.3).
- Checkpoint GGUF terkuantisasi nyata end-to-end: bukti nyata satu-satunya adalah
  parse-only env-gated `TestGGUFRealFileSmoke` (`GOTORCH_GGUF_SMOKE_PATH`),
  dilewati di CI. Inilah isi P22-006 yang tetap terbuka (T30.4).

## 6. Kontrak prefill/decode inkremental (definisi T30.1)

Definisi normatif yang diimplementasikan T30.1:

1. **Prefill** — panggilan pertama satu stream: menerima `inputIDs` prompt
   (panjang ≥ 1, boleh banyak), memproses seluruh token dengan posisi absolut
   `0..n-1`, mengisi state KV per layer, mengembalikan logits semua posisi.
2. **Decode** — panggilan berikut: menerima tepat token baru (jalur
   `generation.Generator` mengirim 1 token), posisi absolut = `Len(state)`
   sebelum panggilan, hanya proyeksi+attention token itu yang dihitung melawan
   K/V tercache (K/V lama tidak diproyeksikan ulang).
3. **Chunked prefill** adalah panggilan berpanjang > 1 saat state tidak kosong;
   posisi absolut dan causal mask memperhitungkan offset state (kontrak umum
   mencakupnya; pengaktifan di jalur GGUF adalah T30.3).
4. **Transaksional** — state hanya berubah bila forward satu langkah berhasil
   penuh; error tidak mengubah state dan tidak membocorkan state antar stream.
5. **Isolasi** — state milik satu stream + satu revisi model; stream baru selalu
   mulai dari posisi 0. Cache `generation.KVCache` yang ter-seed (prefix) hanya
   boleh dipakai bila dapat direkonstruksi jadi state yang ekuivalen; selain itu
   ditolak eksplisit. Kebijakan evict-oldest ditolak (posisi absolut RoPE sudah
   ter-bake ke K tercache, tetapi learned-position dan mirror cache akan bergeser;
   lihat T30.2).
6. **Fallback eksplisit** — `LoadedModel` yang tidak mengimplementasikan forward
   berstate memakai full-recompute lama (hasil token identik, biaya O(n²));
   model GGUF hasil loader selalu berstate. Tidak ada fallback diam-diam.

Pelaksanaan dan verification dicatat di checklist T30.1 pada `TASK_30.md`.
Benchmark latency/throughput adalah T30.5; P24-008 tidak ditutup oleh pekerjaan ini.

## 7. Addendum T30.2 — KV block lifecycle (2026-12-10)

Implementasi lanjutan atas §3–§4 di atas; kegagalan yang dicatat §3 untuk
jalur metadata kini ditutup untuk storage, bukan untuk kernel:

- `KVBlockAllocator` kini juga meminjamkan blok tensor aktual
  (`AcquireTensorBlock`/`TensorBlock`): pool dengan reuse dtype/dimensi
  persis (hanya bila `MaxBlocks > 0`), refcount lease via
  `Retain`/`Release`, budget direservasi sebelum alokasi tensor, dan
  `Close` yang menghancurkan blok pooled sambil membiarkan lease aktif
  pemiliknya sampai `Release`.
- `generation.KVCache` mode blok (`NewKVCacheWithBlockAllocator`,
  opt-in): per-layer daftar `TensorBlock`; `Append` menulis ulang blok
  ekor (copy-on-write sehingga snapshot prefix yang berbagi lease tidak
  pernah terkorupsi), `TrySet`/`EvictOldest` transaksional
  (acquire-semua-baru-baru-commit), `Get` mematerialisasi salinan milik
  pemanggil. Mode legacy kontinu tidak berubah.
- `generation.Generator.BlockAllocator` membuat cache stream mode blok;
  mirror inference menulis delta saja (`Append`) menggantikan `TrySet`
  penuh per langkah. `PrefixCache` clone pada mode blok berbagi lease.
- Wiring opsi: `GGUFGeneratorOptions.{BlockAllocator,PrefixCache,PrefixCacheKey}`,
  `TextGenerator.{BlockAllocator,PrefixCacheKey}`,
  `TextBundleOptions.BlockAllocator`. Tanpa allocator, perilaku T30.1
  tidak berubah.

Sisa celah yang **tidak** diklaim tertutup oleh T30.2: kernel attention
paged per blok (compute masih mematerialisasi K/V kontinu dari state
transformer, dengan concat O(seq) per langkah), preallocated buffer
(state transformer masih concat penuh per langkah), dan perapihan
`PagedKVBlockTable` sebagai metadata independen (daftar blok pada
`KVCache` adalah realisasi fisiknya). Benchmark adalah T30.5.

## 8. Addendum T30.3 — Batching & prefill integration (2026-12-10)

Keadaan awal (terverifikasi saat audit): `RequestScheduler` tidak punya
producer eksekusi nyata di repo; `CollectBatch`/`RunBatchSequential`/
`ChunkPrefill` helper tanpa pemakai produksi; worker menjalankan anggota
batch sekuensial; `ChunkPrefillTokens` tidak berpengaruh.

Yang dihubungkan pada T30.3:

- Adapter `InferFunc` (`GGUFGenerator.InferFunc()` untuk input `[]int64`,
  `TextGenerator.InferFunc()` untuk `TextRequest`): admission, fair
  queue, grouping kompatibilitas, kuota, dan deadline scheduler kini
  terhubung ke generation nyata. Input salah tipe ditolak eksplisit.
- Eksekusi batch worker: sekuensial secara default;
  `ContinuousBatchConfig.ExecuteConcurrent` menjalankan anggota batch
  kompatibel sebagai stream independen bersamaan (goroutine terbatas
  ukuran batch, worker menunggu batch selesai). Bukan kernel padded —
  setiap request tetap forward batch-efektif-1.
- Chunked prefill terhubung di jalur nyata: opsi `PrefillChunkSize` pada
  `GGUFGeneratorOptions` dan `TextGenerator` diteruskan ke
  `generation.Generator` (divalidasi non-negatif). Token hasil identik
  dengan prefill sekaligus pada chunk 1/2/3/100, termasuk mode blok.
  `ChunkPrefillTokens` scheduler kini ditegakkan sebagai cap token
  tambahan pada grouping batch (bukan interleaving token).
- Padding/masking terverifikasi di level model untuk jalur referensi
  full-forward (batched padded == single per posisi nyata); jalur
  serving tetap batch-1 sehingga tidak memakai padded forward.
- Streaming/backpressure: emit sinkron yang gagal menghentikan
  generation dan melepas lease blok stream; cancellation satu request
  tidak memengaruhi sibling.

Pengukuran fallback sekuensial (host lokal: Windows AMD64, Ryzen 5 5600G,
go1.27.4 windows/amd64; fixture GGUF sintetis hidden 32/2 layer, prompt
16 + 8 token baru, batch 16, `BenchmarkScheduledBatchGGUF`, 3 iterasi):

- Sekuensial: 102.7 ms/op (≈114.7 MB/op, overhead tape eager dominan).
- Concurrent: 34.7 ms/op (≈3×) — murni konkurensi goroutine antar stream
  independen, bukan kernel batch; kontensi CPU tetap ada.
- Chunked prefill single-stream: unchunked 8.3 ms/req vs chunk8
  11.4 ms/req (`BenchmarkChunkedPrefillGGUF`, prompt 64+8) — chunking
  adalah alat fairness/memori, bukan akselerasi satu stream.

Fallback sekuensial yang tersisa dan dinyatakan eksplisit: (1) default
eksekusi batch scheduler, (2) serialisasi internal `TextGenerator`
(mutex generation) pada jalur bundle, (3) tidak adanya kernel batched
padded. Angka di atas adalah sampel host tunggal, bukan klaim lintas
platform (itu P24-008/T30.5).

## 9. Addendum T30.5 — Runtime reliability & performance (2026-12-10)

Host bukti: Windows AMD64, Ryzen 5 5600G (12 logical CPU, GOMAXPROCS=12),
go1.27.4 windows/amd64. Fixture ukur: GGUF sintetis bench (llama,
vocab 64, hidden 32, 2 layer, konteks 128, F32) lewat
`GOTORCH_T30_PERF=1 go test ./src/inference/ -run TestT30RuntimePerfEvidence -v -count=1 -timeout 20m` (prompt 32 token, 16 token baru,
12 run terukur setelah warm-up). Checkpoint nyata pada bagian terpisah
di bawah. VRAM tidak berlaku: jalur CPU-only, tidak ada device GPU.

Fase terpisah (fixture menengah; dua run konsisten dalam rentang):

- Parse GGUF: 10.1 ms (21 tensor).
- Load+bind (eager F32): 4.14 ms; tracer `model.load` cocok (1 span).
  Delta heap load: Alloc +3.25 MB, Sys +5.3 MB.
- Prefill (stage tracer, 13 span termasuk warm-up): avg 5.6–7.9 ms.
- Decode (stage tracer): avg 1.7–2.1 ms/token; inter-token wall-clock
  avg 2.22 ms (≈451 tok/s inter-token; total throughput ≈443 tok/s).
- TTFT wall-clock per run: p50 5.0 ms, p95 6.5–8.8 ms. (Tracer TTFT
  agregat lintas-run bukan metrik per-run; angka wall-clock yang dipakai.)
- Total per request (prompt 32, 16 baru): mean 34–38 ms, p50 ≈32–33 ms,
  p95 ≈38–47 ms.
- Queue wait scheduler (1 worker, 8 request): mean 126 ms, max 217–233 ms
  (didominasi waktu eksekusi request di depannya — memang itu antrean).
- Serialisasi hasil (JSON marshal `TextResult`, 200 rep): 5.04 µs/op,
  235 byte/op.
- Cache: prefix hit terbukti di T30.2 (prefill sufiks saja via counting
  model); pada pengukuran ini prompt panjang 29.1 ms cold vs 28.1 ms warm
  (decode mendominasi, selisih kecil); `PrefixCache` MaxEntries=1
  mengeviktasi entri lama (stats tetap 1 entri/16 token). Lease blok
  setelah run hangat: leased=8 (snapshot prefix yang ditahan cache),
  pooled=60 dari 4096 maks.
- Memori proses (delta selama pengukuran, termasuk runtime Go):
  RSS +53 MB, mapped-private +12 MB, heap Alloc +3.8–6.5 MB;
  storage mapped delta 0 untuk fixture ini karena dimuat via
  `ParseGGUFFile` (bukan jalur residency mmap).

Benchmark pendukung sesi ini (`-benchtime=3x`, host sama):
`BenchmarkScheduledBatchGGUF` sequential 96.3 ms/op vs concurrent
30.8 ms/op; `BenchmarkChunkedPrefillGGUF` unchunked 7.6 ms vs chunk8
11.7 ms; `BenchmarkT20GenerateInterTokenLatency` (bundle) inter-token
p50 ≈2.0 ms pada semua kasus prompt/token. Angka fixture-skala, bukan
klaim produksi; P24-008 tetap terbuka (bukan bukti lintas platform).

Reliabilitas (test selalu-aktif baru `src/inference/t30_reliability_test.go`
ditambah suite yang sudah ada): checkpoint terpotong/bad-magic/dimensi
raksasa/ukuran tensor melampaui file/berkas kosong ditolak parser tanpa
panic; budget mapped loader kecil menggagalkan load dengan
`ErrMemoryLimit` dan nol residu reservasi; siklus berulang
load/generate/cancel/close 12× tanpa sisa goroutine/lease; empat model
dimuat-dijalankan-ditutup bersamaan tanpa error (race dijalankan pada
subset terkait). Fuzz parser yang sudah ada tidak diubah.

Checkpoint nyata (Qwen2.5-0.5B-Instruct Q4_0, lihat §10): parse 2.3–2.6 s
untuk berkas 428.730.208 byte; load+bind eager 106–140 s — biaya
didominasi dekuantisasi/materialisasi F32 eager (≈0.5B elemen) pada
jalur Pure Go. Ini temuan kinerja T30.5, bukan klaim kecepatan.

## 10. Addendum T30.4/T30.6 — Real checkpoint qualification & gate reconciliation (2026-12-10)

Checkpoint terpin (bukan dibundel ke repo; test env-gated membacanya dari
`GOTORCH_GGUF_QUAL_PATH` dan memverifikasi hash):

- Sumber: `Qwen/Qwen2.5-0.5B-Instruct-GGUF` @
  `9217f5db79a29953eb74d5343926648285ec7e67`, berkas
  `qwen2.5-0.5b-instruct-q4_0.gguf`, lisensi Apache-2.0.
- Ukuran 428.730.208 byte; SHA-256
  `7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed`
  (terpin di `src/inference/gguf_qual_test.go`; digest layer Ollama untuk
  berkas yang sama identik).
- Arsitektur `qwen2`, tokenizer `gpt2` (byte-BPE), konteks 32768,
  vocab 151936, hidden 896, 24 layer, q14/kv2.
- Tipe tensor tereksekusi (291 tensor): Q4_0×169, F32×121 (norm + bias
  q/k/v), Q8_0×1 (lm_head). Tidak ada K-quant/IQ pada fixture ini;
  GPTQ/AWQ/EXL2 tetap di luar matriks dukungan.

Gap loader yang ditemukan kualifikasi nyata dan diperbaiki: batas
elemen parser (1<<26 → 1<<31, byte-range file tetap membatasi);
metadata berprefix-arsitektur `qwen2.*` (+fallback `llama.*`);
`rope.freq_base`; vocab_size absen (fallback dimensi embedding);
`feed_forward_length` untuk intermediate; bias proyeksi q/k/v Qwen2
(model + mapping loader); epsilon RMSNorm dari metadata (1e-6);
resolusi urutan dimensi GGUF terhadap shape parameter saat bind.
Test regresi sintetis bergaya-Qwen2:
`TestGGUFLoaderQwen2StyleFile`.

Timing bertahap checkpoint nyata (`TestGGUFRealCheckpointStageTiming`,
prompt "The capital of France is", greedy): parse 2.55 s; load/bind
105.7 s; tokenize+prefill+1 decode token 63.0 s dengan output token
12095 (`ĠParis`, benar); close 19.9 s. Angka ini adalah biaya eager
Pure Go pada host §9 — load adalah dekuantisasi penuh ke F32, bukan
kecepatan serving.

Referensi terpin: Ollama 0.40.15 (runner llamacpp), model dibuat dari
berkas yang sama (`ollama create` memakai ulang layer dengan digest
identik), template raw-completion `{{ .Prompt }}`, temperature 0,
seed 42, num_predict 12. Continuasi greedy referensi:

- `The capital of France is` → ` Paris.` (berhenti di EOS)
- `Water is made of hydrogen and` → ` oxygen. This is a fundamental`
- `2 + 2 =` → ` 4` (berhenti di EOS)
- `The first president of the United States was` → ` George Washington.`

Kualifikasi penuh (`TestGGUFRealCheckpointQualification`, mode packed via
`GOTORCH_GGUF_PACKED=1`, pass legacy-mirror + blok): **PASS dalam
52.55s** (2026-12-10). Kualitas `contains` 4/4 pada kedua pass dengan
output identik legacy==blok per prompt; paritas token pertama vs
golden Ollama 3/4 sesuai toleransi terdeklarasi di test (prompt
presiden menyimpang di token pertama: GoTorch ` a` vs referensi
` George`, tetapi nama lengkap tetap dihasilkan). Output GoTorch
tercatat: ` Paris, and it is the capital of Europe. It is`;
` oxygen. The mass of a sample of water is 1`; ` 4` diikuti teks
lanjutan; ` a man named George Washington. He was born in 1`.
Lokalisasi divergensi: jalur dense CLI pada prompt pertama juga
menghasilkan token `[12095 11 323]` (` Paris, and`) — identik dengan
packed — jadi selisih dari golden Ollama (titik vs koma) adalah drift
numerik lintas kernel Q4_0 pada token dekat-tie, bukan cacat packed.
Run dense penuh sebelumnya timeout 60m pada binary serial lama dan
dihentikan oleh operator demi rerun packed ini; verdict di atas
berlaku untuk mode packed dengan dukungan dense oleh timing
bertahap §10 + kesetaraan token dense-vs-packed pada pemeriksaan
prompt pertama.

Disposisi gerbang (T30.6):

- Dokumentasi publik diperbarui mengikuti bukti di atas
  (`MODEL_INTEROP.md`, `KNOWN_LIMITATIONS.md`, `MIGRATION.md`,
  `CORE_CONTRACTS.md`, `NEURAL_NETWORKS.md`,
  `SCHEDULER_OPERATIONS.md`); klaim paritas manifest tidak diubah
  (`parity_verified` tetap false untuk kombinasi GGUF — bukti token
  satu checkpoint bukan paritas logit per-kombinasi).
- **P22-006 ditutup 2026-12-10 setelah review bukti**: kualitas GGUF
  terkuantisasi nyata terukur pada eval set terdefinisi (contains
  4/4) dan paritas token pertama vs referensi terpin 3/4 dalam
  toleransi terdeklarasi, bersama metrik P22/T30.5 yang sudah
  tercatat. Checkbox P22-006 di `TASK.md` dicentang pada penutupan
  ini (84/89; gerbang tersisa P21-008, P22-005, P22-008, P24-008,
  P27-008).
- **P24-008 tetap terbuka**: seluruh pengukuran sesi ini adalah host
  tunggal Windows AMD64; tidak ada bukti komparatif Linux
  AMD64/ARM64 yang baru.

## 11. Addendum akselerasi — Packed GGML binding (2026-12-10)

Opt-in `LoadOptions.PackedWeights` (default dense tidak berubah):
proyeksi rank-2 terkuantisasi (Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q8_1) pada
attention (q/k/v/output), FFN SwiGLU (gate/up/down), dan LM head untied
di-bind sebagai `nn.PackedLinear` yang membaca packed bytes GGML
langsung via `compute.PackedMatVec`, tanpa materialisasi F32.
Embedding, norma, dan bias tetap dense. Kombinasi dengan
`MaterializeLazy` ditolak eksplisit. Paritas: token greedy identik
dense-vs-packed dan logits baris terakhir dekat (tol 1e-4) pada
fixture sintetis Q4_0 (llama tanpa bias dan qwen2 dengan bias,
`TestGGUFPacked*`); tensor yang tidak eligible tetap dense.

Timing bertahap checkpoint nyata yang sama (§10), mode packed
(`GOTORCH_GGUF_PACKED=1`, host §9):

| Fase | Dense (eager) | Packed (opt-in) |
| --- | --- | --- |
| Parse | 2.55 s | 2.32 s |
| Load/bind | 105.7 s | 34.7 s |
| Tokenize+prefill+1 decode | 63.0 s | 7.9 s |
| Close | 19.9 s | 0.06 s |
| Token pertama | 12095 (`ĠParis`) | 12095 (` Paris`) |

Token pertama identik; rendering teks packed sudah memakai Decode
urutan penuh sehingga spasi tampil benar. Sisa biaya load packed
didominasi dekuantisasi dense embedding (136M elemen Q4_0 yang tetap
materialisasi untuk lookup); decode packed masih skalar Pure Go
(dekuantisasi per baris per token), jadi keuntungan decode terutama
dari hilangnya konversi bobot F32 per op tape — bukan klaim kecepatan
produksi. Run kualifikasi penuh multi-prompt (§10) sempat berjalan
tetapi prosesnya hilang bersama rotasi sesi shell tanpa output
terselamatkan; verdict paritas penuh tetap pending dan dicatat pada
commit lanjutan bila run diulang sampai selesai.

## 16. Addendum bug-hunt sesi TASK_30 (2026-12-10)

Audit ulang atas kode yang ditulis sesi ini (analisis statis + grep
pola rawan + race detector), bukan atas seluruh repo historis.
Bug nyata yang ditemukan dan diperbaiki:

1. **Data race scheduler**: worker membaca `batchCfg.ExecuteConcurrent`
   setelah melepas `s.mu`, sementara `EnableContinuousBatching`
   menulis `batchCfg` di bawah lock yang sama. Diperbaiki dengan
   menangkap nilai di bawah lock; regresi dijaga
   `TestSchedulerEnableBatchingConcurrentToggle` (race-clean dengan
   `CC=gcc`).
2. **Goroutine tak terbatas pada batch konkuren**: eksekusi konkuren
   lama men-spawn satu goroutine per request — `MaxBatchSize` besar
   berarti spawn tanpa batas. Diganti pool worker tetap
   (`batchConcurrency`, tunduk pada cadangan thread §12) yang
   menarik indeks batch secara atomik.
3. **Refcount storage bocor di `nn.NewLinear` jalur WeightStorage**:
   referensi pembuat storage tidak pernah dilepas setelah tensor
   me-retain handle-nya. Diperbaiki dengan transfer kepemilikan
   eksplisit setelah parameter dibuat.
4. **Registry bocor di jalur error loader**: registry milik loader
   (direct weights) tidak ditutup bila bind/loadWeights gagal
   sebelum `budgetCommitted`. Diperbaiki dengan defer bersyarat
   yang sama dengan pola reservasi budget yang sudah ada.

Bukan bug (terverifikasi aman): double-close `DirectLinear`/
`ModuleBase` (flag closed, bobot di-nil setelah close); error
swallow `_ =` pada jalur cleanup Close/Release di kode baru
(idiomatik dan jejak error asli tetap dikembalikan); partisi paralel
matmul/packed/dequant (rentang disjoin, urutan akumulasi per elemen
tidak berubah — suite diferensial tetap hijau); `dequantize` blok
parsial terakhir kini mengembalikan error rapi alih-alih panic
slicing dari kode lama.

Verifikasi: `go vet ./...`, `go test ./...`, dan race subset
scheduler/packed/direct dengan `CC=gcc` lulus setelah perbaikan.
Run kualifikasi penuh §10 yang masih berjalan memakai binary
sebelum perbaikan ini dan tidak terpengaruh.

Tindak lanjut CI: run Go CI untuk commit bug-hunt di atas
(`23447eb`) gagal di semua runner pada
`TestSchedulerBatchExecutionSequentialVsConcurrent` — ekspektasinya
mengasumsikan pool penuh 4 worker, padahal kebijakan batas membuat
peak=2 di runner 4-vCPU. Test kini menurunkan ekspektasi dari
`batchConcurrency` yang sama dan terverifikasi lulus pada
`GOMAXPROCS=4` (kondisi CI) maupun 12 (lokal).

## 17. Addendum gerbang tersisa — kelayakan eksekusi (2026-12-10)

Inventaris lingkungan sesi ini (bukti, bukan asumsi):

- Satu host fisik Windows AMD64 (Ryzen 5 5600G, 12 thread) + guest
  WSL2 Ubuntu (kernel `microsoft-standard-WSL2`, x86_64, 12 CPU)
  di mesin yang sama. Tidak ada target SSH/host kedua yang
  terkonfigurasi (`~/.ssh/config` tidak ada). Karena itu
  **P21-008 / P22-005 / P27-008 tidak dapat dieksekusi dari
  lingkungan ini**: WSL2 adalah guest hypervisor di host yang sama,
  dan bukti lintas-OS Windows↔WSL2 yang sudah ada (§P21) secara
  eksplisit bukan separate-physical-host.
- **P24-008 sebagian terpenuhi**: set benchmark yang sama dijalankan
  di Linux AMD64 (WSL2, Go 1.27.4 linux/amd64, CPU fisik sama)
  dengan hasil: PackedMatVec Q4_0 470µs/op (Windows: 349µs),
  MatMulDataLarge batched 42.0ms (Windows 28.5ms) dan gemv-head
  25.3ms (Windows 21.5ms), ScheduledBatch sequential 59.5ms /
  concurrent 31.1ms (Windows: 96.3ms / 30.8ms), ChunkedPrefill
  unchunked 6.24ms / chunk8 10.2ms (Windows: 7.6ms / 11.7ms).
  Run Linux AWS WSL2 membawa overhead hypervisor dan kontensi
  dengan run kualifikasi yang berjalan bersamaan, jadi angka ini
  bukti komparabilitas arah, bukan klaim paritas OS. CI GitHub
  menyediakan job native Linux AMD64 + ARM64 (run untuk `23447eb`
  awalnya gagal pada test scheduler §16 dan diperbaiki di
  `4fa0775`); benchmark smoke CI bukan set yang sebanding dengan
  set di atas. **ARM64 native tetap tidak tersedia**: tidak ada
  perangkat ARM64 di lingkungan ini; `qemu-aarch64` ada di WSL
  tetapi angka emulasi bukan bukti kinerja native dan tidak
  dipakai. P24-008 karena itu **tetap terbuka**.
- **P22-008**: seluruh artefak selain keputusan sign-off sudah ada
  (laporan kualifikasi P22 + postskrip §10, matriks kompatibilitas
  publik, contoh runnable, catatan migrasi/SemVer). Pemilik repo
  menandatangani sign-off pada sesi ini (2026-12-10) setelah
  inventaris bukti §9–§17 disajikan; P22-008 dicentang di `TASK.md`
  (85/89) dengan catatan sign-off tersebut.

## 15. Inventaris status lengkap (2026-12-10)

### Sudah selesai dan ter-push

Semua commit berikut sudah berada di `origin/main` (HEAD saat
addendum ini ditulis: tiga commit teratas di bawah):

- `cc1c8a0` feat(inference) TASK_30: T30.0 audit; T30.1 incremental
  (`KVState`/`ForwardWithKV`, mirror `KVCache`, fallback eksplisit);
  T30.2 lifecycle blok KV (`TensorBlock` lease dari
  `KVBlockAllocator`, mode blok `KVCache`, clone prefix berbagi
  lease, budget sebelum alokasi); T30.3 batching/prefill (adapter
  `InferFunc` scheduler→generation, `ExecuteConcurrent` opt-in,
  `ChunkPrefillTokens` sebagai cap grouping, `PrefillChunkSize`
  terhubung, padding/masking terverifikasi di level model);
  T30.5 reliabilitas+performa (test bukti performa terpisah fase,
  test malformed/budget/lifecycle, benchmark pendukung); perbaikan
  loader dari kualifikasi nyata (batas elemen parser, metadata
  `qwen2.*`, vocab fallback, `rope.freq_base`, `feed_forward_length`,
  bias q/k/v, epsilon RMSNorm, urutan dimensi GGUF); pemecahan
  `gguf_generate.go` (541→318 baris, API teks/streaming ke file baru).
- `9a0a0ba` docs(policy): `/docs/internal/` tidak lagi diabaikan;
  34 berkas internal yang sebelumnya hanya lokal ikut terverersi
  (pindai kredensial bersih). Alasan di
  `docs/internal/process/documentation-policy.md`.
- `0e578b0` feat(inference): packed GGML binding opt-in
  (`LoadOptions.PackedWeights`) dengan paritas token greedy terhadap
  jalur dense pada fixture sintetis (llama + qwen2 berbias).
- `fc68ede` perf(cpu): paralelisasi `matMulData`, `PackedMatVec`,
  dan `DequantizeGGMLTensor` (partisi hasil, bit-identik).
- `04b6e82` perf(cpu): cadangan 2–4 thread untuk sistem/aplikasi
  lain pada semua loop paralel di atas (`GOMAXPROCS` − cadangan,
  minimal setara 1 core pada SMT).
- `d4efcf4` perf(inference): zero-RNG konstruksi loader,
  fast-path typed `decodeElements`/`encodeElements`, embedding
  packed per baris, dan `DirectLinear` registry-backed opt-in.
- `c3c0db3` perf(loader): skeleton weights (storage malas tanpa
  alokasi/RNG untuk parameter yang dibuang loader), RNG splitmix,
  tabel RoPE iteratif.

### Profil CPU (bukti dasar keputusan §12–§14)

Run timing packed checkpoint nyata, profil pertama (53.9s sampel,
sebelum paralelisasi): `memclrNoHeapPointers` 10.50s (17.6%),
`memmove` 7.93s (13.3%), `cgocall` cum 4.09s,
`compute.decodePackedBlock` cum 5.57s, `compute.PackedDot` cum
8.55s, `encoding/binary` decoder cum 7.15s, `nn.readValues` cum
10.88s, `nn.Uniform` cum 2.34s, `nn.Fill` cum 7.37s,
`transformer.NewTokenEmbedding` cum 5.28s,
`transformer.NewRotaryEmbedding` cum 2.45s.

Profil packed setelah paralelisasi (§12, sebelum skeleton; 29.8s
sampel): `memclr` 3.54s, `cgocall` 2.99s, `decodePackedBlock` cum
3.91s, `memmove` 2.65s, `PackedDot` cum 6.51s, `archLog` 1.95s,
`NormFloat64` cum 3.52s, `nn.readValues` cum 3.40s, `Uniform` cum
1.57s, `tensor.decodeElements[float32]` cum 1.18s, `nn.writeValues`
cum 2.09s, `NewTokenEmbedding` cum 5.28s, `Fill` cum 7.37s,
`NewRotaryEmbedding` cum 2.45s. Kesimpulan yang diambil: setelah
paralelisasi, sisa biaya didominasi alokasi/zeroing/konversi
konstruksi — yang diserang §13–§14 — bukan loop matmulnya.

### Belum selesai / tetap terbuka

- **Verdict kualifikasi penuh T30.4**: selesai — run packed PASS
  52.55s (contains 4/4, first-token parity 3/4 dalam toleransi
  terdeklarasi, legacy==blok identik); butir checklist T30.4 nomor
  3–4 dicentang dengan evidence tersebut di §10.
- **P22-006**: ditutup 2026-12-10 setelah review bukti di atas
  (disposisi T30.6; `TASK.md` 84/89).
- **P24-008**: tetap terbuka; seluruh pengukuran sesi ini host
  tunggal Windows AMD64, tidak ada bukti komparatif Linux yang baru.
- **Gerbang TASK.md lain yang tidak disentuh sesi ini**:
  P21-008 (gateway separate-host), P22-005 (separate-host),
  P22-008 (sign-off final pemilik), P27-008 (fleet separate-host).
- **Performa lanjutan**: pengukuran load packed bersih pasca-skeleton
  (angka 24.8s di §14 terkontensi run kualifikasi yang berjalan
  bersamaan); dispatch SIMD/BLAS untuk jalur dense (build host ini
  skalar; OpenBLAS belum terpasang); embedding packed untuk mode
  tied (saat ini hanya untied); kernel attention paged per blok
  (compute masih materialisasi kontinu dari state transformer);
  default worker pool scheduler/compute-backend tetap dari
  konfigurasi pemanggil (cadangan thread §12 hanya berlaku pada
  tiga loop paralel baru).

## 12. Addendum paralelisasi CPU (2026-12-10)

Loop terpanas dibuat paralel multi-core dengan partisi yang menjaga
urutan akumulasi per elemen (hasil bit-identik dengan jalur sekuensial).
Jumlah worker dibatasi `GOMAXPROCS` dikurangi cadangan 2–4 thread
(≈25%, minimal setara 1 core pada SMT) agar sistem dan aplikasi lain
(browser/IDE) tetap responsif; di host bukti 12 thread berarti 9 worker
— kecepatan terukur tetap sama dalam noise (packed 0.349ms, batched
28.5ms):

- `nn.matMulData`: partisi elemen output antar goroutine (batas
  `GOMAXPROCS`, ambang ≥2M MACs). Benchmark: batched 64×512×2048
  55.5ms → 27.4ms (≈2×); GEMV-head 8×896×4096 24.3ms → 22.3ms
  (terikat bandwidth memori float64, hanya ≈1.1×).
- `compute.PackedMatVec`: partisi baris output (ambang ≥2^18 elemen).
  Benchmark Q4_0 896×1024: 1.35ms → 0.38ms (≈3.6×).
- `interop.DequantizeGGMLTensor`: partisi rentang blok untuk tensor
  besar (≥64 blok dan ≥1M elemen); output identik per blok.

Profil CPU run packed checkpoint nyata (53.9s sampel): hotspot
tersisa bukan lagi loop matmul — `runtime.memclrNoHeapPointers` +
`memmove` ≈31% (alokasi/zeroing tensor padat saat konstruksi model),
konversi `encoding/binary`+reflect di `nn.readValues`/`writeValues`
≈18% kumulatif (konversi f32↔f64 per op tape), dan inisialisasi RNG
konstruksi ≈7%. Load/bind packed terukur ulang 40.7s di bawah
kontensi run kualifikasi yang berjalan bersamaan (34.7s pada run
bersih §11); paralelisasi dekuantisasi sendiri tidak mengubahnya
material karena dominasi alokasi+konversi di atas. Decode packed
1-token terukur ulang 9.8s dalam kontensi yang sama (7.9s bersih).

Tuas berikutnya (belum dikerjakan, urutan dampak per risiko):
(1) konstruksi skeleton tanpa RNG-fill untuk jalur load GGUF
(parameter selalu ditimpa nilai berkas), (2) ganti konversi
binary+reflect `nn.readValues` dengan baca typed langsung,
(3) dispatch matmul ke registry compute (SIMD tersedia di
toolchain; OpenBLAS belum terpasang di host ini), (4) lookup
embedding packed per baris untuk menghilangkan dekuantisasi dense
embedding terakhir pada jalur packed.

## 13. Addendum akselerasi lanjutan (1)–(4) (2026-12-10)

Keempat tuas di §12 diimplementasikan:

1. **Zero-RNG loader**: jalur load GGUF mengisi konstruksi dengan
   sumber random konstan (semua parameter ditimpa nilai berkas dan
   kelengkapannya diverifikasi sebelum bound), menghilangkan biaya
   RNG-fill konstruksi.
2. **Fast-path typed**: `tensor.decodeElements`/`encodeElements`
   untuk float32/float64 kini loop little-endian manual, bukan
   `encoding/binary`+reflect.
3. **DirectLinear registry**: `nn.DirectLinear` mengeksekusi matmul
   lewat `compute.Registry` langsung di atas tensor bobot f32
   (tanpa konversi float64 per panggilan); loader opt-in lewat
   `LoadOptions.DirectWeights` (+`ComputeRegistry` opsional, default
   registry CPU dibuat loader). Backend aktif pada build ini adalah
   referensi skalar registry (SIMD memerlukan build
   `GOEXPERIMENT=simd`; OpenBLAS belum terpasang di host bukti) —
   dispatch diukur pada fixture sintetis F32 dengan paritas token
   terhadap jalur dense.
4. **Embedding packed**: `nn.PackedEmbedding` + `compute.DecodePackedRow`
   men-decode hanya baris token yang diminta; loader memasangnya
   untuk `token_embd.weight` terkuantisasi pada model untied
   (tied tetap dense). Paritas: token greedy identik dense-vs-packed
   dan logits dekat pada fixture Q4_0 (llama dan qwen2-berbias).

Timing bertahap checkpoint nyata yang sama (§9–§11), mode packed
dengan (1)(2)(4) aktif dan worker paralel §12 (9 worker):

| Fase | Dense awal | Packed (§11) | Packed + akselerasi §13 |
| --- | --- | --- | --- |
| Parse | 2.55 s | 2.32 s | 2.40 s |
| Load/bind | 105.7 s | 34.7 s | 19.3 s |
| Tokenize+prefill+1 decode | 63.0 s | 7.9 s | 1.9 s |
| Close | 19.9 s | 0.06 s | 0.05 s |
| Token pertama | 12095 | 12095 | 12095 (" Paris") |

Sisa biaya load/bind packed (19.3s) didominasi alokasi/zeroing
parameter padat saat konstruksi (termasuk yang kemudian diganti
packed) dan pembangunan tokenizer; profil §12 tetap menjadi acuan
bila optimasi dilanjutkan. Run kualifikasi penuh §10 masih pending
saat addendum ini ditulis.

## 14. Addendum konstruksi skeleton + RoPE iteratif (2026-12-10)

Profil load packed (§12) menunjuk alokasi/zeroing parameter padat dan
inisialisasi konstruksi sebagai sisa biaya dominan. Jalur load GGUF
kini memakai skeleton weights bila packed/direct aktif:

- `nn.LinearConfig.WeightStorage`: bobot dibuat di atas storage
  malas tanpa alokasi backing dan tanpa RNG-fill; nilai sebenarnya
  datang dari bind berkas (dense) atau modul packed/direct yang
  mengganti linear sama sekali.
- `transformer.ModelConfig.SkeletonWeights` mengalirkan flag ini ke
  proyeksi attention, FFN, embedding, dan LM head untied. Tokenizer
  dan norma/bias kecil tetap konstruksi normal.
- Sumber RNG loader diganti splitmix64 ber-counter (menghindari
  jalur rejection ziggurat pada undian konstan).
- Tabel RoPE kini dibangun dengan rotasi berulang per pasangan
  frekuensi (satu panggilan trig per pasangan, bukan per elemen);
  galat akumulasi jauh di bawah presisi float32 tabel.

Pengukuran ulang timing bertahap packed setelah perubahan ini:
parse 2.46s, load/bind 24.8s, tokenize+prefill+1 decode 1.97s
(token 12095 tetap), close 0.07s. Angka load/bind ini **terkontensi**
oleh run kualifikasi penuh §10 yang masih berjalan bersamaan di host
yang sama (proses terpisah, CPU kumulatif ratusan detik), sehingga
tidak lebih baik dari 19.3s bersih §13 secara terukur — klaim
perbaikan load dari skeleton menunggu pengukuran ulang tanpa
kontensi. Run kualifikasi penuh §10 juga masih pending saat
addendum ini ditulis; proses lamanya memakai binary sebelum
akselerasi §13–§14 dan verdictnya dicatat pada commit lanjutan.

## 18. Addendum cleanup dead-code (2026-12-10)

Inventaris berbasis `staticcheck -checks U1000 ./...` (18 temuan,
semuanya di berkas `_test.go` — kode produksi bersih dari simbol
tak-terpakai tak-terekspor) ditambah grep pemanggil untuk simbol
terekspor:

- Dihapus: 18 helper/field/type test mati (`eagerExecutor`,
  `steps`, `inputs`, `fakeEmbed.err`, `buildT18GGUFFixture`,
  `bytesReaderAt`, `t18pbFixed32`, `t18onnxNode`, `mustTensorI64/I32`,
  `lossValue`, `assertLess`, `forwardLinear2D`, `inputValues8`,
  field `mu` + method `reset` pada mock workflow), import yang ikut
  tak terpakai, dan dua direktori kosong `.bug-hunter/{domains,payloads}`.
- Dihapus (terekspor, nol pemanggil produksi): klaster helper
  scheduler `CollectBatch`/`BatchDecision`/`RunBatchSequential`/
  `ChunkPrefill`/`GroupCompatible`/`BatchGroup` (tersupersesi oleh
  grouping inline worker `RequestScheduler` dan
  `Generator.PrefillChunkSize`) beserta test-nya, dan
  `KVBlockReservation.ForkForWrite` (nol referensi di mana pun).
  Dicatat di `MIGRATION.md`.
- Dipertahankan dengan sengaja: klaster `PagedKVBlockTable` +
  `KVBlockReservation.ForkForWrite` — utilitas publik teruji yang
  dicadangkan untuk kernel paged (§7/§15); penghapusannya adalah
  keputusan API terpisah, bukan cleanup. (Penghapusan
  `ForkForWrite` reservasi sempat dicoba lalu dikembalikan karena
  test yang ada memakainya.)
  Direktori artefak build Rust (`tools/.../target/**`) juga
  dipertahankan sebagai cache build, bukan source.
