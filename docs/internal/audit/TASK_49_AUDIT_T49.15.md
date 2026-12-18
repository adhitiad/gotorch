# TASK_49 T49.15 — Cross-Framework Capability Matrix and Gap Prioritization (Audit & Matrix)

> **Status:** In Progress — matriks internal snapshot selesai (read-only, docs-only); belum ada perubahan kode dan belum ada klaim publik. T49.15 adalah P1 dan berjalan sebagai riset/dokumentasi paralel.
> **Prioritas:** P1
> **Tanggal snapshot:** 2026-12-18 (refresh pertama; snapshot awal 2026-12-17 dipertahankan sebagai riwayat)
> **Aturan keras:** bukti ber-sumber + ter-pin; bukan perbandingan nama fitur; tanpa ranking agregat/paritas menyeluruh; data performa tetap di T49.14/TASK_12 dan hanya ditautkan.

## 1. Pin snapshot dan kelas bukti

| Item | Pin / snapshot | Sumber |
|---|---|---|
| GoTorch | `main` @ `061f863` (refresh 2026-12-18; snapshot awal `565e17b`), Go 1.27.4 windows/amd64, `GOAMD64=v1`, `CGO_ENABLED=0` | repo ini |
| Host pengukuran | Windows 10.0.28000, Ryzen 5 5600G (12 logical), RAM 15.3 GB — **CPU only** | T49.14 / T48.5 |
| PyTorch | 2.15.0+cpu, Python 3.14.5 | `tools/pytorch-benchmark/requirements.txt`; docs `docs.pytorch.org/docs/2.15` |
| Candle | 0.11.1 (`candle-core`) | `tools/candle-benchmark/Cargo.toml`; README repo `huggingface/candle` (main, Δ) |
| Burn | 0.19.0 feature `ndarray` (burn-tensor 0.19.1) | `tools/burn-benchmark/Cargo.toml`; docs snapshot menampilkan **0.22.0** (Δ) |
| TensorFlow | 2.22.0, Python 3.14.5 | `tools/tensorflow-benchmark/requirements.txt`; `tensorflow.org` guide (current) |

Kelas bukti: **`src`** = source/test repo (dibaca sesi ini) · **`docs`** = dokumentasi/ release note resmi (documentation-only, bukan verifikasi eksekusi) · **`harness`** = artefak terukur TASK_12/T49.14 · **`Δ`** = snapshot dokumen berbeda versi dari pin — klaim di pin lama ditandai **not verified** · **`inferred`/`unverified`** = tidak diklaim.

Catatan drift: dokumentasi resmi yang diambil 2026-12-17 menampilkan PyTorch 2.15 (cocok pin), TensorFlow guide aktif, sedangkan Burn `docs.rs`/`burn.dev` 0.22.0 dan README Candle `main` (pasca-0.11.1). Klaim Candle/Burn di bawah label `docsΔ` hanya evidence dokumentasi dan **tidak dipromosikan** menjadi verified di pin.

## 2. Label kematangan (7 label, konsisten)

| Label | Arti (kematangan bukti, bukan kualitas) |
|---|---|
| production-supported | Didukung resmi + dipakai luas; untuk GoTorch tidak ada domain yang memenuhi ambang ini |
| supported with bounded scope | Didukung untuk subset terdeklarasi dengan tes/bukti terukur |
| experimental/beta | Implementasi ada, opt-in, subset terbatas, belum qualified penuh di semua platform |
| adapter or external-runtime dependent | Bergantung runtime/tool eksternal (binding, Python converter, pustaka BLAS) |
| reference/mock/contract only | Kontrak/implementasi referensi; tidak eksekusi nyata (mis. physical accelerator) |
| unsupported | Ditolak eksplisit / tidak ada jalur |
| not verified | Tidak ada bukti yang dire-verifikasi (mis. klaim di pin yang docs-nya lebih baru) |

Label menggambarkan kematangan bukti, bukan ranking kualitas. Tidak ada skor/peringkat agregat.

## 3. Matriks per domain (11 domain, semantik ekuivalen)

### D1 — Tensor/autograd
| Framework | Batas semantik & dukungan | Bukti | Kematangan |
|---|---|---|---|
| GoTorch | f32/f64 compute+autograd reverse-mode eager tape; f16/bf16 storage + reference compute tanpa autograd; int/bool storage/cast; tanpa forward-mode; grad tape akumulasi sampai close | `src` autograd/tensor, `TASK_4_DTYPE_MATRIX.md`, KNOWN_LIMITATIONS:19,65 | supported with bounded scope |
| PyTorch 2.15 | dtype luas (bool/int/f16/bf16/f32/f64/complex/fp8), reverse-mode autograd + `torch.func` forward-mode/transform, `torch.amp` | docs 2.15 (autograd, torch.func, amp) | production-supported (docs) |
| Candle 0.11.1 | `Tensor` + `Var`/backward untuk training; dtypes f32/f16/bf16/f64 + integer | docsΔ README (main) | supported with bounded scope (docsΔ) |
| Burn 0.19.0 | rank-typed tensor + autodiff backend decorator; optim/train; ndarray CPU backend | docsΔ 0.22; `harness` CPU W1 0.19 | supported with bounded scope (pin 0.19 sebagian not verified) |
| TensorFlow 2.22 | eager `tf.Tensor` + `GradientTape`; float16/bf16/f32/f64 + integer; Keras layers | docs guide | production-supported (docs) |
| Gap | breadth dtype & forward-mode/transform GoTorch lebih sempit; **D1 tidak diprioritaskan meluas** (maintain bounded) |

### D2 — CPU kernels dan scheduling
| Framework | Batas semantik & dukungan | Bukti | Kematangan |
|---|---|---|---|
| GoTorch | registry dispatch + Pure Go reference (semua op inti); SIMD opt-in `GOEXPERIMENT=simd` (add/sub/mul/relu/sum/matmul transposed-B ber-gate; sejak refresh: strided elementwise/reduction, fused elemenwise, batched/strided/bias matmul, conv2d subset), dengan diagnostics dispatch terinspeksi (`SupportsReason`, `FallbackReason`, `SelectionReason`) dan ambang matmul berbasis pengukuran; half/int8 SIMD diukur lalu ditolak; OpenBLAS hanya `-tags=gotorch_blas`; worker paralel per-op/plan dengan elemenwise serial (terukur); mode iteration-level opt-in di `RequestScheduler` | `src` compute (`TASK_49_AUDIT_T49.0_MATRIX.md`, audit T49.1–T49.6, T49.10); tes SIMD differential | supported with bounded scope (reference); SIMD experimental/beta; OpenBLAS adapter/external-runtime dependent |
| PyTorch 2.15 | ATen CPU kernels + vendor BLAS/oneDNN + threading OpenMP/TBB; threading API terdokumentasi | docs 2.15 (`torch.cpu`, CPU threading); `harness` T49.14 | production-supported (docs) |
| Candle 0.11.1 | CPU backend opsional MKL (x86)/Accelerate (macOS); release opt-level 3; rayon threads | docsΔ README; `harness` W1 CPU 1T/12T | supported with bounded scope (docsΔ/harness) |
| Burn 0.19.0 | backend `ndarray` (deprecated di 0.22) / CubeCL CPU / Flex; fitur `simd`, `rayon`, `autotune`, `x86-v4` | docsΔ 0.22; `harness` W1 CPU 0.19 | supported with bounded scope (pin 0.19: hanya W1 harness, sisanya not verified) |
| TensorFlow 2.22 | oneDNN CPU kernels, intra/inter-op thread control, XLA CPU opsional | docs; `harness` W1/W2 T37.2 (oneDNN aktif) | production-supported (docs) |
| Gap | performa kernel GoTorch tertinggal pada workload terukur (T49.14) → **G1** (strengthen/optimize) | | |

### D3 — GPU/accelerator execution
| Framework | Batas semantik & dukungan | Bukti | Kematangan |
|---|---|---|---|
| GoTorch | `gpu`/`tpu`/`npu` adapter opsional + kernel referensi skalar di host buffer; **tidak ada eksekusi kernel di hardware fisik** | `src`; KNOWN_LIMITATIONS:14-15; ACCELERATOR_EVIDENCE.md | reference/mock/contract only; eksekusi fisik **unsupported** |
| PyTorch 2.15 | backend CUDA/ROCm/MPS/XPU/MTIA; `torch.cuda`, `torch.accelerator` | docs 2.15 index | production-supported (docs) |
| Candle 0.11.1 | CUDA (+cudnn opsional, flash-attn v2), Metal, WASM; multi-GPU NCCL | docsΔ README | supported with bounded scope (tidak diuji di host ini) |
| Burn 0.19.0 | backend CUDA/ROCm/wgpu (Metal/Vulkan/WebGPU); Flex CPU | docsΔ 0.22 | supported with bounded scope (docsΔ, not verified di pin) |
| TensorFlow 2.22 | GPU + TPU via `tf.distribute` (TPUStrategy) | docs guide | production-supported (docs) |
| Gap | tidak sebanding (GoTorch tanpa eksekusi fisik) → **G6** eksplisit out of scope TASK_49 | | |

### D4 — Compiler/graph execution
| Framework | Batas semantik & dukungan | Bukti | Kematangan |
|---|---|---|---|
| GoTorch | IR bertipe + pipeline 6 pass (shape propagation, constant fold, CSE, DCE, layout, fusion), lowering/`ExecutionPlan`/cache/memory plan dengan cache default berbatas dan diagnostics `SelectionReason`/`SpecializationKey`; kumpulan pass per preset terpin (default 6 / analysis-only 1 / no-fusion 5 / reference 0); `nncompile` decoder statik fungsional tetapi masih lebih lambat dari eager (C3 **Partial**; angka di audit T49.12, bukan di matriks ini); ONNX closed-registry subset; dynamic shape ditolak dan didokumentasikan publik | `src` compiler; audit T49.12/T49.13; KNOWN_LIMITATIONS:29; COMPILER.md; GRAPH_COMPATIBILITY.md | experimental/beta |
| PyTorch 2.15 | `torch.compile` (Dynamo/Inductor), `torch.export`, TorchScript; di host tercatat compile **gagal** untuk sebagian besar W1 (MSVC absen) | docs 2.15; `harness` T37.2 | production-supported (docs); kegagalan host dicatat per-workload |
| Candle 0.11.1 | tidak ditemukan compiler graf/optimizer umum di README; eksekusi tensor eager | docsΔ README | not verified (tidak ada klaim compiler) |
| Burn 0.19.0 | fitur `fusion`, `autotune`, `capture` (non-executing graph) | docsΔ 0.22 | supported with bounded scope (docsΔ; pin 0.19 not verified) |
| TensorFlow 2.22 | `tf.function` graph + XLA; mode graph diukur sebagai strata terpisah | docs; `harness` T37.2 W1/W2 | production-supported (docs) |
| Gap | manfaat ujung-ke-ujung compiler GoTorch belum terbukti → **G5** | | |

### D5 — Model architecture dan LLM runtime
| Framework | Batas semantik & dukungan | Bukti | Kematangan |
|---|---|---|---|
| GoTorch | subset decoder-only `llama`/`mistral`/`qwen2` (builder Safetensors + `GGUFModelLoader`, incremental KV, packed opt-in); kualifikasi env-gated SmolLM2-135M + Qwen2.5-0.5B Q4_0; `bert`/`gpt2` planned; encoder/decoder dibangun tapi tanpa kualitas pretrained | `src` interop/transformer/inference; MODEL_INTEROP.md model support matrix; KNOWN_LIMITATIONS:25 | experimental/beta |
| PyTorch 2.15 | core: `torch.nn` layers/blocks; **tanpa** model zoo/loader pretrained di core — HF `transformers` adalah runtime eksternal | docs 2.15 index | production-supported (core ops); model loading = adapter/external-runtime dependent |
| Candle 0.11.1 | `candle-transformers` + banyak contoh arsitektur (llama/mistral/gemma/qwen/phi/bert/…); loader safetensors/npz/ggml/pytorch files | docsΔ README | supported with bounded scope (docsΔ) |
| Burn 0.19.0 | modul NN + training; model via kode user/ekosistem; format store burnpack/SafeTensors/PyTorch | docsΔ 0.22 | supported with bounded scope (docsΔ) |
| TensorFlow 2.22 | Keras layers/Transformer + ekosistem TF Hub/Model Garden | docs | production-supported (docs) |
| Gap | cakupan arsitektur lebih sempit adalah batas yang dinyatakan → **G4** maintain bounded subset (bukan mengejar semua arsitektur) | | |

### D6 — Attention/KV cache dan batching
| Framework | Batas semantik & dukungan | Bukti | Kematangan |
|---|---|---|---|
| GoTorch | causal mask, GQA/MQA head config, incremental `KVState`+`generation.KVCache`, `KVBlockAllocator` terbatas `MaxBlocks` (block mirrored, lease; **metadata/penyimpanan saja**), prefix cache key, chunked prefill, scheduler admission/fairness + concurrent streams; **tanpa kernel paged-attention** (tidak diklaim dari block allocator); mode iteration-level opt-in ada di `RequestScheduler` (`EnableIterationSteps`, slice 1–2 B1; wiring generation penuh belum); cakupan KV teruji untuk GQA/MHA, panjang sekuens variabel, pertumbuhan cache, sesi konkuren (race detector di Linux CI); cancellation `ForwardWithKV` **tidak berlaku** (tanpa `context.Context`), state transaksional pada error | `src` transformer/generation/inference; audit T49.9/T49.10; MODEL_INTEROP.md | experimental/beta |
| PyTorch 2.15 | `scaled_dot_product_attention` (backend FlashAttention/mem-efficient), `nn.MultiheadAttention`; batching = dimensi tensor; continuous batching ada di ekosistem serving eksternal (bukan core) | docs 2.15 | production-supported (core ops; docs) |
| Candle 0.11.1 | `candle-flash-attn` v2 (CUDA), KV cache di contoh LLM; continuous batching via ekosistem komunitas (`candle-vllm`, eksternal) | docsΔ README | supported with bounded scope (docsΔ) |
| Burn 0.19.0 | operasi tensor/attention generik; tidak ada klaim paged-attention/serving batching di dokumen | docsΔ 0.22 | not verified untuk perbandingan attention/serving |
| TensorFlow 2.22 | Keras attention/SDPA pada graph; batching via `tf.data` + graph; serving di TF Serving (terpisah) | docs | production-supported (docs; komponen terpisah) |
| Gap | efisiensi KV (concat/copy O(n²) decode), belum ada paged-attention, batching iterasi → **G3** (profile-first; paged kernel ditunda sampai bukti) | | |

### D7 — Quantization
| Framework | Batas semantik & dukungan | Bukti | Kematangan |
|---|---|---|---|
| GoTorch | native weight-only int8/int4/nf4/fp4 + fused dequant+matmul (Pure Go; dot SIMD int8 diukur lalu **ditolak**); GGUF packed Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q8_1 + Q6_K; `QuantizedMatMul` memakai reformulasi integer eksak; GPTQ/AWQ/EXL2 = dequantize→dense F32 (fallback eksplisit) **dan** kernel packed GEMV inference-only (bukan `nn.Parameter`/autograd) dengan parity vs dequantized, penolakan varian eksplisit (bits/packing/layout di luar subset), per panggilan lebih lambat dari dense tetapi memori lebih kecil (angka di audit T49.8; belum di-wire ke assembly) | `src` quantization/interop; MODEL_INTEROP.md; audit T49.8 | experimental/beta (GGUF packed & native); GPTQ/AWQ/EXL2 packed GEMV + fallback dequant eksplisit |
| PyTorch 2.15 | `torch.quantization` + ekosistem `torchao` (library terpisah) | docs 2.15 quantization | production-supported (docs; komponen terpisah) |
| Candle 0.11.1 | dukungan tipe kuantisasi llama.cpp (GGUF) dengan contoh quantized LLaMA/Qwen | docsΔ README | supported with bounded scope (docsΔ) |
| Burn 0.19.0 | PTQ weight+activation 8/4/2-bit, FP8/FP4 pada backend yang mendukung; QAT belum | docsΔ 0.22 | supported with bounded scope (docsΔ; pin 0.19 not verified) |
| TensorFlow 2.22 | kuantisasi via TFLite/LiteRT tooling (terpisah dari runtime Python) | docs ekosistem | adapter/external-runtime dependent (docs) |
| Gap | kernel packed GPTQ/AWQ/EXL2 belum ada → **G2** implement now (subset terdeklarasi); GGUF packed → **maintain bounded subset** | | |

### D8 — Training/PEFT
| Framework | Batas semantik & dukungan | Bukti | Kematangan |
|---|---|---|---|
| GoTorch | optimizer SGD/Adam/AdamW, resep training, SFT loaded-model native (f32 eager, llama-family), LoRA inject/train/state file, DPO trainer/CLI, prototipe IA3/prompt/prefix; **tanpa QLoRA/NF4 training**, tanpa compiled backward, restore hanya di optimizer-step boundary | `src` training/peft; MODEL_INTEROP.md; KNOWN_LIMITATIONS:30-31 | experimental/beta |
| PyTorch 2.15 | autograd + `torch.optim` + distributed; PEFT LoRA/QLoRA via ekosistem HF PEFT/TRL (bukan core PyTorch) | docs 2.15 | production-supported (docs); PEFT adapter/external-runtime dependent |
| Candle 0.11.1 | training didukung; optimizer di `candle-nn`; LoRA via komunitas `candle-lora` | docsΔ README | supported with bounded scope (docsΔ) |
| Burn 0.19.0 | `train` feature: Learner, metrics, checkpoint, optim, lr scheduler; `rl` | docsΔ 0.22 | supported with bounded scope (docsΔ) |
| TensorFlow 2.22 | Keras `Model.fit`, optimizer/loss/metrics/callbacks, TensorBoard | docs | production-supported (docs) |
| Gap | paritas PEFT luas out of scope; subset SFT/LoRA → **G7** strengthen existing subset; QLoRA ditunda | | |

### D9 — Data/tokenizer/checkpoint interoperability
| Framework | Batas semantik & dukungan | Bukti | Kematangan |
|---|---|---|---|
| GoTorch | data loader; tokenizer BPE, byte-BPE, WordPiece, Unigram (uniform prior, tanpa loader `.model` SentencePiece), byte; chat template; 7 adapter artefak (safetensors, GGUF, native, ONNX, NPY, NPZ, raw-manifest) semua experimental; matriks L0–L7 max L4; migrasi checkpoint via converter Python eksternal (PyTorch/TF/JAX/MLX) → SafeTensors; `.pt`/`.pkl` ditolak di core | `src` interop/data/tokenizer; MODEL_INTEROP.md; ADR-0021; `TASK_43_CONFORMANCE` | experimental/beta (adapter/tokenizer); converter = adapter/external-runtime dependent |
| PyTorch 2.15 | `torch.utils.data` DataLoader; serialisasi `torch.save` (pickle) atau safetensors eksternal; tokenizer di ekosistem (HF tokenizers) | docs 2.15 | production-supported (data); tokenizer/format eksternal |
| Candle 0.11.1 | loader safetensors/npz/ggml/pytorch files; tokenizer crate HF di contoh | docsΔ README | supported with bounded scope (docsΔ) |
| Burn 0.19.0 | `burn::data` dataset/dataloader; store burnpack/SafeTensors/PyTorch; dataset feature | docsΔ 0.22 | supported with bounded scope (docsΔ) |
| TensorFlow 2.22 | `tf.data` + `tf.train.Checkpoint` (non-pickle) + TF Hub/converter | docs | production-supported (docs) |
| Gap | bukti paritas L5+ belum ada; loader SentencePiece belum → **G8** strengthen existing subset; **G9** defer SentencePiece/BERT/GPT2 descriptors sampai demand + tes konformansi | | |

### D10 — Serving/deployment/observability
| Framework | Batas semantik & dukungan | Bukti | Kematangan |
|---|---|---|---|
| GoTorch | kontrak HTTP `SERVING_API.md` (endpoint, streaming response, limit, error, korelasi), `inference` scheduler + admission, observability metric/SLO, profiler laporan JSON berbatas, registry extension; tanpa klaim deployment produksi | `src` serving/inference/observability/profiler; SERVING_API.md, OPERABILITY.md, PROFILER.md | experimental/beta (bounded contract) |
| PyTorch 2.15 | `torch.profiler`; export (`torch.export`, ExecuTorch, nativert) dan TorchServe sebagai komponen/ekosistem terpisah | docs 2.15 index | production-supported (profiler/export); serving = adapter/external-runtime dependent |
| Candle 0.11.1 | fokus serverless, WASM demos; server API via ekosistem `candle-vllm` | docsΔ README | supported with bounded scope (inference runtime); serving eksternal |
| Burn 0.19.0 | fitur `remote`/`remote-server`, WebAssembly | docsΔ 0.22 | supported with bounded scope (docsΔ) |
| TensorFlow 2.22 | TF Serving, TFLite/LiteRT, TF Profiler, TensorBoard | docs | production-supported (docs; komponen terpisah) |
| Gap | paritas platform serving penuh out of scope → **G10** maintain bounded subset (kontrak + observability), tanpa klaim publik sebelum gate | | |

### D11 — Distributed execution
| Framework | Batas semantik & dukungan | Bukti | Kematangan |
|---|---|---|---|
| GoTorch | kolektif in-process + TCP loopback (Broadcast/AllReduce/Reduce/AllGather/ReduceScatter/Barrier), mTLS opsional, `DDPTrainerWithResources` loopback, recovery loopback; membership statik, tanpa leader election/elastic; multi-host **belum terverifikasi**; tensor/pipeline/expert parallelism desain saja | `src` distributed; DISTRIBUTED.md support matrix | experimental/beta (single-host/loopback); multi-host unverified |
| PyTorch 2.15 | `torch.distributed` (gloo/nccl), DDP, FSDP, tensor parallel, pipeline parallel, elastic | docs 2.15 distributed | production-supported (docs) |
| Candle 0.11.1 | multi-GPU via NCCL (CUDA); tanpa distributed CPU multi-host di README | docsΔ README | supported with bounded scope (docsΔ) |
| Burn 0.19.0 | remote device via Iroh / remote-server; distributed training multi-node tidak diklaim di dokumen | docsΔ 0.22 | supported with bounded scope (remote); distributed training not verified |
| TensorFlow 2.22 | `tf.distribute.Strategy`: MirroredStrategy, MultiWorkerMirroredStrategy, TPUStrategy, ParameterServerStrategy (juga `TF_CONFIG`) | docs guide | production-supported (docs) |
| Gap | multi-host qualification out of scope TASK_49 (dimiliki TASK_31) → **G11** maintain bounded loopback subset | | |

## 4. Register gap dan prioritas

| ID | Gap | Keputusan | Prioritas | User value | Technical impact | Dependency | Kompleksitas/risiko | Bukti untuk promosi |
|---|---|---|---|---|---|---|---|---|
| G1 | Performa kernel CPU + cakupan SIMD (D2) | **strengthen/optimize existing subset** | P0 / tinggi | Langsung menentukan wedge CPU-first Go-native | Per-op latency/throughput di semua workload | Gate T48.5 clean baseline + TASK_12 | Sedang–tinggi (kestabilan numerik, portabilitas) | Seri T49.14 dua sesi bersih sudah dipublikasikan (`harness`, PyTorch eager 1T): mlp-forward **Pass**; add/relu/sum/matmul-64/256 tetap **Partial** dengan faktor terukur, plus rujukan audit T49.1–T49.6 |
| G2 | Kernel packed GPTQ/AWQ/EXL2 (D7) | **strengthen/optimize existing subset**, dengan **kriteria penurunan eksplisit**: bila benchmark model-level (checkpoint terpin) menunjukkan tidak ada manfaat material dibanding dense, keputusan turun menjadi `maintain bounded subset`. Bukan `implement now` (kernel + parity sudah ada: GPTQ/AWQ bitwise, EXL2 1e-5). Bukti linear saat ini eksak dan berlawanan arah: packed lebih lambat per panggilan tetapi lebih kecil memorinya (angka di audit T49.8), sehingga materialitas hanya bisa diputuskan di level model. | Tinggi | Model kuantisasi populer dapat dieksekusi tanpa materialisasi F32 penuh | Hemat memori & waktu load/decode | Kontrak format TASK_41/TASK_43 | Sedang (packing layout, validasi, binding) | Paritas packed-vs-dequant (sudah: 36 GPTQ, 6 AWQ, 3 EXL2) + benchmark model-level pada checkpoint terpin (material) atau penurunan ke maintain |
| G3 | Efisiensi attention/KV, paged attention, batching/streaming (D6) | **strengthen/optimize existing subset**; paged-attention ditunda sampai bukti profil | P0 / tinggi | Prefill/decode lebih cepat dan hemat memori | Mengurangi O(n²) concat/copy per decode step; scheduler semantik | TASK_30/TASK_21; audit T49.9/T49.10 | Sedang–tinggi (kebocoran memori, konkurensi) | Profil bottleneck + TTFT/decode-step before/after; kernel paged hanya bila diukur |
| G4 | Cakupan arsitektur model (D5) | **maintain bounded subset** (llama/mistral/qwen2 decoder-only) | Rendah | Menjaga fokus; menghindari janji luas | — | TASK_32/TASK_38/TASK_39 | Tinggi bila diperluas | Kualifikasi checkpoint ter-pin per arsitektur + L4+; tidak mengejar seluruh model zoo |
| G5 | Manfaat compiler ujung-ke-ujung (D4) | **strengthen/optimize existing subset** | P1 / medium | Jalur compiled yang benar-benar lebih cepat | Atribusi per pass; compile/cache/plan size/steady-state | Kontrak compiler TASK_5/7/29/33 | Sedang–tinggi | Tabel manfaat per pass + seri pengukuran T49.12; compiled lebih cepat pada workload terdeklarasi |
| G6 | Eksekusi fisik GPU/accelerator (D3) | **explicitly out of scope** untuk TASK_49 | — | — | — | Workstream hardware terpisah TASK_15–17 | — | Tidak ada; tetap reference/mock only |
| G7 | Paritas PEFT luas / QLoRA (D8) | Paritas luas **out of scope**; subset SFT/LoRA **strengthen existing subset**; QLoRA **defer** | Sedang | Fine-tuning model nyata di Go | Validasi lifecycle/gradient; kualitas kualifikasi | TASK_34/TASK_35 | Sedang | Loss movement terukur + checkpoint/resume pada checkpoint ter-pin; QLoRA perlu jalur kuantisasi+training |
| G8 | Interop checkpoint & paritas tokenizer (D9) | **strengthen/optimize existing subset**; converter tetap adapter/external-runtime dependent | Sedang | Kurangi gesekan pindah dari PyTorch/TF | Level L2–L4 saat ini; belum ada L5+ | TASK_38–TASK_43 | Sedang (keamanan deserialisasi, format) | Baris matriks L4+ dengan tes eksekusi/paritas ter-pin; L5 hanya dengan tes token-parity |
| G9 | Loader SentencePiece `.model` / Unigram exact + `bert`/`gpt2` descriptors (D5/D9) | **defer** pending demand + evidence konformansi | Rendah | Menambah cakupan tokenizer/model secara terukur | — | TASK_32/TASK_39 | Sedang | Tes paritas tokenizer/model ter-pin sebelum diaktifkan |
| G10 | Platform serving/deployment penuh (D10) | **maintain bounded subset** (kontrak HTTP + scheduler + metrics/profiler) | Sedang-rendah | Menjaga API yang benar untuk embed; bukan platform parity | — | TASK_21/TASK_24 | Tinggi bila diluaskan | Gate implementasi/keamanan/platform + benchmark sebelum klaim publik |
| G11 | Distributed multi-host (D11) | **explicitly out of scope** TASK_49; **maintain bounded** loopback | — (di T49) | — | — | TASK_31/P21/P22/P27 | — | Kualifikasi multi-mesin nyata di TASK_31 |

Catatan: G1–G3 dan G5 adalah gap yang memiliki pemetaan langsung ke subtask T49 (T49.1–T49.6, T49.8, T49.9–T49.10, T49.12–T49.13). G4/G7/G10/G11 adalah keputusan **tidak memperluas** — bukan kegagalan diam-diam. G6/G11 out of scope eksplisit.

## 5. Acceptance checklist (tetap terbuka)

- [x] Tiap domain (11/11) punya penilaian kematangan ber-sumber dan ter-pin — bukti repo `src` + docs resmi snapshot 2026-12-17; sel drift ditandai `docsΔ`/not verified.
- [x] Kapabilitas tak sebanding dilabeli, bukan diberi skor (D3, D5, D6, D8, D11).
- [x] Setiap gap material punya keputusan + rasional prioritas (§4).
- [x] Tidak ada kapabilitas kompetitor dipromosikan dari documentation-only ke verified implementation (labels `docs`/`docsΔ`).
- [x] Tanpa ranking agregat/klaim paritas menyeluruh; data performa hanya ditautkan ke T49.14/TASK_12.
- [ ] Matriks dipublikasikan sebagai artefak perencanaan internal (dokumen ini) — tinjauan pemilik masih perlu; promosi ke `docs/public` hanya setelah gate implementasi/keamanan/platform/benchmark.

---
*T49.15 status: [x] Snapshot pin + kelas bukti · [x] Matriks 11 domain × 5 framework · [x] Register gap G1–G11 + keputusan · [ ] Tinjauan pemilik atas matriks · [ ] Acceptance final*
