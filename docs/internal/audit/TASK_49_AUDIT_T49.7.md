# TASK_49 T49.7 — Model-Format and Checkpoint Interoperability Gap Closure (Audit)

> **Status:** In Progress — audit selesai; G4 (record ONNX dari registry tertutup) sudah diimplementasikan dengan tes; G6 (manifest native) ditunda dengan alasan kontrak; gap bukti platform/L5/token parity tetap terbuka. T49.7 **tidak** menunggu gate TASK_48 T48.5 (gate hanya untuk T49.1–T49.6). Semua checkbox T49.7 di TASK_49.md tetap terbuka sampai bukti acceptance ada.
> **Prioritas:** P0
> **Tanggal:** 2026-12-17
> **Aturan keras:** jangan buat registry loader kedua; jangan tambahkan pickle reader umum ke core; tidak ada klaim "semua format checkpoint".

## 1. Sistem yang ada: SATU registry (jangan duplikasi)

| Komponen | File | Peran | Status |
|---|---|---|---|
| Kontrak format | `src/interop/artifact_contract.go` | `ArtifactFormatID` tertutup (7 format), `ArtifactKind`, `ArtifactVersionRange`, `ArtifactCapabilities`, `ArtifactContractLimits`, diagnostik stabil | Implemented |
| Registry | `src/interop/artifact_adapter.go` | `ArtifactAdapterRegistry.Register/Lookup/LookupForDetection/Formats/Adapters`, `OpenArtifact`, `InspectArtifact`, validasi overlap versi atomik | Implemented |
| Status ternormalisasi | `src/interop/artifact_status.go` | `Statuses()` memaksa field format/kind/version/capability/limits dari adapter asli; status hanya `StatusExperimental`/`StatusSupported` dengan bukti lokal | Implemented |
| Registry default | `src/interop/artifact_default_registry.go` | 7 adapter built-in tipis di atas parser yang sudah ada; registrasi tidak mengubah parser/loader jalur langsung | Implemented |
| Deteksi konten | `src/interop/artifact_detect.go` | Deteksi dari konten file, **bukan** nama/ekstensi; zip checkpoint ambigu ditolak tanpa workflow konversi terpercaya | Implemented |
| Conformance | `src/interop/artifact_conformance_test.go` (`runArtifactAdapterConformance`), `artifact_conformance_adapters_test.go` | Runner reusable untuk semua adapter built-in + status normalization test | Implemented |
| Matrix kompatibilitas | `src/interop/compatibility_matrix.go` | `CompatibilityRecord` per format×producer×arch×dtype×quant×backend×platform, level L0–L7, evidence kind | Implemented (TASK_43) |
| Matrix TASK_41 | `src/interop/compatibility_matrix_t41.go` | 7 record: AWQ/EXL2/GPTQ Qwen2 pinned (L4), FP8×2/MXFP4/NVFP4 (L2) | Implemented |
| Matrix corpus | `src/interop/compatibility_matrix_corpus.go` | Fixture corpus + migration/probe (JAX/MLX/PyTorch/TF safetensors) semuanya L2 | Implemented |

**Kesimpulan T49.7 butir 1:** Fondasi TASK_38–TASK_43 sudah benar dan harus di-extend, bukan diganti. Tidak ada registry kedua yang boleh dibuat.

## 2. Inventarisasi 7 adapter built-in

| Format | Kind | Versi (`VersionRange`) | Capabilities adapter kontrak | LoadingMode | Status (`AdapterStatus()`) |
|---|---|---|---|---|---|
| safetensors | storage | 1..1 | ArtifactReadable+TensorReadable | OnDemand | Experimental |
| gguf | storage | ggufMin..ggufMax (2..3) | ArtifactReadable+TensorReadable | OnDemand | Experimental |
| native | storage | nativeVersion | ArtifactReadable+TensorReadable | Eager | Experimental |
| onnx | graph | IR MinONNXIRVersion..MaxONNXIRVersion (7..10) | ArtifactReadable+TensorReadable | Eager | Experimental |
| npy | storage | 1..3 | ArtifactReadable+TensorReadable | OnDemand | Experimental |
| npz | storage | 1..1 | ArtifactReadable+TensorReadable+**Decompresses** | OnDemand | Experimental |
| raw-manifest | storage | 1..1 | ArtifactReadable+TensorReadable | OnDemand | Experimental |

Fakta penting yang sering tertukar:

1. **Semua adapter kontrak berhenti di TensorReadable.** `ModelAssemblable=false`, `Executable=false`, `Trainable=false` pada level adapter. Assembly + eksekusi hidup di jalur terpisah (lihat §3). Klaim "adapter bisa mengeksekusi model" adalah salah.
2. **Semua status = Experimental.** Tidak ada adapter yang boleh dipromosikan ke Supported tanpa bukti conformance + fixture + platform evidence per format/versi/produsen (lihat §5 acceptance).
3. Lock-in: `ArtifactCapabilities.Validate` menegakkan implikasi bertahap (Executable ⇒ readable; Trainable ⇒ assemblable; Decompresses ⇒ budget positif). NPZ adalah satu-satunya adapter dengan `Decompresses=true`, wajib `MaxDecompressedBytes>0`.

### 2.1 Di mana tensor manifest diterbitkan

| Format | `CanonicalTensorManifest` di Inspection | Handle | Akses tensor |
|---|---|---|---|
| safetensors | Ya | `StorageArtifactHandle` | `ReadTensor` per nama, on-demand range |
| gguf | Ya | `StorageArtifactHandle` | `ReadTensor` → dekuantisasi Pure Go per tensor |
| native | **Tidak** (eager StateDict/model) | `StorageArtifactHandle` | `ReadTensor` salinan owned dari StateDict |
| onnx | Graph (`ReadGraph` → `*ONNXModel` owned per panggilan) | `GraphArtifactHandle` | Initializer via model graph, bukan `ReadTensor` |
| npy | Ya | `StorageArtifactHandle` | `ReadTensor` baca tepat satu rentang payload |
| npz | Ya | `StorageArtifactHandle` | `ReadTensor` dekompresi tepat satu entri |
| raw-manifest | Ya (schema-1 manifest) | `StorageArtifactHandle` | `ReadTensor` salin rentang + verifikasi SHA-256 |

## 3. Jalur eksekusi nyata hidup DI LUAR adapter kontrak

Adapter TASK_38 adalah lapisan bukti di atas parser. Eksekusi model sesungguhnya berada di:

| Jalur | File kunci | Level yang dicapai | Batasan tercatat |
|---|---|---|---|
| HF Safetensors assembly | `src/interop/hf_checkpoint_load.go`, `model_build.go`, `hf_checkpoint_executable.go` | L3 assembly + L4 forward untuk subset `llama/mistral/qwen2` | Single-file + sharded; bias/interleaved-RoPE ditolak |
| GGUF loader + generate | `src/inference/gguf_model*.go`, `gguf_generate*.go`, `gguf_incremental_test.go` | L3/L4 untuk `llama/mistral/qwen2` v2..3 subset | KV incremental untuk loader models; eager F32 lambat untuk checkpoint nyata |
| ONNX executor | `src/interop/onnx_execute*.go`, `onnx_registry.go` (closed executable registry) | L4 untuk subset operator tertutup | IR 7..10, opset default 7..22; control flow/custom domain ditolak |
| Quantized assembly TASK_41 | `quantized_pinned_*_test.go`, `BuildAndLoadQuantizedDecoderOnlyModel` | L4 forward pinned Qwen2.5-0.5B (GPTQ/AWQ/EXL2) | Dequantize→dense F32; **bukan** packed kernel (→T49.8) |
| Native checkpoint | `native.go`, `training/checkpoint*.go` | L2–L4 tergantung pemuat | Schema berversi; versi tak dikenal ditolak |

Implikasi T49.7: setiap baris compatibility harus menyebut **jalur mana** yang memberi level itu (adapter saja = maks L2; assembly/forward butuh jalur §3 dengan fixture-nya sendiri).

## 4. Baris kompatibilitas per format (7 tahap dipisahkan)

Tahap: **R**ecognition → **M**etadata parse → **T**ensor decode → **A**ssembly → **F**orward → **N**umerical parity (L5) → **Tok**en parity. Level lebih tinggi tidak pernah disimpulkan dari yang lebih rendah (`compatibility_matrix.go`).

| Format / producer | R | M | T | A | F | N (L5) | Tok | Level maks tercatat | Platform | Bukti (ringkas) |
|---|---|---|---|---|---|---|---|---|---|
| safetensors generik (corpus) | ✓ | ✓ | ✓ | — | — | — | — | L2 | windows/amd64 (corpus) | `CorpusCompatibilityMatrix` |
| safetensors JAX/MLX/PyTorch/TF probe | ✓ | ✓ | ✓ | — | — | ✓ ref-parity tensor | n/a | L2 | windows/amd64 | corpus migration records |
| safetensors HF qwen2 AWQ/EXL2/GPTQ pinned | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ (logit corr ~0.97, bukan L5) | ✗ (tokenizer Go subset not parity-tested) | L4 | windows/amd64, purego-cpu-dequantized-f32 | `Task41CompatibilityMatrix` (rev db09cd2/6587602/c34a4a9) |
| safetensors FP8 E4M3/E5M2, MXFP4, NVFP4 | ✓ | ✓ | ✓ | ✗ | ✗ | — | n/a | L2 | windows/amd64 | TASK_41 T41.6 golden decode |
| safetensors HF SmolLM2-135M pinned (di luar TASK_41 matrix) | ✓ | ✓ | ✓ | ✓ | ✓ | kualifikasi env-gated lokal | token-ID exact vs pinned tokenizer.json | Kualifikasi lokal, bukan baris matrix L5 | windows/amd64 saja | KNOWN_LIMITATIONS (env-gated, bukan CI) |
| gguf v2..3 llama/mistral/qwen2 subset | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ per-kombinasi | 1 checkpoint Qwen2.5-0.5B Q4_0 token-parity vs Ollama/llama.cpp | L4 (matrix) / token-parity titik tunggal | tercatat per manifest | MODEL_INTEROP + TASK_30 audit |
| gguf tipe di luar subset (K-quant/IQ tertentu) | ✓ | ✓ | ✗ ditolak eksplisit | ✗ | ✗ | — | — | L1 maks | — | decoder subset |
| native (GOTMODEL) | ✓ | ✓ | ✓ | ✓* | ✓* | ✗ | n/a | L2 (corpus); eksekusi via loader native | windows/amd64 (corpus) | artifact_native_adapter (eager, tanpa canonical manifest) |
| onnx IR7..10 opset7..22 subset tertutup | ✓ | ✓ | ✓ (initializer) | ✓ (graph) | ✓ subset | ✗ | n/a | L2 corpus; L4 jalur executor subset | executor: purego; batched→reference eksplisit | onnx_registry.go closed registry |
| onnx di luar registry (control flow, custom domain, QLinearConv, int4) | ✓ | ✓/✗ | — | ✗ | ✗ ditolak | — | — | L0–L1 | — | registry tertutup |
| npy v1..3 | ✓ | ✓ | ✓ | ✗ | ✗ | — | n/a | L2 | corpus windows/amd64 | artifact_npy_adapter |
| npz (override eksplisit wajib) | ✓ override | ✓ | ✓ (decompress budget) | ✗ | ✗ | — | n/a | L2 | corpus | artifact_npz_adapter |
| raw-manifest schema-1 | ✓ override | ✓ | ✓ (SHA-256 per file/tensor) | ✗ | ✗ | — | n/a | L2 | corpus | artifact_raw_* |
| `.pt/.pth/.pkl/.ckpt/.bin` pickle | ambigu/ditolak | ✗ | ✗ | ✗ | ✗ | — | — | **Unsupported di core** | — | artifact_detect + pytorch_boundary |

\* Native assembly/forward bergantung pemuat yang memanggil, bukan adapter kontrak.

**Tidak ada baris L5, L6, atau L7 di matrix built-in.** Ini fakta yang harus tetap terlihat sampai bukti baru benar-benar ada (parity numerik terhadap referensi pinned per kombinasi adalah syarat L5; optimasi L6 dan training L7 sama sekali belum diklaim).

## 5. Batas pickle / PyTorch (butir 5) — SUDAH BENAR, pertahankan

| Mekanisme | File | Perilaku |
|---|---|---|
| Format pickle sengaja tidak terdaftar | `artifact_contract.go` `ArtifactFormatID.Validate` | `.pt/.pth/.pkl/.ckpt` tidak valid sebagai format kontrak |
| Deteksi zip ambigu | `artifact_detect.go` | Container zip checkpoint → diagnostik ambigu; wajib workflow konversi terpercaya eksplisit |
| Batas kompatibilitas | `pytorch_boundary.go` (`pickle_checkpoints`, `external_converter_process`) | Core **tidak pernah** deserialize pickle; converter eksternal terpisah boleh menghasilkan artefak, core hanya memvalidasi keluarannya |
| Rencana konversi | `pytorch_conversion.go` | Rencana metadata saja; pickle langsung selalu ditolak; converter eksternal butuh nama/versi/runtime terpin + `TrustedExecutionAcknowledged` (kepercayaan operator, bukan OS sandbox) |
| Verifikasi hasil konversi | `pytorch_conversion_verify.go`, `framework_conversion_*.go` | Digest sumber→target diverifikasi; provenance converter tercatat |

**Gap T49.7 di sini bukan kode core, melainkan kelengkapan bukti:** setiap baris konversi PyTorch yang diklaim harus punya (a) record konversi terverifikasi, (b) digest sebelum/sesudah, (c) daftar loss eksplisit. Baris tanpa itu tetap di level rendah.

## 6. Preservasi metadata (butir 6)

| Aspek | Mekanisme saat ini | Status / loss yang harus dilaporkan |
|---|---|---|
| dtype | Canonical manifest mencatat dtype tensor; decode menghormati dtype sumber (mis. F16→float32 pada jalur dense dinyatakan eksplisit) | Kehilangan presisi dinyatakan per baris; tidak ada promosi diam-diam |
| Penamaan tensor | Mapping sumber→target di `model_mapping.go` + corpus records | Rename tanpa mapping = assembly ditolak, bukan ditebak |
| Tied weights | `model_build.go` `TieWeights` (nil = tied tepat bila `lm_head.weight` tidak ada); sifat tied/untied tercatat di skeleton load | Wajib dilaporkan; salah tied = parity gagal, bukan fallback senyap |
| Tokenizer/config | `huggingface_config.go`, generation config parsing; KB: assembly menolak checkpoint dengan bias atensi/MLP atau RoPE interleaved/scaled | Penolakan eksplisit; tokenizer token parity hanya untuk fixture terpin SmolLM2 (env-gated) |
| Provenance/digest | `artifact_manifest.go` SHA-256 opsional per file; raw-manifest wajib; conversion record menyimpan digest sumber+target dan identitas converter | Baris tanpa digest tidak boleh naik level |
| config.json saja | Parsing config **tidak** memuat bobot dan tidak membuktikan executability | Wajib dipisahkan di setiap klaim (R/M ≠ A/F) |

## 7. Gap analysis terhadap acceptance T49.7

Acceptance: **setiap baris yang didukung** punya (1) pinned fixture, (2) metadata format/versi, (3) mapping sumber→target, (4) resource limits, (5) verifikasi digest, (6) negative tests, (7) level parity maksimum yang dideklarasikan.

| # | Gap | Baris terdampak | Bukti yang hilang | Tindakan penutup (tanpa registry baru) |
|---|---|---|---|---|
| G1 | Baris matrix hampir semua windows/amd64 + purego | Semua L2 corpus + L4 TASK_41 | Bukti native Linux AMD64/ARM64 per baris | Tambah record per platform hanya dari native CI runs; jangan salin baris windows ke platform lain |
| G2 | L5 (numerical parity) belum ada di baris mana pun | Semua | Harness paritas logit vs referensi pinned per kombinasi dengan tolerance terdokumentasi | Sediakan harness paritas per kombinasi; naikkan level hanya jika lolos |
| G3 | Token parity tokenizer Go subset belum teruji (kecuali SmolLM2 env-gated) | HF qwen2 rows | Uji token-ID Go parser vs tokenizer.json terpin | Uji terpisah; catat hasilnya di baris, jangan promosikan L4→L5 |
| G4 | ONNX: level matrix L2 padahal executor subset bisa lebih | onnx | Baris executor per operator/opset belum terpetakan ke record terpisah | Petakan closed registry per domain/op/opset ke record; batched tetap nyatakan fallback reference |
| G5 | GGUF: hanya 2..3 subset + 1 checkpoint token-parity | gguf | Fixture per tipe (Q4_0..Q8_1/Q6_K) × arsitektur; negative tests per tipe tak didukung | Tambah baris per tipe×arch dari fixture; tipe tak teruji tetap L0/L1 dengan reason |
| G6 | Native: tanpa canonical tensor manifest | native | Manifest kanonik agar L2 bisa diaudit per tensor | Tambahkan manifest pada inspection native (extend adapter yang ada) |
| G7 | NPY/NPZ/raw: L2 saja, tanpa jalur assembly | npy/npz/raw | Keputusan eksplisit: tetap L2 (tensor-level) — ini sah, bukan gap kode | Pertahankan L2 + limitations eksplisit; jangan klaim assembly |
| G8 | Digest opsional di manifest artefak umum | safetensors/native/onnx rows | SHA-256 wajib untuk baris berlevel ≥L2 yang baru | Wajibkan di record baru; record lama tetap apa adanya (immutable) |
| G9 | Format baru: belum ada kandidat yang memenuhi syarat | — | Consumer konkret + spec + limits + conformance fixture | **Jangan tambah format baru** sampai keempatnya ada; catat penolakan ini di audit |
| G10 | Jalur ganda loader↔adapter berisiko klaim tertukar | safetensors/gguf/onnx | Setiap klaim harus menyebut jalur (§3) vs adapter (§2) | Wajibkan kolom "jalur bukti" di catatan baris/dokumen publik |

## 8. Rencana penutupan (urutan aman, tanpa format baru)

1. **Perbarui baris, bukan kode registry:** tambah/perbarui `CompatibilityRecord` hanya dengan bukti baru (fixture terpin + test yang lolos). Record lama immutable — baris baru = record baru terurut kunci.
2. **Native canonical manifest (G6)** — satu-satunya perubahan kode adapter yang teridentifikasi; ikuti pola adapter lain (`CanonicalTensorManifest` di Inspection).
3. **ONNX record mapping (G4)** — derivasi record dari `onnxExecutableRegistry` yang sudah tertutup; tidak menambah operator.
4. **Bukti per platform (G1)** — hanya dari native CI; cross-compile tidak pernah menjadi bukti.
5. **Negative tests** — untuk setiap baris baru: file korup, versi di luar rentang, digest salah, tipe tak didukung → tolak eksplisit dengan diagnostik stabil.
6. **Dokumen publik** — `MODEL_INTEROP.md`/`KNOWN_LIMITATIONS.md` diperbarui additively dari matrix; tidak ada klaim blanket format.

## 9. Yang secara eksplisit TIDAK dikerjakan T49.7

- Format baru apa pun (tidak ada consumer+spec+fixture yang memenuhi syarat saat ini).
- Pickle reader di core dalam bentuk apa pun.
- Registry/loader kedua di samping `ArtifactAdapterRegistry` + jalur §3.
- Promosi status adapter ke Supported tanpa conformance per format/versi/platform.
- Klaim L5/L6/L7 tanpa bukti paritas/optimasi/training per kombinasi.

## 9b. Implementasi (2026-12-17)

| Gap | Keputusan | Bukti |
|---|---|---|
| G4 (ONNX record mapping) | **SELESAI**: `ONNXCompatibilityMatrix()` menurunkan tepat satu record L4 per entri `onnxExecutableRegistry` (backend = kernel yang dieksekusi, dtype token input→output, quantization qdq/qoperator). Tidak menambah operator; L5 tidak diklaim. | `src/interop/compatibility_matrix_onnx.go`; `TestONNXCompatibilityMatrixMatchesRegistry` (matriks valid, 1 record/op, kunci unik, semua op terwakili) |
| G2/G5 (GGUF rows) | **SEBAGIAN**: `GGUFCompatibilityMatrix()` menambahkan baris L4 untuk Qwen2.5-0.5B-Instruct GGUF Q4_0 yang terpin (repo @ commit `9217f5db…`, SHA-256 di `TestGGUFRealCheckpointQualification`) dan baris L1 untuk tipe K-quant/IQ di luar registry (metadata-only, decode ditolak). Tidak ada klaim L5. | `src/interop/compatibility_matrix_gguf.go`; `TestCompatibilityMatricesCombinedValidate` mencakup GGUF |
| G6 (native canonical manifest) | **DITUNDA dengan alasan**: `CanonicalTensor` mewajibkan rentang byte yang dapat diaudit di dalam berkas, sedangkan payload native tidak mendeklarasikan offset tensor. Mengisi offset palsu akan menyesatkan dan melanggar aturan kontrak; manifest hanya dapat ditambahkan setelah format payload mendeklarasikan offset per tensor (perubahan format dengan review keamanan sendiri). | `artifact_native_adapter.go` (komentar kontrak); `artifact_tensor.go` (validasi rentang) |

## 10. Acceptance checklist (tetap terbuka)

- [ ] Setiap baris: pinned fixture + metadata versi + mapping + limits + digest + negative tests + level maks — belum terpenuhi untuk mayoritas baris (platform & L5 adalah gap terbesar).
- [ ] Recognition/metadata/decode/assembly/forward/parity/token dipisahkan di setiap klaim — **sudah** di matrix L0–L7; wajib dijaga di baris baru.
- [ ] Tidak ada registry kedua — **terpenuhi** (satu registry; audit ini tidak membuatnya).
- [ ] Pickle tetap ditolak di core / hanya converter eksternal terisolasi — **terpenuhi** di kode; kelengkapan record konversi per baris masih gap bukti.
- [ ] Tidak ada klaim blanket "all checkpoint formats" — **terpenuhi**; pertahankan.

---
*T49.7 status: [x] Audit adapter/registry/conformance · [x] Inventarisasi 7 format & level per tahap · [x] Audit batas pickle · [x] Gap analysis vs acceptance · [x] G4 record ONNX dari registry tertutup · [-] G6 manifest native ditunda (payload tanpa offset auditable) · [ ] Penutupan G1–G3, G5, G8, G10 (bukti platform/L5/token parity/gguf per tipe) · [ ] Acceptance terpenuhi*

