# Audit T24.0 — Peta Kontrak Interoperabilitas & Adapter Backend Existing

Tanggal: 2026-12-09. Scope: audit sebelum definisi tanggung jawab bahasa,
profil artefak, dan protokol adapter (P28-001 / T24.0). Audit ini adalah
catatan bukti, bukan roadmap baru; status tugas tetap di `TASK.md` dan
`TASK_24.md`. Audit ini tidak mengimplementasikan kontrak polyglot apa pun.

## 1. Metode

Kode yang dibaca langsung pada commit `2c6d159` (TASK_23 selesai),
branch `main`, worktree bersih:

- `src/interop`: `compatibility.go`, `manifest.go`, `manifest_validate.go`,
  `dtype_matrix.go`, `operator_matrix.go`, `onnx_capability.go`,
  `onnx_registry.go`, `pytorch_boundary.go`, `pytorch_conversion.go`,
  `model_build.go`, `model_export.go`, `gguf.go`, `safetensors.go`,
  `onnx.go`, `native.go`, `limits.go`
- `src/registry`: `model_manifest.go`, `model_manifest_validate.go`,
  `resolve.go`, `import.go`, `verification.go`, `cas.go`
- `src/inference`: `model_artifact.go`, `gguf_model.go`
- `src/data/tokenizer.go`, `src/quantization/quant.go`
- `src/compute`: `backend.go`, `registry.go`, `tolerance.go`
- `src/accelerator`: `capability.go`, `backend.go`, `coverage.go`
- `src/extension`: `descriptor.go`, `isolation.go`, `isolation_process.go`
- `src/gateway`: `descriptor.go`, `worker.go`, `workers.go`
- `src/fleet`: `capability.go`, `capability_report.go`
- `src/distributed`: `identity.go`, `transport.go`, `limits.go`
- `tools/pytorch-benchmark/pytorch_benchmark.py` (satu-satunya kode Python)
- Checklist dependensi: `TASK_11.md`, `TASK_14.md`, `TASK_15.md`,
  `TASK_17.md`, `TASK_19.md`, `TASK_23.md`, ADR-0016.

Catatan metode: header status di beberapa `TASK_**.md` dan tabel
workstream `TASK.md` terbukti stale terhadap kode (mis. TASK_15/TASK_17
masih berheader "Planned"). Audit ini menyimpulkan status dari kode dan
test, bukan dari header.

## 2. Temuan per kontrak eksisting

### 2.1 Artefak & format (`src/interop`)

- `CompatibilityMatrixVersion = 2` dengan himpunan format tertutup
  ONNX/Safetensors/Native/HuggingFace (`Format.Validate` menolak lain).
  GGUF **tidak** termasuk enum `Format`; ia diparsing loader GGUF sendiri
  (`GGUFFile`/`ParseGGUF` berbatas `GGUFLimits`) dan dimaps ke
  `inference.ModelDescriptor` di TASK_14.
- Matriks dtype + operator + arsitektur HF adalah deklarasi tertutup yang
  divalidasi (`ValidateMatrix`): entri `StatusUnsupported`/`StatusPlanned`
  ditolak eksplisit dengan sentinel (`ErrUnsupportedDType`,
  `ErrUnsupportedOperation`), bukan diam-diam diterjemahkan. Hampir
  seluruh entri aktif berstatus `StatusExperimental`.
- ONNX memakai registry eksekusi tertutup (`onnx_registry.go`): operator
  di luar registry ditolak dengan pesan eksplisit. Ekspor ONNX subset
  (`onnx_export.go`) dan QDQ/QOperator (`onnx_qdq.go`, `onnx_qop.go`)
  adalah jalur terpisah dari impor.
- Batas PyTorch (TASK_11) sudah menjadi kontrak berversi:
  `PyTorchBoundaryContractVersion = 1` membedakan tiga jenis
  (`artifact_migration`, `api_translation`, `runtime_binding`) dan
  validate bahwa **tidak ada baris** yang menjadi core binding.
  Checkpoint pickle (`.pt/.pth/.bin/.pkl/.pickle/.ckpt`) berstatus
  `StatusUnsupported` dan selalu ditolak core (`pytorch_conversion.go`);
  proses converter eksternal yang tepercaya boleh menghasilkan artefak,
  core hanya memvalidasi keluarannya (`ValidateConvertedPyTorchArtifact`)
  dan tidak pernah memanggil converter itu.

### 2.2 Empat manifest, bukan satu

Temuan terpenting audit ini: ada empat tipe manifest dengan semantik
berbeda yang sebagian overlap.

| Tipe | Pemilik | Versi | Isi inti | Bukan untuk |
| --- | --- | --- | --- | --- |
| `interop.ModelCompatibilityManifest` | TASK_11 | `ManifestVersion=2` + `MatrixVersion` | arsitektur, format+versi config/tokenizer/weights, daftar dtype, daftar operasi **+opset**, flag parity per dimensi, fixture+digest | muatan konkret; governance fixture |
| `interop.ModelLoadManifest` | TASK_11/14 | per-bundle | arsitektur, descriptor id/versi, revisi, aset tokenizer, `VocabularyDigest`, shard bobot, dtype sumber→target, `Checksums`, info adapter LoRA, mode inferensi | registry lifecycle |
| `inference.ModelManifest` | TASK_14 | (tanpa skema) | seperti load manifest + `SupportedOperations` eksplisit | interchange lintas bahasa |
| `registry.ModelManifest` | TASK_19 (P23) | `ModelManifestSchemaVersion=1` | identitas, revisi immutable, artefak (path/digest/size/format/role), arsitektur, tokenizer (type/config/files/digest/required), dtypes, kuantisasi (method/bits/group/weight+compute dtype), dependensi adapter, batas konteks, `RequiredOps`/`RequiredFeatures`/`MinRuntimeVersion`, lisensi, sumber (publisher/URL/commit), provenance (builder/source digest/signature/keyID) | deskripsi tensor per-tensor |

- `registry.ModelManifest` adalah kandidat terkuat untuk profil
  interchange T24.2: field tertutup (`DisallowUnknownFields`), batas
  eksplisit per field, `Clone` bebas alias, dan sudah membawa
  lisensi/sumber/provenance yang diminta T24.2 secara harfiah.
- Yang **tidak** dimiliki registry manifest: skema tensor per nama
  (shape/strides/layout), opset per operator, special-token/vocab
  digest tokenizer, dan laporan konversi. Tiga hal pertama ada di
  manifest lain (`ModelCompatibilityManifest.Operations[].Opset`,
  `VocabularyDigest` di load manifest, `ManifestTokenizerArtifact`),
  tersebar — bukan hilang dari repo.
- Rantai bukti registry sudah nyata: impor lokal dengan allowlist
  origin + path terkunci + salin berbatas (`import.go`), verifikasi
  digest CAS, dan aktivasi bersignature Ed25519 ber-`TrustRoot`
  (`verification.go`, dipakai juga `fleet.RegistryTrustDeploymentVerifier`).

### 2.3 Resolusi kompatibilitas (`registry.ResolveManifest`)

- Hasil tertutup `compatible`/`unsupported`/`policy_rejected` dengan
  reasons terurut; memeriksa status manifest, arsitektur, tokenizer
  wajib, dtype, metode kuantisasi, required ops/features, context, dan
  versi runtime minimum (semver).
- **Celah nyata:** semua pemeriksaan terhadap daftar kapabilitas
  runtime dilewati bila daftar itu kosong (`len(caps.X) > 0`). Snapshot
  kapabilitas kosong dinilai compatible. Untuk kontrak polyglot T24.1,
  "adapter tidak mengiklankan apa pun" harus berarti gagal-tertutup,
  bukan lolos — perilaku ini harus diputuskan eksplisit di T24.1/T24.2,
  bukan diasumsikan.
- Tidak ada negosiasi dua arah: runtime menilai manifest sepihak.
  Tidak ada konsep "versi protokol yang didukung adapter" di lapisan
  ini.

### 2.4 Runtime, tokenizer, kuantisasi

- `inference.ModelDescriptor` (berversi `Version`) mendeskripsikan
  arsitektur hasil konstruksi GGUF; `LoadedModel` adalah antarmuka
  eksekusi Go in-process. Keduanya bukan kontrak wire.
- `data.Tokenizer` sudah mengekpos `SpecialTokens()` dan metadata
  vocab; `data.ComputeVocabularyDigest` memberi identitas kosakata
  yang sudah dipakai load manifest. Metadata tokenizer untuk profil
  artefak tersedia sebagai data, belum sebagai field registry manifest.
- `src/quantization` memiliki skema `none/per_tensor/per_channel/
  per_block` plus INT8/INT4/NF4/FP4 blocked — kosakata ini adalah
  referensi untuk field `ManifestQuantization`, tetapi pemetaan string
  metode manifest ↔ skema Go sengaja tidak dinyatakan di satu tempat.

### 2.5 Backend compute & akselerator

- `compute.Backend` adalah antarmuka **in-process**: `Argument` mengikat
  `tensor.Metadata` ke `storage.Storage` Go dengan offset; kontraknya
  melarang backend menahan handle setelah `Execute`. `Registry`
  memilih backend kompatibel pertama secara deterministik
  (precedence eksplisit + urutan registrasi) dengan
  `Explain`/`DispatchDecision` yang dapat diinspeksi.
- `BackendKind` adalah enum **tertutup**: Reference/SIMD/BLAS, plus GPU
  hanya di bawah build tag `gotorch_gpu` (`max_backend_kind*.go`).
  Adapter Rust sebagai `compute.Backend` baru menuntut keputusan
  eksplisit: kind baru vs worker proses di belakang backend yang ada.
  Audit ini tidak memutuskannya — itu milik T24.5.
- Diferensial terhadap Pure Go reference sudah menjadi pola repo:
  `compute.DefaultTolerance` per operasi/dtype + test pembanding untuk
  SIMD/BLAS. Pola yang sama wajib untuk adapter eksternal (T24.7).
- Akselerator: `accelerator.Capabilities` adalah bitmask fitur
  (`fp16/bf16/int8/int4/tensor-core/matmul/conv`) yang secara eksplisit
  **bukan** jaminan operator; matriks operator↔backend terpisah di
  `CoverageMatrix` dengan `Tolerance` per entri. `Provider`/
  `BackendRegistry` + discovery ter-register adalah preseden registrasi
  backend opsional. Paket `tpu`/`npu` adalah kontrak adapter tanpa
  kernel fisik; `gpu` adalah jalur host-memory reference. Tidak satu
  pun dari ini bukti eksekusi perangkat keras.

### 2.6 Extension proses terpisah (`src/extension`)

- Preseden proses terisolasi yang sudah ada dan aman:
  `ProcessRunner`/`ExecRunner` menjalankan command lokal **tanpa
  shell**, stdin/stdout JSON terbatas (output maks 1 MiB, timeout
  default 5s, argumen terbatas), op yang diizinkan hanya
  `describe`/`conformance`. Output divalidasi struktural
  (`DisallowUnknownFields`) dan dinyatakan sebagai klaim proses, bukan
  bukti sandbox OS.
- `Descriptor` extension membawa `Version` semver + `APIVersion`
  tertutup dan daftar kapabilitas+permission — preseden negosiasi
  versi satu-arah yang dapat ditiru pola validasinya oleh T24.3,
  tanpa memakai ulang paketnya untuk tensor.

### 2.7 Gateway worker & fleet (data plane serving)

- `gateway.HTTPWorkerExecutor` berbicara HTTP JSON/SSE ke proses
  worker yang **sudah ada**: `POST /worker/chat[/stream]` dan
  `/worker/embed` saja. Respons dibatasi 4 MiB, bearer opsional,
  transport TLS/mTLS adalah milik `http.Client` pemanggil. Ini
  protokol **inferensi teks**, bukan protokol operasi tensor/kernel.
- `gateway.CapabilityDescriptor` schema v1 mengiklankan worker/model/
  revisi, arsitektur, tokenizer, kuantisasi, operators, context limit,
  platform `os/arch`, memory budget, max concurrent, dan tasks dari
  himpunan tertutup `{chat, embeddings}`. Direktori hanya menerimanya
  setelah `Verifier` (mis. `PinnedRevisionVerifier`) lolos dan lease
  segar (default 15s) + state `ready` terpisah dari liveness.
  Autentikasi worker: `WorkerAuthenticator` (token statis lokal,
  adaptor `distributed.Authenticator`, mTLS).
- `fleet.CapabilityReconciler` adalah konsumen paling matang dari
  pola yang sama: verdict `compatible/incompatible/stale` terpisah
  dari keputusan routing `Eligible`, himpunan kode alasan tertutup,
  umur report maksimum eksplisit, dan penilaian terhadap
  `registry.ModelManifest` immutable via `ManifestSource`.
- Batas bersama: tidak ada handshake versi protokol, tidak ada
  payload tensor biner, tidak ada streaming chunk tensor, dan tidak
  ada operasi kernel di jalur ini. Deadline/cancel mengikuti
  `context.Context` HTTP; retry/idempotency adalah milik router
  gateway, bukan protokol worker.

### 2.8 Identitas & limit terdistribusi

- `distributed.Identity{RunID, WorkerID, Rank, WorldSize, Epoch}` dan
  `Transport`/`Authenticator` (Noop hanya lokal/test) adalah kontrak
  collective, bukan serving — gateway sudah memetakannya tanpa
  membocorkan rank/world ke control plane.
- `distributed.ResourceLimits` (default: pesan 1 MiB, tensor 1 juta
  elemen / 1 GiB) + `MessageLimitChecker`/`TensorLimitChecker` adalah
  preseden batas payload eksplisit yang harus ditiru T24.3/T24.6 untuk
  payload tensor lintas proses.

### 2.9 Python & Rust hari ini

- Satu-satunya kode Python di repo adalah
  `tools/pytorch-benchmark/pytorch_benchmark.py`: harness pembanding
  TASK_12 yang secara eksplisit **bukan** bagian modul Go, dependensi
  runtime-only opsional, output JSON skema `pytorch-benchmark/1`. Ia
  adalah preseden batas yang benar (luar core, tak pernah diimpor
  build), tetapi bukan workflow training/export T24.4.
- Tidak ada berkas `.rs`, tidak ada worker Rust, dan tidak ada bukti
  benchmark bottleneck yang menunjuk subset operasi Rust. T24.5
  dengan demikian **belum boleh mulai dari implementasi**; langkah
  sahnya adalah keputusan defer/qualify berbasis bukti (lihat §5/G6).

## 3. Matriks format: preserved / transformed / validated / unsupported

| Format | Divalidasi sebelum alokasi | Preserved (data utuh) | Transformed (konversi eksplisit) | Ditolak eksplisit |
| --- | --- | --- | --- | --- |
| ONNX | limit ukuran/node/tensor, registry tertutup, opset+dtype per operator | metadata graf subset dalam matriks | operator→ops GoTorch; F16/BF16 bits dipertahankan, komputasi nanti | operator/dtype/domain di luar matriks, kompleks, float8, string |
| Safetensors | limit header/tensor, index berbatas | tensor bytes + shape/dtype dalam matriks | F16/BF16 expand ke float32 untuk compute | F8 E4M3/E5M2 |
| GGUF | `GGUFLimits`, metadata→descriptor tervalidasi | metadata arsitektur yang dimapping | quant dequantize ke jalur compute subset TASK_14; dtype sumber dicatat di load manifest | arsitektur/quant di luar subset loader |
| Native (GoTorch) | `NativeLimits`, header tervalidasi | payload + metadata string map | — (format internal) | kind/versi payload tak dikenal |
| HuggingFace config | parser JSON berbatas + matriks arsitektur tertutup | field config dalam subset | `model_type`→arsitektur GoTorch; dtype `auto` wajib diresolusi dari bobot | `model_type`/kelas di luar matriks, status planned/unsupported |
| Registry manifest | field tertutup, batas per-field, digest per artefak | identitas/revisi/provenance/lisensi utuh | — (deklarasi, bukan payload) | field tak dikenal, revisi kosong, digest tak cocok saat impor |
| Checkpoint pickle PyTorch | nama ekstensi + rencana konversi | tidak ada (core tidak membaca) | hanya via converter eksternal tepercaya → artefak tervalidasi | `.pt/.pth/.bin/.pkl/.pickle/.ckpt` langsung |

## 4. Peta reuse untuk T24.1–T24.7

| Kebutuhan | Kontrak existing yang dipakai ulang | Yang kurang (milik subtask itu) |
| --- | --- | --- |
| T24.1 matriks tanggung jawab + level integrasi | ADR-0016 (keputusan), `PyTorchCompatibilityBoundary` (preseden "ditolak eksplisit"), build Go-only yang sudah terbukti CI | matriks versi Go/Python-tooling/Rust-adapter + level required/optional/experimental/unsupported per bahasa |
| T24.2 profil artefak | `registry.ModelManifest` schema 1 (identitas, artefak+digest, tokenizer, kuantisasi, adapter, lisensi, sumber, provenance), matriks `interop`, `VocabularyDigest`, `SupportedOperations`/opset dari manifest interop/inference | satu profil kanonik: gabungan field lintas-empat-manifest (§2.2) + skema tensor per tensor + laporan konversi; keputusan semantik caps kosong (§2.3) |
| T24.3 protokol adapter/worker | `gateway.HTTPWorkerExecutor` (pola transport+auth+limit), `CapabilityDescriptor`+`Verifier`+lease, `extension.ExecRunner` (proses tanpa shell, JSON berbatas), `distributed.ResourceLimits`/`Authenticator` | protokol operasi **tensor** berversi: handshake versi, op ID, metadata tensor, framing payload, cancel/deadline/streaming per operasi |
| T24.4 workflow Python | batas converter TASK_11, preseden isolasi `tools/pytorch-benchmark` | workflow training/export reproduksibel + fixture berlisensi dari toolchain Python ter-pin, di luar jalur build Go |
| T24.5 adapter Rust | `compute.Registry`+`Backend` (deterministik, dapat diinspeksi), `DefaultTolerance`, pola provider `accelerator` | bukti bottleneck end-to-end (belum ada); keputusan `BackendKind` tertutup; worker proses pertama |
| T24.6 ownership/security lintas proses | kontrak tensor/storage Go (shape/strides/dtype/layout/offset tervalidasi, kepemilikan eksplisit), `gateway`/`fleet` auth+audit, redaksi observability TASK_21 | aturan payload: byte order, alignment, copy-vs-borrow, batas chunk/queue/konkurensi per worker, propagasi tenant |
| T24.7 conformance/parity/benchmark | `extension.ConformanceReport`, parity test interop per format, `compute` tolerance framework, metodologi TASK_12 | suite conformance polyglot (artefak+negosiasi+error+cancel+ownership+versi), benchmark biaya penuh, matriks kompatibilitas terbit |

## 5. Celah yang harus ditutup subtask berikutnya

1. **G1 — tidak ada matriks tanggung jawab berversi (T24.1).**
   Prinsipnya tersebar di ADR-0016, boundary PyTorch, dan guardrail
   TASK_24; belum ada satu dokumen/matrik yang menyatakan level
   integrasi dan jaminan fallback Go-only per bahasa.
2. **G2 — profil artefak kanonik belum ada (T24.2).** Empat manifest
   (§2.2) overlap parsial tanpa satu yang dinyatakan sebagai profil
   interchange. Field tensor per tensor, opset per operasi (di
   registry), dan special-token tokenizer belum punya rumah kanonik.
3. **G3 — tidak ada protokol operasi tensor lintas proses (T24.3).**
   Gateway worker adalah inferensi teks; compute backend adalah
   in-process; extension process hanya describe/conformance. Handshake
   versi protokol, framing payload tensor, dan semantik
   cancel/streaming per operasi belum ada di mana pun.
4. **G4 — negosiasi kapabilitas tidak seragam.** Lima mekanisme
   berbeda (resolver registry, descriptor gateway, reconciler fleet,
   bitmask akselerator, `Supports` compute) dengan semantik
   kosong-berarti-lolos yang berbeda-beda. T24.1/T24.3 harus menyatakan
   satu semantik gagal-tertutup untuk adapter eksternal.
5. **G5 — workflow Python belum ada (T24.4).** Hanya harness benchmark
   TASK_12. Tidak ada workflow training/export ter-pin, fixture
   producer Python, atau bukti artefak hasil Python melewati runtime
   Go.
6. **G6 — Rust belum punya dasar bukti (T24.5).** Tidak ada kode Rust
   dan tidak ada benchmark yang menunjuk bottleneck material
   end-to-end. Memulai dari implementasi akan melanggar acceptance
   T24.5; keputusan defer berbasis bukti adalah hasil yang sah.
7. **G7 — ownership payload lintas proses belum dispesifikasikan
   (T24.6).** Kepemilikan tensor Go sudah eksplisit di dalam proses;
   byte order, alignment, aturan copy/borrow, dan batas chunk belum
   dinyatakan untuk payload yang meninggalkan proses.
8. **G8 — conformance polyglot belum ada (T24.7).** Yang ada adalah
   conformance per-subsistem (extension, parity interop, tolerance
   compute). Tidak ada suite yang menguji artefak+negosiasi+error+
   cancel+ownership+versi sebagai satu kontrak lintas bahasa.

## 6. Overlap dengan workstream dependensi

- **TASK_11 (PyTorch compatibility):** pemilik batas pickle,
  taksonomi artifact/API/runtime, dan kontrak converter proses
  tepercaya. T24.2/T24.4 membangun di atasnya; tidak boleh membuka
  jalur pickle baru atau menyatakan kompatibilitas source-level.
  Status TASK_11: selesai untuk lingkup T11.0–T11.7.
- **TASK_14 (model runtime):** pemilik subset eksekusi GGUF/ONNX dan
  `inference.ModelDescriptor`/`LoadedModel`. Profil artefak T24.2
  harus menunjuk subset yang benar-benar dieksekusi loader ini, bukan
  nama format.
- **TASK_15 (memory/residency):** pemilik storage mapped, residency,
  dan budget memori. T24.6 tidak boleh menyatakan zero-copy lintas
  proses; payload adapter selalu copy eksplisit sampai kontraknya
  dispesifikasikan TASK_15/T24.6.
- **TASK_17 (gateway/worker):** pemilik direktori worker, lease,
  routing, dan executor HTTP. T24.3 memakai pola auth+limitnya;
  protokol tensor baru tidak boleh menjadi jalur data inference kedua
  yang menyalip direktori.
- **TASK_19 (registry):** pemilik `ModelManifest`, CAS, signature,
  dan lifecycle artefak. T24.2 memperluas profil di atas manifest
  ini, bukan membuat registry kedua. Catatan TASK_19 terbaru
  (T19.8 parsial, kualifikasi lintas-platform belum lengkap) membatasi
  klaim platform T24.7.
- **TASK_23 (fleet):** pemilik reconciler kapabilitas terhadap
  manifest, enrollment terautentikasi, dan lifecycle worker. Adapter
  eksternal yang daftar sebagai worker harus melewati gerbang yang
  sama; T24 tidak membuat jalur enrollment kedua.
- **TASK_20/TASK_21/TASK_22 (penguat):** metodologi benchmark
  biaya-penuh (TASK_20), redaksi telemetri (TASK_21), dan
  identity/quota/credential scoped (TASK_22) adalah pola wajib yang
  diadopsi T24.6/T24.7, bukan diganti.

## 7. Keputusan T24.0

- Audit ini selesai sebagai **peta kontrak + celah**; tidak ada paket,
  registry, protokol, atau backend baru yang dibuat pada T24.0.
- Reuse points di §4 cukup untuk melanjutkan T24.1 tanpa sistem
  registrasi kedua. Rumah kandidat untuk pekerjaan berikutnya
  (keputusan implementasi tetap milik subtask masing-masing):
  profil artefak memperluas `registry.ModelManifest` + matriks
  `interop`; protokol adapter dibangun dari pola gateway +
  `extension.ExecRunner` + limit `distributed`; adapter Rust, bila
  bukti benchmarknya ada, terdaftar lewat `compute.Registry` dengan
  keputusan `BackendKind` eksplisit.
- Dilarang oleh audit ini (tanpa alasan terdokumentasi baru):
  registry model kedua, protokol worker kedua, jalur deserialisasi
  pickle, embedding Python, FFI Rust in-process sebagai default, dan
  promosi klaim apa pun dari capability declaration semata.
- Keputusan yang **ditunda secara sengaja** ke subtask pemiliknya:
  semantik caps kosong (T24.1), bentuk profil kanonik (T24.2), versi
  protokol tensor (T24.3), pilihan toolchain Python dan fixture
  (T24.4), subset operasi + `BackendKind` Rust (T24.5).

## 8. Batas klaim

Selesainya T24.0 hanya membuktikan kontrak existing terinventaris,
celah terpetakan ke subtask pemilik, dan reuse points konsisten
dengan kode pada commit `2c6d159`. Ia tidak membuktikan profil
artefak, protokol adapter, workflow Python, adapter Rust, atau
kepatuhan platform apa pun; klaim tersebut tetap dilarang sampai
T24.1–T24.7 masing-masing lulus acceptance criteria-nya.
