# Audit TASK_42 T42.0 — Graph Exchange and Operator Capability Audit

> **Status:** T42.0 selesai 2026-12-13. Keputusan: **GO bersyarat** untuk
> T42.1 (tranche operator terpilih), T42.2 (subset frozen GraphDef), dan
> T42.4 (desain lowering setelah tranche pertama T42.1); **NO-GO/deferred**
> untuk MLX di host ini dan untuk serialisasi JAX sampai dependensi
> `flatbuffers` diputuskan. Dokumen ini adalah audit gerbang: tidak ada
> kode produksi yang diubah dan tidak ada dukungan graf baru yang diklaim.
> **Kanonik:** TASK.md: tidak ada ID Pxx untuk T42 (terkait lewat P18/TASK_14) /
> TASK_42.md: T42.0 / Off-task: tidak ada.
> **Baseline kode:** `main` @ `25a8434` (tree bersih; suite ONNX hijau, §8).

## 1. Ruang lingkup dan metode

T42.0 hanya audit dan seleksi: acceptance-nya adalah gap operator/opset
terpetakan ke implementasi dan test konkret, bukan kemampuan parse
protobuf. Metode: pembacaan sumber per file:baris atas seluruh jalur ONNX
di `src/interop` (`onnx*.go`, adapter artefak), matriks operator
TASK_11, eksekutor dan negosiasi backend, IR compiler (`src/compiler`)
dan lowering `src/nncompile` (TASK_29/TASK_33), handoff TASK_40 di
TASK_43, serta probe environment untuk kelayakan fixture (torch,
TensorFlow, JAX). Baseline test ONNX dijalankan pada keadaan audit (§8).
Tidak ada fixture diunduh dan tidak ada file fixture dibuat pada tahap ini;
probe ekspor hanya menulis ke direktori temp di luar repo.

## 2. Inventaris jalur ONNX saat ini (T42.0 butir 1)

| Lapisan | Lokasi | Perilaku terverifikasi |
|---|---|---|
| Protobuf reader | `src/interop/onnx_proto.go` | Reader protobuf terbatas sendiri (tanpa dependensi); length/delimited/field tak dikenal dalam jalur header terbatas ditolak sebagai invalid serialization |
| Importer | `onnx.go` (`ImportONNX`, `ParseONNX`), `onnx_types.go`, `onnx_tensor.go` | IR diterima 7..10, opset domain default 7..22 (`onnx.go:19-23`); `DefaultONNXLimits` (file 256MiB, pesan 16MiB, 10000 node, 4096 tensor, 64 atribut, 16 dims, 2^26 elemen, kedalaman 16); initializer dari `raw_data` atau field bertipe terpaket; float16/bfloat16 wajib raw |
| Validasi graf | `onnx_validate.go` | Referensi nilai, output duplikat, bentuk terdeklarasi, rank Gemm/MatMul/conv/pool, `axes` konstan untuk reduksi; penolakan eksplisit `Reshape allowzero`, `Gemm transA`, `AveragePool count_include_pad`, `Gelu approximate!=none`; domain non-default selalu ditolak |
| External data | `onnx_external.go` | Opt-in (`AllowExternalData` + budget positif wajib): path relatif terkandung di base dir (absolut/`..`/symlink escape ditolak sebelum alokasi), offset/length desimal konsisten byte, checksum SHA-256 terverifikasi konstan-waktu, `basepath` pengalih ditolak, tidak boleh campur inline |
| Exporter/builder | `onnx_build.go`, `onnx_export.go`, `onnx_write.go` | `NewONNXModel` + `AddNode` (mengisi GoTorchOp dari matriks, label experimental), `MarshalONNX` deterministik terurut, `ExportONNX` atomik; round-trip diuji; status mapping tetap experimental (bukan promosi supported) |
| Adapter artefak | `artifact_onnx_adapter.go` | Embedded graph only: konstruksi menolak `AllowExternalData` (locator kontrak satu berkas); capabilities artifact/tensor-readable; graph diekspos sebagai `GraphArtifactHandle` |
| Executor | `onnx_execute*.go` | `ONNXExecutor.Run` node-by-node lewat compute backend pemanggil; store nilai per-run segar, output retained milik pemanggil, `Close` terminal idempoten; negosiasi kapabilitas per backend (`NegotiateONNXCapabilities*`) membangun invokasi representatif dari bentuk/dtype graf; fallback ke referensi Pure Go internal bersifat eksplisit dan terhitung (`FallbackCount`) hanya untuk kernel yang tidak didukung backend terpilih — kegagalan runtime tidak pernah di-retry diam-diam |
| Shape inference | `onnx_execute_shape.go` (`inferOutputShape`) | Inferensi bentuk **runtime** dari tensor input aktual per aturan bentuk registry; bukan pass inferensi simbolik atas graf. Dimensi `dim_param` ter-parse sebagai −1 (`onnxUnknownDim`, `onnx_types.go:173-175`) dan executor menolak dimensi dinamis pada deklarasi yang diketahui (`validateStaticDeclaredShape`) — dynamic batch belum executable |
| Registry operator (matriks) | `operator_matrix.go` (`Operators`, versi matriks kompatibilitas 2 di `compatibility.go`) | 25 operator terpetakan ke nama operasi GoTorch (compute.* / nn.*) dengan rentang opset dan dtype — ini matriks TASK_11 untuk migrasi, **bukan** daftar yang dapat dieksekusi |
| Registry eksekusi tertutup | `onnx_registry.go` | Satu-satunya sumber kebenaran eksekusi: 18 operator (domain default saja), rentang opset, atribut tertutup, dtype, shape rule, kernel. Di luar registry = `ErrUnsupportedOperation`; tidak ada fallback senyap |

Dua registry dengan nama yang mirip adalah jebakan klasifikasi utama jalur
ini: operator bisa ada di matriks kompatibilitas (`Operators()`) tanpa bisa
dieksekusi, dan dokumentasi publik MODEL_INTEROP sudah memisahkannya
dengan benar untuk ONNX — pola yang sama wajib dipertahankan T42.1.

Kernel yang sudah ada di luar registry executable: operasi `nn`
(Linear/Gemm, Reshape, Transpose, Softmax, LogSoftmax, ConcatTime, Conv2D,
MaxPool2D, AvgPool2D, LayerNorm, GELU exact) dan op compute untuk
elemen-wise/matmul/reduce — yaitu seluruh kandidat tranche pertama
T42.1 sudah punya kernel GoTorch; yang belum ada adalah entri registry +
semantik atribut/bentuk ONNX-nya + parity test eksekusi, bukan kernel baru.

## 3. Peta operator (T42.0 butir 2–3)

**Executable hari ini (18):** Add, Sub, Mul, Div, Neg, Exp, Log, Relu,
Sigmoid, Tanh, ReduceSum, ReduceMean, MatMul (compute); QuantizeLinear,
DequantizeLinear (QDQ); DynamicQuantizeLinear, MatMulInteger, QLinearAdd
(QOperator). Batas opset per entri ada di registry; importer tetap
menolak graf di luar IR 7..10 / opset 7..22 secara keseluruhan.

**Terpetakan tetapi parse/export-only (11):** Gemm (nn.Linear; transA
ditolak validator), Reshape (allowzero ditolak), Transpose, Softmax,
LogSoftmax, Concat (hanya sumbu waktu pada matriks), Conv (2D saja),
MaxPool (2D), AveragePool (2D, count_include_pad ditolak), LayerNorm
(opset 17+), Gelu (opset 20+, approximate=none saja). Kandidat alami
T42.1 adalah persis kelompok ini — kernel GoTorch-nya sudah ada.

**Tidak terdukung (ditolak eksplisit, bukan diam-diam):** control-flow
(If/Loop/Scan), domain non-default/kustom, sparse tensor/initializer,
operator string, QOperator di luar tiga terpilih (mis. QLinearConv,
QLinearGlobalAveragePool), int4/uint4, conv/pool non-2D, concat sumbu
arbitrer, AND/OR dan operator boolean/logika lain, Gather/Scatter
famili (belum ada di matriks), operator stateful/sequence, dimensi
dinamis pada eksekusi, dan opset/IR di luar rentang importer.

**Ke IR/compiler:** graf compiler kanonik adalah DAG nilai-tertip (`src/compiler/graph.go`: `Graph` dengan `Node{Op, Inputs, Outputs, Attrs}`,
identitas stabil, tanpa simpul kontrol). Lowering `src/nncompile`
(TASK_29/TASK_33, complete) menurunkan modul `nn`/decoder terpilih ke IR
itu dengan paritas eager — tetapi graf ONNX tidak melewatinya:
`ONNXExecutor` adalah executor kedua yang berjalan node-by-node di
`src/interop`. Nama operasi pada matriks kompatibilitas (campuran
`compute.Op*` dan `nn.Op*`) juga bukan namespace `compiler.OpType`;
pemetaan ONNX→IR harus dibangun eksplisit per operator (T42.4), tidak
diasumsikan sama-sama-string. TASK_5 dan TASK_6 berheader "Planned"
meskipun baseline kodenya substansial — audit ini memverifikasi dari
kode, bukan header.

Inkonsistensi dokumentasi ditemukan: tabel dtype MODEL_INTEROP masih
menyatakan `FLOAT8E4M3FN`/`FLOAT8E5M2` unsupported/none, padahal T41.6
sudah mengadmisikannya sebagai storage uint8 dan kode matriksnya benar.
Dicatat sebagai utang dokumentasi untuk T42.5 (perbaikan satu baris
saat matriks T42.5 diterbitkan), bukan diubah diam-diam di audit ini.

## 4. Seleksi fixture dan versi (T42.0 butir 4)

Probe environment sesi ini (venv converter yang sudah ada di repo):

| Jalur | Ketersediaan terverifikasi | Seleksi untuk subtask pemiliknya |
|---|---|---|
| PyTorch → ONNX (torch 2.12.0+cpu) | `torch.onnx.export` **gagal**: paket pip `onnx` tidak terinstal di venv mana pun ("Module onnx is not installed!") untuk opset 13 maupun 18 | Fixture T42.1 dibangun dua lapis tanpa dependensi baru: graf diauthoring lewat builder/exporter GoTorch yang ada (pola `onnx_testhelpers_test.go` yang sudah mapan), dan nilai referensi dihitung dari model torch eager yang ekuivalen (bobot dibagikan sebagai konstanta test). Fixture model-zoo `.onnx` eksternal ditunda sampai keputusan instalasi paket `onnx` (supply-chain, di luar core) diambil pemilik |
| TensorFlow (2.22.0 di venv converter) | SavedModel **dapat dibuat** (save + signatures terverifikasi); frozen GraphDef via `convert_variables_to_constants_v2` **dapat dibuat** (probe: 1.081 byte, MatMul+Relu terdeteksi) | **GO bersyarat T42.2**: subset frozen GraphDef sebagai bentuk utama (variabel terlipat jadi konstanta, signature input tensor eksplisit), SavedModel sebagai bentuk kedua yang dipetakan dengan batas yang sama; tooling tetap di venv/eksternal |
| JAX/Flax (jax 0.12.1, flax 0.12.12 di venv converter) | `jax.export` **terblokir**: serialisasi Exported membutuhkan paket `flatbuffers` yang tidak terinstal; representasi jaxpr tekstual adalah format debug, bukan serialisasi | **Bersyarat**: keputusan dependensi `flatbuffers` (venv tooling saja) harus diambil sebelum T42.3 JAX dimulai; jalur terpilih bila dibuka adalah StableHLO ter-serialize dari `jax.export` |
| MLX | Tidak ada runtime MLX di environment (konsisten temuan TASK_40 T40.3: wheel tidak load di host Windows) | **NO-GO/deferred** untuk graf MLX di host ini; yang tersisa adalah konversi bobot TASK_40 apa adanya. Dibuka ulang hanya bila runtime MLX yang loadable tersedia |

Semua fixture lanjutan wajib mencatat hash, producer/version, lisensi,
dan revisi sumber mengikuti pola TASK_41/TASK_43; fixture besar opsional
diunduh, fixture kecil deterministik masuk CI biasa.

## 5. Keputusan per subtask

- **T42.1 (ONNX expansion): GO**, tranche 1 = Gemm, Reshape, Transpose,
  Softmax, LogSoftmax (kernel ada, semantik atribut terbatas, fixture
  Go-authored + referensi eager). Tranche 2 = Conv, MaxPool,
  AveragePool, LayerNorm, Gelu, Concat sumbu arbitrér — sesudah tranche 1
  membuktikan pola registry+parity-nya. Pemicu berhenti: operator yang
  semantik atributnya ternyata tidak dapat dinyatakan dalam registry
  tertutup tanpa melonggarkan validasi yang ada.
- **T42.2 (TensorFlow): GO bersyarat** pada subset frozen GraphDef di
  atas; SavedModel hanya bila subsetnya dinyatakan sama ketatnya.
  Resource/stateful/custom op tetap ditolak.
- **T42.3 (JAX/MLX): JAX bersyarat** (keputusan flatbuffers), **MLX
  NO-GO tertunda** di host ini. Jangan simpulkan dukungan dari nama
  framework.
- **T42.4 (lowering): GO sebagai desain setelah tranche 1 T42.1** —
  menurunkan himpunan executable yang ada ke IR compiler lewat tabel
  pemetaan eksplisit ONNX→compiler.OpType, memakai kembali passes dan
  registry compute, dengan `ONNXExecutor` lama dipertahankan sebagai
  jalur referensi sampai paritas lowering terbukti per operator. Tidak
  ada executor ketiga dan tidak ada penghapusan jalur lama tanpa bukti.
- **T42.5: GO** mengikuti matriks final; termasuk perbaikan baris
  FLOAT8 yang basi (§3) dan baris TASK_43 untuk kombinasi graf terverifikasi.

## 6. Ruang lingkup lanjutan yang diturunkan (bukan pekerjaan T42.0)

- **T42.1:** entri registry + validasi atribut/bentuk/dtype + eksekusi +
  parity per operator tranche; fixture Go-authored selalu-jalan dan
  referensi eager torch; perbarui matriks operator dan MODEL_INTEROP
  pada setiap promosi (parse-only tetap ditandai).
- **T42.2:** importer GraphDef protobuf (parser terbatas mengikuti pola
  `onnx_proto.go` atau reuse reader yang sama bila bentuknya kompatibel),
  pemetaan MatMul/Relu/konstanta pertama, penolakan resource/stateful.
- **T42.3:** keputusan dependensi `flatbuffers` untuk serialisasi JAX;
  MLX dibuka kembali hanya dengan runtime yang loadable.
- **T42.4:** tabel pemetaan ONNX→compiler.OpType, lowering deterministik
  dengan nama node/parameter stabil, fallback eager hanya bila eksplisit
  dilaporkan pemanggil, kegagalan sebelum mutasi state apa pun.
- **T42.5:** matriks publik format×opset×operator×dtype×dynamic-shape×
  arsitektur×backend + daftar unsupported eksak + tautan evidence TASK_43.

## 7. Bukti verifikasi T42.0

Host: Windows AMD64, Go `go1.27.4 windows/amd64`, HEAD `25a8434`.
- `go test ./src/interop/ -run ONNX -count=1` PASS pada keadaan audit;
  `go vet ./src/interop/` bersih; `gofmt -l` bersih untuk file yang diaudit.
- Inventory §2–§3 diverifikasi langsung dari sumber (file:baris pada
  registry, importer, executor, adapter, dan matriks operator), bukan
  dari dokumen publik.
- Probe environment §4: torch 2.12.0+cpu `torch.onnx.export` gagal tanpa
  paket `onnx` (opset 13 dan 18 dicoba); TensorFlow 2.22.0 SavedModel save
  dan frozen GraphDef (`convert_variables_to_constants_v2`, 1.081 byte)
  berhasil; JAX 0.12.1 `jax.export(...).serialize()` gagal tanpa
  `flatbuffers`; MLX tidak terinstal. Versi diambil dari venv converter
  repo yang terpin di TASK_40.
- Tidak ada file fixture yang dibuat di repo pada tahap ini; artefak
  probe hanya di direktori temp sesi.
