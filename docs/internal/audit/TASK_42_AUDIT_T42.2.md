# Audit TASK_42 T42.2 — TensorFlow Graph Export/Import Boundary

> **Status:** T42.2 selesai 2026-12-13. Subset beku TensorFlow (GraphDef
> beku dan SavedModel yang meta-grafnya beku) dapat diimpor ke
> `ONNXModel` GoTorch dan dieksekusi oleh `ONNXExecutor` yang ada —
> tidak ada executor TF kedua dan tidak ada dependensi TF/Python di
> core. Graf stateful/resource/control-flow ditolak eksplisit pada
> prescan sebelum eksekusi apa pun.
> **Kanonik:** TASK.md: tidak ada ID Pxx untuk T42 / TASK_42.md: T42.2 /
> Off-task: tidak ada.

## 1. Subset yang diterima

Input yang diterima adalah graf TensorFlow yang **sudah beku** oleh
tooling TF di luar core (variabel terlipat menjadi Const), dalam dua
wadah:

- **GraphDef polos** (`ParseTFGraphDef`, `ImportTFFrozenGraph`): bytes
  `tensorflow.GraphDef`. Output default disimpulkan sebagai sink graf
  dalam urutan node; pemanggil dapat menamai output secara eksplisit
  (referensi `"name:port"`, hanya port 0).
- **SavedModel beku** (`ParseTFSavedModel`, `ImportTFSavedModel`):
  bytes `saved_model.pb` / direktori SavedModel. Meta-graph dipilih
  berdasarkan signature: nama eksplisit pemanggil, lalu
  `serving_default`, lalu `default`, lalu satu-satunya signature
  non-init. Hanya meta-graph terpilih yang GraphDef-nya diurai.
  Kunci input/output signature menjadi nama nilai ONNX (rename);
  `TFSignatureInfo` mengembalikan nama tensor, dtype, dan bentuk
  deklaratif signature terpilih.

Operator TF dalam subset: Placeholder, Const, Identity, NoOp, MatMul,
BiasAdd, Add/AddV2, Sub, Mul, Div, Neg, Exp, Log, Relu, Sigmoid, Tanh,
Conv2D, MaxPool, AvgPool, Softmax, LogSoftmax, Reshape, Transpose,
ReduceMean, ReduceSum. Operator lain di mana pun dalam graf — termasuk
branch mati — menolak seluruh graf pada prescan dengan daftar operator
terurut (pesan menamai `StatefulPartitionedCall` secara khusus bila
hadir, dengan arahan mengekspor GraphDef beku). Ini mencakup
`VarHandleOp`, `ReadVariableOp`, `PartitionedCall`, control-flow
(`If`, `While`), dan custom op.

Dtype yang dipetakan dari `tensorflow.DataType`:
FLOAT→Float32, DOUBLE→Float64, INT32, UINT8, INT16, INT8, INT64, BOOL,
BFLOAT16, HALF→Float16, UINT16, UINT32, UINT64. String, complex,
quantized, resource, dan variant ditolak. TensorProto dibaca dari
`tensor_content` maupun repeated field (`float_val`, `double_val`,
`int_val`, `int64_val`, `bool_val`, `half_val`, `uint32_val`,
`uint64_val`) dengan kesesuaian jumlah elemen terhadap bentuk.

## 2. Semantik translasi TF → ONNX

Konverter (`tensorflow_convert*.go`) menghasilkan `ONNXModel`
GoTorch kanonik yang dapat dieksekusi `ONNXExecutor` dan — bila
bentuknya statis — diturunkan lagi ke IR compiler oleh jalur T42.4.
Tidak ada runtime TensorFlow yang ditanam.

- **Layout**: ONNX GoTorch adalah NCHW. Conv2D/MaxPool/AvgPool/BiasAdd
  berformat TF NHWC (default) dibungkus Transpose NHWC→NCHW dan
  sebaliknya; filter NHWC `[kh,kw,inC,outC]` dipermutasi menjadi
  `[outC,inC,kh,kw]` pada waktu konversi. Format NCHW lolos langsung.
  Atribut spasial TF berformat 4 elemen `[1,h,w,1]` dinormalisasi ke
  pasangan `[h,w]` (entri batch/channel selain 1 ditolak).
- **Padding**: `VALID` → pads nol; `SAME` dihitung menjadi pads eksplisit
  dari dimensi spasial input terdeklarasi. `SAME` asimetris (mis.
  kernel genap) ditolak eksplisit karena kernel conv executor
  mensyaratkan pads simetris; dimensi spasial tak terdeklarasi juga
  ditolak pada titik ini.
- **BiasAdd**: NHWC memakai broadcast trailing Add apa adanya ([C]
  selaras dengan channel terakhir); NCHW dimaterialisasi ulang menjadi
  `[1,C,1,1]` (initializer bila bias Const, node Reshape bila bukan).
- **Identity selalu dielisi** (op Identity ONNX tidak terdaftar pada
  builder GoTorch): rename output signature dipropagasi mundur
  melewati rantai Identity ke node penghasil, sehingga nilai final
  tetap bernama nama signature. Identity atas Placeholder yang
  di-rename berbeda oleh signature tidak dapat dinyatakan dan gagal
  validasi akhir secara eksplisit.
- **MatMul** `transpose_a/transpose_b` menjadi node Transpose swap dua
  sumbu terakhir (semantik batched TF sama).
- **Reshape** mensyaratkan input shape berupa Const int64 (semantik
  0 = copy dari input sama dengan ONNX opset 13 allowzero=0).
- **ReduceMean/ReduceSum** meneruskan input axes konstanta dan attr
  keep_dims; **Softmax/LogSoftmax** meneruskan axis (default −1).
- **Kontrol dependensi** (`^name`) dibuang: graf beku subset ini murni
  dataflow, dependensi kontrol tidak membawa nilai.
- **Device attr** NodeDef dibaca terbatas dan diabaikan: subset adalah
  CPU; graf hasil ekspor GPU tetap dikonversi sebagai graf CPU murni.
- **Bentuk dinamis**: Placeholder dengan dimensi −1 diterima sebagai
  input tak bertanda (rank terlacak internal untuk konversi spasial),
  bentuk output hanya dideklarasikan known bila semua dimensi statis.
  Eksekusi bentuk dinamis adalah domain executor; lowering compiler
  T42.4 tetap menolaknya secara eksplisit (diuji).

## 3. Parser dan kepemilikan

Parser protobuf GraphDef/SavedModel/TensorProto ditulis di atas
`pbReader` yang sama dengan importer ONNX dan memakai budget
`ONNXLimits` yang sama (ukuran file/pesan, jumlah node/attr/dimensi/
elemen, panjang string, kedalaman). Nomor field dipin dari descriptor
resmi TF 2.22 (`tensorflow.GraphDef`, `NodeDef`, `AttrValue`,
`TensorProto`, `SavedModel`, `MetaGraphDef`, `SignatureDef`,
`TensorInfo`).

- **Materialisasi lazy**: TensorProto terurai disimpan sebagai data;
  tensor dibangun hanya saat konverter membutuhkannya. Const mati
  yang dtype-nya di luar subset karenanya tidak menggagalkan graf
  sehat, dan prescan operator berjalan lebih dulu. Semua tensor
  hasil materialisasi parse ditutup tepat satu kali oleh pemilik
  graf parse (jalur sukses: setelah initializer disalin model;
  jalur error: cleanup parser/konverter), dan model hasil konversi
  parsial ditutup oleh wrapper `convertTFGraph` pada error.
- **Kepemilikan API publik** (kontrak 02-tensor-memory.md):
  `ParseTFGraphDef`/`ParseTFSavedModel` meminjam `data` selama
  panggilan dan tidak pernah menutupnya; model hasil adalah owned
  pemanggil (wajib `Close`); `TFSignatureInfo` adalah metadata nilai
  murni. `SetInitializer` menyalin tensor, sehingga model tidak
  bergantung pada lifetime bytes input.

## 4. Bukti (`tensorflow_convert_test.go`, fixture `testdata/tensorflow-graph/`)

Fixture biner diproduksi di sesi ini dengan venv
`tools/tensorflow-checkpoint-converter` (TensorFlow 2.22.0) dari
graf fungsi berkontanta tertangkap yang dibekukan dengan
`convert_variables_to_constants_v2`. Nilai referensi adalah output
eager TF pada input yang sama (`expected.json`), bukan keluaran
GoTorch. Catatan kejujuran fixture: `tf.saved_model.save` biasa selalu
membungkus graf dalam `PartitionedCall`/`StatefulPartitionedCall`
sehingga tidak pernah masuk subset; fixture SavedModel beku karenanya
merakit proto SavedModel secara manual di sekitar GraphDef MLP beku
yang sama dengan signature `serving_default`, sedangkan fixture tak
beku adalah keluaran `tf.saved_model.save` asli dari modul bervariabel.

- `TestTFGraphDefMLPFrozenParity`: MLP beku (MatMul→Add→Relu→MatMul→Add,
  batch dinamis) tereksekusi via executor dengan paritas terhadap
  eager TF; output disimpulkan sebagai sink. Lowering T42.4 atas graf
  dinamis yang sama ditolak eksplisit.
- `TestTFGraphDefMLPStaticBatchCompilesAndMatches`: fixture statis
  (2,8) direndahkan ke IR compiler tanpa fallback dan paritas terhadap
  eager TF — rantai TF→ONNXModel→compiler utuh.
- `TestTFGraphDefConvFrozenParity`: CNN NHWC (Conv2D SAME + BiasAdd +
  Relu + MaxPool VALID) via transposisi ke NCHW dan kembali, paritas
  terhadap eager TF pada bentuk NHWC [1,2,2,2].
- `TestTFSavedModelFrozenParity`: signature `serving_default`
  terpilih; input `x` dan output `output_0` (rename menembus elisi
  Identity di ujung graf) cocok dengan signature dan paritas eager.
- `TestTFSavedModelUnfrozenRejected`: SavedModel bervariabel asli
  ditolak `ErrUnsupportedOperation` dengan nama operator stateful.
- `TestTFGraphDefUnsupportedErfRejected`: graf Erf beku ditolak dengan
  nama operator.
- `TestTFGraphDefMalformedAndLimits`, `TestTFGraphDefCorruptInputsDoNotPanic`:
  bytes terpotong, limit file diperkecil, dan injeksi korupsi
  deterministik tidak pernah panic.
- `TestTFGraphDefExplicitOutputSelection`: penamaan output eksplisit
  `"add_1:0"` memilih nilai tengah graf.

## 5. Batasan

- Hanya graf beku: SavedModel hasil `tf.saved_model.save` standar
  (partitioned call + variabel resource) selalu ditolak; alur yang
  didukung adalah ekspor GraphDef beku (atau SavedModel yang
  meta-grafnya sudah beku) oleh tooling TF di luar core.
- Control flow TF, op multi-output (port selain 0), sparse/composite
  TensorInfo, dan dtype string/complex/quantized tidak didukung.
- Padding SAME asimetris dan dimensi spasial input tak terdeklarasi
  untuk Conv/Pool ditolak; filter conv float selain F32/F64 tidak
  dapat dipermutasi untuk layout NHWC dan ditolak.
- Bentuk output hanya dideklarasikan known bila statis penuh; graf
  batch dinamis tidak dapat direndahkan ke compiler (executor-only),
  sesuai batas T42.4.
- Graf dengan operator tak terdukung di branch mati tetap ditolak
  utuh (konservatif, tanpa pruning).
