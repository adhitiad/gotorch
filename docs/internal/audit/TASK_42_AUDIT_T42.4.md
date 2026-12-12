# Audit TASK_42 T42.4 — Compiler Lowering and Execution Integration

> **Status:** T42.4 selesai 2026-12-13. Graf ONNX yang executable kini dapat
> diturunkan ke IR compiler kanonik (`src/compiler`) dan dieksekusi lewat
> `compiler.Session` — reuse, bukan executor kedua. Operator tanpa op
> compiler (QDQ/QOperator, pool, LayerNorm, Gelu) gagal lowering secara
> eksplisit sebelum eksekusi apa pun dan hanya berjalan lewat fallback
> `ONNXExecutor` bila diminta eksplisit serta dilaporkan pada report.
> **Kanonik:** TASK.md: tidak ada ID Pxx untuk T42 / TASK_42.md: T42.4 /
> Off-task: tidak ada.

## 1. Desain

Entry point baru di `src/interop/onnx_lowering.go`:

- `LowerONNXModel(model)` — prescan deterministik mengumpulkan semua
  operator di luar subset compiler (terurut unik pada report), lalu
  membangun graf: input graf menjadi placeholder sesuai urutan deklarasi,
  initializer float menjadi konstanta graph (snapshot []float64, presisi
  F32/F16/BF16→F64 eksak), tensor bentuk/axes int64 diselesaikan pada
  waktu lowering. Setiap output graf dibungkus marker `OpOutput`
  (kontrak `Session.Run` hanya mengembalikan nilai OpOutput).
- `RunCompiledONNX(ctx, model, inputs, opts)` — menurunkan, mengompilasi
  lewat `compiler.Session.Compile` (passes + memory plan + pemilihan
  kernel registry yang sama dengan jalur nncompile), menjalankan dengan
  input per ValueID, dan memetakan output OpOutput kembali ke nama ONNX.
  Output owned pemanggil; input borrowed dan tidak pernah ditutup.
- Fallback: hanya bila `ONNXLoweringOptions.AllowExecutorFallback` true.
  Report mencatat `FallbackUsed` dan `FallbackReason` (teks error lowering
  asal); tanpa opsi itu kegagalan lowering adalah error akhir. Tidak ada
  jalur senyap di kedua arah.

## 2. Pemetaan operator

Langsung satu-ke-satu ke op compiler: Add/Sub/Mul/Div, Exp/Log/Relu/
Sigmoid/Tanh, MatMul, ReduceSum/ReduceMean (→ SumAxes/MeanAxes dengan
atribut axes/keep_dims terselesaikan dari initializer konstan atau
atribut), Transpose (perm), Reshape (atribut shape eksak hasil resolusi
−1/0 pada waktu lowering), Softmax (axis), Concat (axis), Conv
(stride/padding/dilation/groups; bias dimaterialisasi ulang sebagai
konstanta [1,M,1,1] lalu Add — broadcast compiler dari belakang akan
salah sejajar untuk bias [M] pada output NCHW).

Dekomposisi terdokumentasi:

- **Neg** → Mul(x, konstanta skalar −1) (tidak ada op Neg di IR).
- **Gemm** → Transpose(B) bila transB, MatMul, Mul(alpha) bila ≠1,
  Add(beta·C) bila C hadir — aritmetika alpha/beta di float64 konstanta
  lalu dikonversi kernel ke dtype node, sama seperti jalur executor.
- **LogSoftmax** → Softmax(node) lalu Log(node): stabil karena Softmax
  backend sendiri stabil-numerik; identik secara matematis dengan
  log-sum-exp executor.
- **Identity** → elisi alias nilai (tanpa node baru).

Tidak terlowering (gagal di muka dengan daftar operator pada report):
QuantizeLinear, DequantizeLinear, DynamicQuantizeLinear, MatMulInteger,
QLinearAdd, MaxPool, AveragePool, LayerNorm, Gelu, operator di luar
registry executable, bentuk dinamis/tak terdeklarasi pada input graf,
shape Reshape yang bukan initializer konstan, dan bias Conv yang bukan
initializer. Alasannya tidak dibagi dua: subset ini memang tidak punya
op compiler (kernel executor T42.1), dan fallback eksplisit adalah
jalur yang dimaksud dokumen untuk mereka.

## 3. Bukti (`onnx_lowering_test.go`)

- `TestRunCompiledONNXParityWithExecutor`: Gemm(transB, alpha, beta,
  bias)→Softmax via compiler menghasilkan nilai sama dengan
  `ONNXExecutor` langsung; mapping nilai deterministik pada lowering
  kedua (ValueID identik per nama); `FallbackUsed=false`.
- `TestRunCompiledONNXReshapeTransposeConvChain`: rantai
  Conv(bias)→Reshape→Transpose via compiler identik dengan executor.
- `TestLowerONNXUnsupportedFailsBeforeExecution`: QLinearAdd gagal
  lowering dengan `UnsupportedOps=[QLinearAdd]` sebelum eksekusi apa
  pun; tanpa fallback tetap gagal; dengan `AllowExecutorFallback`
  berjalan lewat executor dan report mencatat fallback + alasan, dengan
  nilai output benar menurut konvensi posisional executor yang ada.
- `TestLowerONNXDynamicShapeRejected`: input berdimensi dinamis
  ditolak lowering secara eksplisit.
- Suite ONNX penuh, paket interop+quantization, vet, gofmt, race subset
  lowering, build penuh, dan validate-docs diverifikasi pada sesi ini
  (angka pastinya di laporan sesi).

## 4. Batasan

- Lowering mensyaratkan bentuk statis terdeklarasi untuk input graf
  (plan compiler membutuhkannya untuk inferensi/memori); graf dinamis
  tetap domain executor/fallback.
- Konstanta graph adalah snapshot nilai pada waktu lowering (mengikuti
  pola `ConstantParameter` nncompile): mengubah initializer model
  sesudahnya tidak mengubah graf terkompilasi — turunkan ulang.
- Failur lowering bersifat fail-fast pada operator tak terdukung pertama
  dalam urutan graf untuk errornya, tetapi daftar `UnsupportedOps` pada
  report selalu lengkap dari prescan.
- Executor ONNX lama **tidak dihapus**: ia tetap jalur eksekusi langsung
  dan jalur fallback eksplisit. Penghapusan totalnya menunggu bukti
  paritas untuk operator executor-only (pool/norm/gelu/QOps) yang saat
  ini memang belum punya op compiler.
