# Audit TASK_42 T42.3 — JAX/Flax and MLX Graph/Model Exchange

> **Status:** T42.3 selesai 2026-12-13 untuk jalur JAX/Flax yang
> dinyatakan (teks StableHLO); MLX dinyatakan **NO-GO/deferred** pada
> host ini dengan bukti (tidak ada runtime yang loadable). Graf JAX
> dan Flax pada subset yang dinyatakan terkonversi ke `ONNXModel`
> GoTorch kanonik dengan paritas eager; tidak ada executor JAX kedua
> dan tidak ada dependensi JAX/FlatBuffers/Python di core.
> **Kanonik:** TASK.md: tidak ada ID Pxx untuk T42 / TASK_42.md: T42.3 /
> Off-task: tidak ada.

## 1. Keputusan gerbang

Audit T42.0 membuka T42.3 bersyarat pada keputusan dependensi
`flatbuffers` dengan jalur terpilih "StableHLO ter-serialize dari
`jax.export`". Probe sesi ini (JAX 0.12.1, Flax 0.12.12 di venv
converter) menunjukkan resolusi yang lebih baik tanpa dependensi
baru sama sekali:

- `jax.export.export(...).serialize()` tetap gagal tanpa paket
  `flatbuffers` (terkonfirmasi ulang pada sesi ini).
- `jax.jit(fn).lower(...).as_text("stablehlo")` menghasilkan modul
  StableHLO tekstual — bentuk serialisasi kanonik MLIR yang sama
  isinya, dapat didiff, dan cocok sebagai fixture yang dipin di CI.

Keputusan: **jalur ekspor JAX yang dinyatakan adalah teks StableHLO
dari `jax.jit(...).lower(...).as_text("stablehlo")`**; paket
`flatbuffers` tidak diinstal dan jalur biner `jax.export` tidak
diklaim. Biaya yang diterima: parser teks MLIR subset ditulis di
core (lexer + parser op-per-op, dibatasi `ONNXLimits` yang sama
dengan importer ONNX). MLX: venv `mlx-checkpoint-converter` tidak
mengandung modul `mlx` yang dapat diimpor pada host Windows x86_64
ini (`ModuleNotFoundError` terkonfirmasi pada sesi ini), konsisten
dengan NO-GO T42.0/TASK_40. Behavior platform MLX karenanya tidak
menyentuh core portabel sama sekali; jalur ini dibuka kembali hanya
dengan runtime yang loadable.

## 2. Subset yang diterima

Satu modul StableHLO berisi `func.func`; fungsi publik yang dipilih
menjadi entry (nama eksplisit, lalu publik `main`, lalu publik
pertama). Pemanggilan fungsi privat (`call @relu` dsb.) di-inline
rekursif saat konversi (batas kedalaman `MaxDepth`); fungsi yang
tidak tercapai tidak diurai penuh. Bentuk input/output wajib statis
(dimensi `?`/`*` ditolak eksplisit) — graf batch-dinamis ala TF
bukan bagian subset ini.

Operator StableHLO dan pemetaannya:

| StableHLO | ONNX hasil konversi |
|---|---|
| `stablehlo.constant` (dense numerik bersarang, skalar, hex `"0x..."`, hex skalar) | initializer (diteruskan sebagai Const model) |
| `add/subtract/multiply/divide/maximum/minimum` | Add/Sub/Mul/Div/Max/Min |
| `exponential/log/tanh/sqrt/negate` | Exp/Log/Tanh/Sqrt/Neg |
| `dot_general` (batching prefix identitas + contracting = dimensi matriks terakhir/pertama, tepat satu dimensi bebas per sisi) | MatMul (rank-2 dan batched) |
| `broadcast_in_dim` | elisi identitas, atau Reshape penempatan dimensi + Mul(ones(result shape)) — dekomposisi karena ONNX Expand tidak tersedia di executor |
| `reshape` | Reshape dengan initializer shape dari tipe hasil |
| `transpose` (dims eksplisit atau bawaan terbalik) | Transpose perm |
| `concatenate` | Concat axis |
| `reduce` applies add/maximum/minimum (init skalar konstan 0/−inf/+inf wajib) | ReduceSum/ReduceMax/ReduceMin |
| `convolution` (dim_numbers 2D umum, groups=1, reverse=false, lhs_dilate=1, pads simetris) | permutasi layout ke NCHW (Transpose; filter konstan float dipermutasi sebagai initializer) + Conv + permutasi balik |
| `reduce_window` generik, reducer `maximum` saja, rank-4 | MaxPool NHWC→NCHW dengan Transpose pendamping; window/strides/dilations/padding diambil dari props generik |

Di luar subset (ditolak eksplisit dengan nama operator): `sine` dan
semua op tak dikenal lain, `slice`, `compare`, `select`, `gather`,
`scatter`, `convert`, control-flow (`while`/`if`), `custom_call`,
dot_general non-segment (contracting bukan dimensi matriks
terakhir/pertama, dimensi bebas ≠ 1 per sisi), convolution
transposed/bergrup/pads asimetris, reduce_window reducer selain
maximum dan non-rank-4, bentuk dinamis.

Dtype elemen yang dipetakan dari teks tipe: f32/f64/f16/bf16,
i1→Bool, i8/ui8, i16/ui16, i32/ui32, i64/ui64. Registry ONNX
membatasi operator hasil konversi pada float32/float64 (pola yang
sama dengan op lain) — tensor int hanya lewat sebagai
initializer/axes, bukan input komputasi operator baru.

## 3. Penambahan registry ONNX (pendukung)

Pemetaan membutuhkan empat op ONNX yang sebelumnya tidak ada di
registry eksekusi tertutup — ditambahkan mengikuti pola tranche
T42.1 dalam perubahan yang sama:

- **Max/Min**: entri compute (`compute.OpMax`/`OpMin` sudah ada di
  backend compute) dengan aturan broadcast; subset menerima tepat
  dua input (bentuk variadik ONNX penuh tidak diklaim).
- **ReduceMax/ReduceMin**: kernel executor baru
  (`onnx_execute_reduce_extreme.go`, pola tranche-2) dengan sumbu
  dari input konstan int64, keepdims, dan identitas −inf/+inf;
  entri matriks kompatibilitas (`operator_matrix.go`) dan audit
  `TestCompatibilityAuditOperatorMatrix` diperbarui seiring.

Konsekuensi lowering T42.4: Max/Min/ReduceMax/ReduceMin tidak punya
op compiler, sehingga graf hasil konversi yang memuatnya gagal
lowering di prescan dan hanya berjalan lewat fallback executor
eksplisit terlaporkan (diuji untuk MLP). Ini batas yang dinyatakan,
bukan jalur senyap.

## 4. Layout, parameter, dan reuse TASK_39/TASK_40

- **Layout** dinyatakan per operator di atas: convolution memakai
  `dim_numbers` dari teks itu sendiri (label b/f/i/o dan dimensi
  spasial numerik), bukan tebakan NHWC; reduce_window rank-4
  ditafsirkan sebagai pooling NHWC — semantik ruang nama JAX
  (`lax.reduce_window` pada array channels-last dari conv Flax/JAX),
  dinyatakan sebagai batasan subset. Konvensi NHWC pada
  `convolution` fixture diturunkan dari label teks, bukan default.
- **Parameter**: daun pytree yang tertangkap sebagai konstanta
  (`stablehlo.constant`) menjadi initializer dengan nama nilai SSA;
  daun yang diteruskan sebagai argumen fungsi (`jax.jit` dengan
  params sebagai argumen) menjadi input graf berurutan posisi
  flattening JAX — pemetaan posisi ini dinyatakan eksplisit,
  mengikuti kontrak flattening pytree JAX. Konversi checkpoint
  sebagai formatnya sendiri tetap milik TASK_40 (bobot TASK_40
  dapat dipakai sebagai nilai input/initializer, tetapi konversi
  format checkpoint tidak diklaim oleh subtask ini); wadah tensor
  bersama TASK_39 dipakai lewat jalur initializer `ONNXModel` yang
  sama seperti T42.2, tanpa loader baru.
- **Fused operators**: tidak diklaim sebagai fused. Pola JAX yang
  terdekomposisi oleh lowering JAX sendiri (relu menjadi
  `call @relu` berisi maximum+broadcast nol; softmax menjadi
  reduce/subtract/exponential/reduce/log) dipetakan apa adanya
  per-op setelah inlining; softmax/log-softmax JAX karenanya
  bekerja melalui ReduceMax/ReduceSum/Exp/Log eksplisit, terbukti
  pada fixture `log_softmax`.
- **Positional encoding** tidak muncul sebagai konstruksi khusus
  pada subset ini: pada graf JAX ia terdekomposisi menjadi
  operasi tensor biasa (add/transpose/concat) yang sudah terpetakan.
  Tidak ada klaim arsitektur di luar operator yang dinyatakan.

## 5. Kepemilikan

API publik mengikuti kontrak 02-tensor-memory.md:
`ParseStableHLO`/`ImportStableHLOFile` meminjam `data` berkas selama
panggilan; model hasil owned pemanggil (wajib `Close`). Konstanta
hasil materialisasi parse dimiliki konverter sampai akhir konversi
dan ditutup di semua jalur keluar; initializer model adalah salinan
(`SetInitializer`) sehingga tidak bergantung pada lifetime teks
sumber. Model konversi parsial ditutup wrapper pada error.

## 6. Bukti (`stablehlo_convert_test.go`, fixture `testdata/jax-stablehlo/`)

Fixture teks diproduksi di sesi ini dengan venv JAX di atas;
nilai referensi adalah keluaran eager JAX/Flax pada input yang sama
(`expected.json`: flat + bentuk per fixture).

- Paritas executor: `mlp` (dot_general+add+relu inline), `cnn`
  (convolution NHWC SAME + bias broadcast + relu + reduce_window
  max pool), `log_softmax` (reduce max/sum + exp/log setelah
  inline), `misc` (tanh·exp + reduce-sum keepdims via broadcast),
  `shapes` (transpose/reshape/broadcast/concat), `bmm` (matmul
  batched 3×2×4 · 3×4×5), `flax_mlp` (dua Dense Flax), `flax_cnn`
  (Conv+max_pool Flax).
- `TestStableHLOMLPReportsExecutorFallbackWhenLowered`: graf MLP
  memuat Max → lowering tanpa fallback gagal; dengan
  `AllowExecutorFallback` berjalan dan report menamai `Max` pada
  `UnsupportedOps` serta `FallbackUsed=true`, dengan paritas.
- `TestStableHLOUnsupportedSineRejected`: `stablehlo.sine` ditolak
  `ErrUnsupportedOperation` dengan nama operator.
- `TestStableHLODynamicShapeRejected`: tipe `tensor<?x8xf32>` pada
  entry ditolak eksplisit.
- `TestStableHLOMalformedAndLimits`: teks terpotong dan limit file
  kecil gagal dengan tipe error yang benar; injeksi byte-flip
  deterministik tidak pernah panic.
- Registry baru: `TestONNXExecutorMaxMinElementwise`,
  `TestONNXExecutorReduceMaxMin` (paritas independen termasuk
  keepdims multi-sumbu).

## 7. Batasan

- Hanya bentuk statis; hanya satu hasil per fungsi terpanggil
  (entry boleh banyak hasil); hanya modul berisi `func.func`.
- Broadcast didekomposisi via Mul(ones) — materialisasi penuh
  bentuk hasil sesuai batas elemen validator; graf broadcast
  sangat besar tunduk pada `MaxElements` yang sama.
- Reduce subset mensyaratkan init skalar konstan yang eksak
  (0/−inf/+inf); reduce dengan init hasil komputasi ditolak.
- Precision/dimensi atribut lain pada dot_general/convolution
  selain yang dinyatakan ditolak, tidak diabaikan diam-diam.
- MLX tidak terkonversi dalam bentuk apa pun pada milestone ini.
- Record matriks kompatibilitas TASK_43 untuk format ini menyusul
  pada T42.5 bersama matriks publik lainnya (klaim di sini hanya
  pada bukti test di atas).
