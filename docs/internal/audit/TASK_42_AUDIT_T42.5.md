# Audit TASK_42 T42.5 — Compatibility Documentation

> **Status:** T42.5 selesai 2026-12-13. Kanonik publik untuk
> kompatibilitas pertukaran graf kini satu panduan
> (`docs/public/guides/GRAPH_COMPATIBILITY.md`) dengan matriks format,
> operator, opset, dtype, dynamic-shape, arsitektur, dan backend;
> panduan migrasi/konversi dan daftar kasus tak terdukung yang eksak
> per format; serta indeks bukti yang menautkan setiap klaim ke test
> dan audit TASK_42/TASK_43. Status parse, map, execute, parity, dan
> lowering dicatat terpisah per baris — tidak ada level tunggal.
> **Kanonik:** TASK.md: tidak ada ID Pxx untuk T42 / TASK_42.md: T42.5 /
> Off-task: tidak ada.

## 1. Isi yang diterbitkan

`docs/public/guides/GRAPH_COMPATIBILITY.md` kini menjadi halaman
kanonik untuk batas pertukaran graf TASK_42, ditautkan dari
`MODEL_INTEROP.md` (sub-bab "Graph exchange across frameworks" dan
indeks `docs/public/README.md`):

- **Matriks format**: ONNX protobuf, TensorFlow GraphDef beku,
  TensorFlow SavedModel beku, JAX/Flax teks StableHLO, MLX
  (NO-GO dinyatakan eksplisit) — masing-masing dengan producer/version
  terpin, API parse, batas, target map, dan status dinamis.
- **Matriks operator/opset**: registry eksekusi tertutup ONNX
  dikelompokkan compute-kernel (20), executor-kernel (8:
  Gemm/LogSoftmax/MaxPool/AveragePool/LayerNorm/Gelu/
  ReduceMax/ReduceMin), QDQ/QOperator (5) — total 33; tabel
  opset/dtype per operator tetap kanonik di `MODEL_INTEROP.md`.
  Subset lowering compiler (20 op + dekomposisi Neg/Gemm/
  LogSoftmax) dinyatakan terpisah dari subset eksekusi.
- **Matriks subset TensorFlow dan StableHLO** per operator dengan
  catatan translasi (layout NHWC↔NCHW, broadcast, padding, elisi
  Identity, inlining call).
- **Matriks dtype** per format (parse vs execute-gated).
- **Matriks dynamic-shape** per jalur (parse/execute/lowering).
- **Matriks arsitektur dan backend**: klaim arsitektur berbasis
  operator (bukan nama framework); backend Pure Go referensi
  wajib, backend compute lain via negosiasi kapabilitas dengan
  fallback eksplisit terhitung, kernel executor backend-independent,
  jalur `compiler.Session` untuk subset statis.

## 2. Migrasi/konversi dan kasus tak terdukung

Panduan konversi per format (ONNX dengan opt-in external data;
TensorFlow dengan langkah freeze di luar core; JAX/Flax dengan
langkah ekspor teks dan urutan flattening parameter pytree; MLX
tanpa jalur yang dinyatakan), perbedaan graf-vs-bobot (konversi
checkpoint TASK_40 tidak mengimpor graf), dan semantik fallback
lowering yang tidak pernah diam-diam.

Daftar kasus tak terdukung yang eksak per format ditulis dari
audit T42.1–T42.4 dan perilaku kode saat ini, termasuk: domain
non-default dan opset/IR di luar rentang ONNX; op di luar registry
tertutup; `Gemm transA`, `allowzero`, `count_include_pad`,
`approximate` non-none, `auto_pad` non-NOTSET, pads conv
asimetris, int4/uint4; untuk TF: seluruh permukaan stateful/
resource/partitioned-call, port ≠ 0, dtype string/complex/
quantized, SAME asimetris, shape Reshape non-konstan; untuk
StableHLO: dimensi dinamis, op di luar tabel, dot_general
non-segment, conv bergrup/transposed, reduce_window non-maximum,
init reduce non-konstan eksak; MLX seluruhnya pada host ini.

## 3. Tautan bukti (TASK_43) dan anti-drift

Setiap keluarga klaim pada panduan menunjuk bukti pastinya:
nama test Go dan direktori fixture terpin
(`testdata/tensorflow-graph/`, `testdata/jax-stablehlo/`) serta
audit T42.0–T42.4. Record mesin TASK_43 (`compatibility_matrix.go`)
saat ini hanya memuat baris TASK_41; record format graf menyusul
pada T43.1 (korpus) dan promosi level pada T43.4 — panduan ini
tidak mengklaim record tersebut ada.

Anti-drift ditegakkan oleh `TestGraphExchangeDocsMatchRegistries`
(`src/interop/graph_exchange_docs_test.go`): test membaca panduan
dan `MODEL_INTEROP.md` dan gagal bila operator dari registry
eksekusi tertutup (`ExecutableOperators()`), subset
`tfSupportedOps`, daftar subset StableHLO, himpunan lowerable
(`onnxOpLowerable`), pernyataan NO-GO MLX, atau baris tabel
Max/Min/ReduceMax/ReduceMin di `MODEL_INTEROP.md` hilang dari
dokumentasi. Menambah operator ke registry mana pun tanpa baris
dokumentasi karenanya menggagalkan CI.

Temuan drift yang diperbaiki oleh subtask ini:

- Tabel operator `MODEL_INTEROP.md` belum memuat
  Max/Min/ReduceMax/ReduceMin (ditambah pada T42.3) — empat baris
  ditambahkan dan enumerasi kontrak eksekusi diselaraskan.
- `KNOWN_LIMITATIONS.md` masih menyatakan graf dinamis ditolak
  untuk eksekusi ONNX — dikoreksi menjadi: dimensi simbolik
  dieksekusi via inferensi bentuk runtime di executor, ditolak
  hanya pada lowering compiler.
- Enumerasi operator tanpa op compiler pada `MODEL_INTEROP.md`
  dilengkapi Max/Min/ReduceMax/ReduceMin.

## 4. Verifikasi

- `TestGraphExchangeDocsMatchRegistries` hijau (setelah perbaikan
  penyebutan nama op StableHLO penuh pada panduan — kegagalan awal
  test adalah bukti mekanisme anti-drift bekerja).
- Suite `src/interop` + `src/quantization`, vet, race subset
  T42.2/T42.3, dan build penuh hijau pada sesi ini.
- `validate-docs.ps1`: tidak ada temuan pada file yang diubah;
  kegagalan validator yang tersisa adalah trailing-whitespace pada
  LICENSE di venv lokal yang di-ignore git (lingkungan sesi,
  bukan perubahan ini) — sama seperti sesi T42.2/T42.3.

## 5. Batasan yang dinyatakan

- Matriks backend: bukti paritas fixture diukur pada windows/amd64;
  cakupan Linux adalah build/test CI repo, bukan paritas fixture
  per-platform — tidak ada klaim performa pada matriks ini.
- Klaim arsitektur tetap berbasis operator; assembly model
  decoder-only dari checkpoint adalah kontrak TASK_32/TASK_29,
  bukan klaim subtask ini.
- Promosi support-level mesin TASK_43 untuk format graf adalah
  pekerjaan T43.1/T43.4; panduan ini memakai jangkar bukti test/
  audit secara eksplisit sebagai gantinya.
