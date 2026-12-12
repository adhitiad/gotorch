# Audit TASK_42 T42.1 — ONNX Operator Expansion Tranche 1

> **Status:** T42.1 tranche 1 selesai 2026-12-13. Gemm, Reshape,
> Transpose, Softmax, dan LogSoftmax kini executable lewat registry
> tertutup dengan parity terhadap formula independen di test. Tranche 2
> (Concat arbitrér, Conv, MaxPool, AveragePool, LayerNorm, Gelu) tetap
> parse-only sesuai keputusan audit T42.0 §5 dan bukan klaim sesi ini.
> **Kanonik:** TASK.md: tidak ada ID Pxx untuk T42 / TASK_42.md: T42.1 /
> Off-task: tidak ada.

## 1. Yang ditambahkan ke registry executable

| Operator | Opset min | Jalur eksekusi | Semantik terikat |
|---|---|---|---|
| Gemm | 11 | Kernel executor baru (`ONNXKernelExecutorOp`, `onnx.gemm`) | Rank-2; `transA` harus 0 (ditolak validator impor dan executor); `transB` 0/1; `alpha`/`beta` float default 1; C broadcast ke [M,N]; akumulasi float64 |
| Reshape | 13 | Compute `OpReshape` (jalur khusus `ONNXShapeReshape`) | Shape dari input int64; `allowzero` wajib 0/absen (0 menyalin dimensi input pada indeks sama); tepat satu −1 terinferensi; jumlah elemen cocok diverifikasi |
| Transpose | 13 | Compute `OpTranspose` (jalur khusus `ONNXShapeTranspose`) | `perm` dari atribut ints (divalidasi permutasi), default terbalik |
| Softmax | 11 | Compute `OpSoftmax` (jalur khusus axis) | Atribut `axis` default −1 diteruskan sebagai `KernelSpec.Axes`; kernel backend stabil numerik |
| LogSoftmax | 11 | Kernel executor baru (`onnx.log_softmax`) | Log-sum-exp stabil di sepanjang axis; tidak ada op compute LogSoftmax sehingga diimplementasikan di executor mengikuti pola QOperator |

Dispatch: `ONNXKernelExecutorOp` baru ditangani backend-independen pada
negosiasi kapabilitas (kelompok yang sama dengan QDQ/QOperator);
Transpose/Reshape/Softmax adalah kernel compute sehingga negosiasi
membangun invokasi sintetis yang representatif (perm/axis diteruskan ke
`KernelSpec.Axes`, shape Reshape diselesaikan dari initializer konstan
dengan helper yang sama dengan jalur executor). Validator impor yang
sudah ada (rank Gemm, transA, allowzero) tetap gerbang pertama; executor
memeriksa ulang secara defensif untuk model hasil builder.

## 2. Bukti parity (`onnx_execute_tranche1_test.go`)

Semua ekspektasi dihitung manual di test (loop matematika langsung),
bukan lewat operasi GoTorch yang sama dengan jalur executor:

- Gemm dasar 2×2 eksak; Gemm transB+alpha+beta+bias terverifikasi nilai
  per elemen; Gemm transA=1 ditolak `ErrUnsupportedOperation`; dtype
  int32 ditolak registry (`ErrUnsupportedDType`).
- Reshape: inferensi −1, semantik salin-dimensi 0, dan penolakan jumlah
  elemen tidak cocok.
- Transpose: permutasi [1,0] atas nilai terindeks lawan manual.
- Softmax/LogSoftmax: ekspektasi exp/log-sum-exp dihitung dengan `math`
  di test untuk axis eksplisit dan default.
- Round-trip: model Gemm→Softmax dimarshal, di-parse ulang, dieksekusi —
  hasil identik dengan eksekusi langsung; negosiasi terhadap backend
  referensi melaporkan fully-capable. Test lama yang memakai Gemm sebagai
  contoh operator non-registry kini memakai Conv (masih parse-only).
- Seluruh suite ONNX (`go test ./src/interop/ -run ONNX`) hijau sesudah
  perubahan; paket quantization/interop penuh, vet, gofmt, dan
  `validate-docs.ps1` (tanpa error terkait) diverifikasi pada sesi ini.
  Fixture graf dibangun lewat builder GoTorch yang ada (pola
  `onnx_testhelpers`) sesuai seleksi T42.0 §4 — paket pip `onnx` tidak
  tersedia di environment dan tidak ditambahkan.

## 3. Batasan yang tersisa dalam T42.1

- Tranche 2 (Concat sumbu arbitrér, Conv 2D, MaxPool, AveragePool,
  LayerNorm, Gelu) tetap parse/export-only sampai entri registry +
  parity eksekusinya masing-masing; dokumen ini tidak mempromosikannya.
- Dimensi dinamis tetap non-executable (executor menolak deklarasi
  dinamis); negosiasi membutuhkan bentuk intermediate terdeklarasi
  (value_info) untuk operator compute — keterbatasan negosiasi yang
  sudah ada, dicatat apa adanya.
- Gemm dibatasi rank-2 mengikuti matriks kompatibilitas yang ada;
  batched Gemm bukan bagian tranche ini.
