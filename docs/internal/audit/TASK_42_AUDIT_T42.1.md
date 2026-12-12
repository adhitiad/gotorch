# Audit TASK_42 T42.1 — ONNX Operator Expansion Tranche 1

> **Status:** T42.1 selesai 2026-12-13 (tranche 1 + tranche 2). Gemm,
> Reshape, Transpose, Softmax, LogSoftmax, Concat, Conv, MaxPool,
> AveragePool, LayerNorm, dan Gelu kini executable lewat registry
> tertutup dengan parity terhadap formula independen di test. Seluruh
> operator float pada matriks kompatibilitas kini executable pada
> opset/dtype terdeklarasinya; di luar registry tetap ditolak eksplisit.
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
  LayerNorm, Gelu) semula tetap parse/export-only pada tranche 1; ia
  kemudian didaratkan pada sesi lanjutan — lihat §4. (Paragraf ini
  dipertahankan sebagai catatan historis urutan pengerjaan.)
- Dimensi dinamis tetap non-executable (executor menolak deklarasi
  dinamis); negosiasi membutuhkan bentuk intermediate terdeklarasi
  (value_info) untuk operator compute — keterbatasan negosiasi yang
  sudah ada, dicatat apa adanya.
- Gemm dibatasi rank-2 mengikuti matriks kompatibilitas yang ada;
  batched Gemm bukan bagian tranche ini.

## 4. Tranche 2 (Concat, Conv, MaxPool, AveragePool, LayerNorm, Gelu)

Sesi lanjutan 2026-12-13 menutup sisa T42.1 sesuai keputusan T42.0 §5:

- **Concat** (opset 11+): kernel compute `OpConcat` dengan shape rule
  baru; axis arbitrér (termasuk negatif), dimensi selain axis harus sama,
  jumlah elemen output dijaga batas executor.
- **Conv** (11+): kernel compute `OpConv2D` (NCHW, grup) dengan bias
  ditambahkan executor setelah kernel (kontrak kernel compute memang
  tidak menyertakan bias). Subset eksplisit: `auto_pad` harus
  NOTSET/absen dan `pads` harus simetris per dimensi spasial — pads
  asimetris ditolak `ErrUnsupportedOperation` dengan pesan jelas, bukan
  dibulatkan diam-diam. `kernel_shape` bila dinyatakan dicocokkan
  dengan bobot.
- **MaxPool/AveragePool** (11+): kernel executor dengan geometri bersama
  (kernel_shape wajib, pads/strides/dilations, ceil_mode floor/ceil
  mengikuti rumus ONNX termasuk penyesuaian jendela akhir).
  `storage_order` MaxPool harus 0; `count_include_pad` AveragePool harus
  0 (divisor hanya elemen di dalam input).
- **LayerNorm** (17+): normalisasi atas axis..akhir dengan scale wajib
  dan B opsional, epsilon default 1e-5, `stash_type` hanya nilai 1 yang
  diterima; mean/varians biased dihitung float64.
- **Gelu** (20+): erf eksak saja (`approximate` hanya none/absen),
  dihitung float64 `0.5*x*(1+erf(x/sqrt(2)))`.

Bukti: `onnx_execute_tranche2_test.go` — Concat axis arbitrér, Conv
dengan bias + pads simetris (ekspektasi korelasi silang manual termasuk
padding nol), penolakan pads asimetris, MaxPool/AveragePool atas
jendela 2×2 manual, LayerNorm vs mean/varians manual, Gelu vs erf
manual, ambang opset minimum per operator pada registry, dan negosiasi
Concat fully-capable. Seluruh operator float pada matriks kompatibilitas
kini executable; yang tetap ditolak adalah kelas di §3 audit T42.0
(control-flow, custom domain, sparse, QOperator di luar himpunan
terpilih seperti QLinearConv, ConvTranspose). Verifikasi sesi:
`go test ./src/interop/ -run ONNX` PASS, suite paket penuh, vet, gofmt,
dan validate-docs hijau pada keadaan tranche ini.
