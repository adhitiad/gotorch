# TASK 4 — Audit/Penyelarasan Compute vs Autograd

> Tanggal: 2026-12-04
> Sumber: `src/compute/cpu_reference.go`, `src/compute/coverage.go`, `src/autograd/ops.go`, `src/autograd/rules.go`, `src/autograd/math.go`

## Matriks

| Op compute | Compute ref | Autograd | Semantik/domain | Catatan |
|---|---:|---:|---|---|
| add | Ya | Ya | Broadcast, IEEE-754 | Selaras. |
| sub | Ya | Ya | Broadcast, IEEE-754 | Selaras. |
| mul | Ya | Ya | Broadcast, IEEE-754 | Selaras. |
| div | Ya | Ya | Broadcast, IEEE-754 (`/0` -> Inf/NaN) | Diselaraskan T4.3.4. |
| neg | Ya | Ya | Elementwise | Selaras. |
| exp | Ya | Ya | Elementwise | Selaras. |
| log | Ya | Ya | IEEE-754 (`log(0)=-Inf`,`log(<0)=NaN`) | Diselaraskan T4.3.4. |
| relu | Ya | Ya | NaN propagates forward; grad 0 saat x<=0 | Ditambah di autograd. |
| abs | Ya | Ya | grad undefined at 0 -> 0 | Ditambah di autograd. |
| sqrt | Ya | Ya | IEEE-754 domain; grad `1/(2*y)` | Ditambah di autograd. |
| sigmoid | Ya | Ya | `y*(1-y)` grad | Ditambah di autograd. |
| tanh | Ya | Ya | `1-y^2` grad | Ditambah di autograd. |
| gt | Ya | Ya (mask float 0/1) | Zero grad | Ditambah di autograd; bool-mask belum end-to-end. |
| lt | Ya | Ya (mask float 0/1) | Zero grad | Ditambah di autograd. |
| eq | Ya | Ya (mask float 0/1) | Zero grad | Ditambah di autograd. |
| max | Ya | Ya | Broadcast; tie -> 0.5/0.5 grad | Ditambah di autograd. |
| min | Ya | Ya | Broadcast; tie -> 0.5/0.5 grad | Ditambah di autograd. |
| sum | Ya | Ya | Scalar reduction | Selaras. |
| mean | Ya | Ya | Scalar reduction, empty error | Selaras. |
| sum_axes | Ya | Ya | Axes/keepDims/negative axis | Selaras. |
| mean_axes | Ya | Ya | Axes/keepDims/negative axis, empty error | Selaras. |
| matmul | Ya | Ya | Rank-2 | Selaras. |
| solve | Tidak (langsung `src/linalg.Solve`) | Ya | A persegi rank-2, B rank-1/2; singular ditolak | VJP/JVP + gradcheck; bukan inverse eksplisit. |
| concat | Ya | Ya (awal) | split-grad by axis | Grad rule awal ditambah; butuh gradcheck lebih luas. |
| stack | Ya | Ya (awal) | unstack-grad by axis | Grad rule awal ditambah. |
| split | Ya | Ya (awal) | concat-grad into input shape | Grad rule awal ditambah. |
| where | Ya | Ya (awal) | cond grad 0; x/y masked grad | Grad rule awal ditambah. |
| gather | Ya | Ya (awal) | scatter-add grad ke data; index grad 0 | Grad rule awal ditambah. |
| scatter | Ya | Ya (awal) | gradData pass-through kecuali posisi overwritten; gradSrc dari output | Grad rule awal ditambah (last-write-wins). |

## Keputusan

- **Comparison:** output mask float 0/1, grad nol. Bool-mask ditunda sampai kontrak end-to-end ada.
- **Max/Min:** grad dibagi rata pada tie (0.5/0.5) untuk kasus 2-input elementwise; selaras dengan praktik umum.
- **Domain:** float IEEE-754 selaras compute/autograd untuk div/log/sqrt.
- **Non-finite:** titik NaN/Inf/singular tidak diuji dengan finite difference karena stensil tidak bermakna. `CheckGradient` mengembalikan `errs.ErrInvalidArgument` bila primal base atau salah satu sisi stensil non-finite; gradien di titik tersebut diverifikasi analitik mengikuti evaluasi IEEE-754 dari formula turunan (div/log/sqrt, VJP dan JVP).
- **Faktorisasi:** `Cholesky`, `Eigen`, `LeastSquares`, `LU`, `QR`, dan `SVD` terdiferensiasi dengan VJP/JVP; gradien diverifikasi gradcheck float32/float64 dan JVP dibandingkan dengan turunan arah. Kasus non-diferensiabel ditolak eksplisit (nilai eigen/singular value berulang, rank-deficient least squares, bentuk QR/SVD yang tidak memenuhi syarat).
- **Differential compute-vs-autograd:** seluruh op reference yang dideklarasikan dibandingkan forward-nya antara `compute.ReferenceCPUBackend` dan autograd pada input identik (`tests/integration/compute_autograd_differential_test.go`, 29 kasus, toleransi dari `compute.DefaultTolerance`). Gradien tetap divalidasi terpisah lewat gradcheck.
- **Gap tersisa:** gradcheck shape/indexing sudah diperluas (termasuk duplicate-index gather/scatter, RHS rank-2 solve, dan rantai broadcast+shape/indexing campuran), tetapi varian mask lanjutan (bool mask end-to-end) belum ada. Integrasi registry diperkuat dengan tes yang mencocokkan `SupportRegistry` ke operation built-in; integrasi NN/workflow ditutup lewat wrapper fungsional `nn.Concat/Stack/Split/Where/Gather/Scatter/Solve` dan tes forward/backward + optimizer step. General non-symmetric eigen decomposition tetap tidak didukung.

## Bukti verifikasi

- `go test ./src/autograd` PASS setelah penambahan op autograd unary/binary/comparison/activation.
- `go test ./src/autograd -run TestShapeIndexingAutogradSmoke` PASS untuk concat/where grad smoke.
- `go test ./src/autograd -run TestSupportRegistry -count=1` PASS untuk konsistensi registry dan JVP closure shape ops.
- `go test ./src/autograd -run TestSupportRegistryShapeIndexingJVP -count=1` PASS; forward `where/gather/scatter` memakai snapshot input sehingga JVP tidak menyentuh tensor closure yang sudah ditutup.
- `go test ./src/nn -run TestGeneric -count=1` PASS untuk wrapper NN concat/stack/split/where/gather/scatter/solve.
- `go test ./src/optim -run TestT46GenericOpsOptimizerWorkflow -count=1` PASS untuk workflow Linear + op generik + SGD step.
- `go test ./src/autograd -run TestGradcheckMixedBroadcastShapeIndexing -count=1` PASS (float32/float64) untuk rantai broadcast+reduction+shape/indexing.
- `go test ./src/autograd -run "TestCheckGradientRejectsNonFiniteEvaluation|TestNonFiniteDomainGradientsT46" -count=1` PASS untuk guard NaN/Inf dan semantik gradien IEEE-754 di titik singular.
- `go test ./src/autograd -run "TestGradcheckCholesky|TestGradcheckEigen|TestGradcheckLeastSquares|TestGradcheckLU|TestGradcheckQR|TestGradcheckSVD" -count=1` PASS untuk gradcheck faktorisasi.
- `go test ./src/autograd -run "TestFactorizationJVP|TestFactorizationGradientErrors" -count=1` PASS untuk konsistensi JVP dan penolakan kasus non-diferensiabel.
- `go test ./src/nn -run TestFactorizationWrappers -count=1` PASS untuk wrapper NN faktorisasi.
- `go test ./src/optim -run TestT46FactorizationOptimizerWorkflow -count=1` PASS untuk workflow Cholesky/LeastSquares/QR dengan backward dan SGD step (gradien finite, bobot berubah).
- `go test ./tests/integration -run TestComputeAutogradDifferentialCoverage -count=1` PASS untuk 29 kasus differential compute-vs-autograd.