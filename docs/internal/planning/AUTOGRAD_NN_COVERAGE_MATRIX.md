# Matriks Coverage Autograd / NN Differentiable Ops

Tanggal audit: 2026-12-01.
Cakupan: operasi yang dinyatakan differentiable di `src/autograd` (builtin/tape ops) dan `src/nn` (registry `nnOperations`).
Status bukti: **PASS** = ada bukti test eksplisit; **PARTIAL** = ada bukti sebagian (mis. satu dtype saja / gradcheck tidak eksplisit per op); **MISSING** = belum ada bukti eksplisit.

> Catatan: `CheckGradient` autograd memakai central finite difference dan default toleransi dtype-aware (float32/float64). Banyak test nn memakai `checkLayerGradient` (gradcheck) dengan input float64.

## Autograd built-in / tape ops

| Op | Forward test | Backward test | Gradcheck float32 | Gradcheck float64 | Bukti / Catatan |
|---|---:|---:|---:|---:|---|
| `add` | PASS | PASS | PASS | PASS | `gradcheck_ops_test.go` (`TestGradcheckAllAutogradOpsFloat32Float64`) + `autograd_test.go`/broadcast tests. |
| `sub` | PASS | PASS | PASS | PASS | `gradcheck_ops_test.go` + `autograd_test.go`. |
| `mul` | PASS | PASS | PASS | PASS | `gradcheck_ops_test.go` + `autograd_test.go`. |
| `div` | PASS | PASS | PASS | PASS | `gradcheck_ops_test.go` + `autograd_test.go` (domain error cases tested). |
| `neg` | PASS | PASS | PASS | PASS | `gradcheck_ops_test.go` + `autograd_test.go`. |
| `exp` | PASS | PASS | PASS | PASS | `gradcheck_ops_test.go` + `autograd_test.go`. |
| `log` | PASS | PASS | PASS | PASS | `gradcheck_ops_test.go` + `autograd_test.go` (domain). |
| `sum` | PASS | PASS | PASS | PASS | `gradcheck_ops_test.go`, `TestBackwardAccumulatesAndZeroGradClears` (f32) + banyak test f64. |
| `mean` | PASS | PASS | PASS | PASS | `gradcheck_ops_test.go` + `autograd_test.go`. |
| `sum_axis` / `SumAxis` | PASS | PASS | PASS | PASS | `gradcheck_ops_test.go` + `autograd_test.go`. |
| `mean_axis` / `MeanAxis` | PASS | PASS | PASS | PASS | `gradcheck_ops_test.go` + `autograd_test.go`. |
| `sum_axes` / `SumAxes` | PASS | PASS | PASS | PASS | `gradcheck_ops_test.go` + `broadcast_reduction_test.go`. |
| `mean_axes` / `MeanAxes` | PASS | PASS | PASS | PASS | `gradcheck_ops_test.go` + `broadcast_reduction_test.go`. |
| `matmul` | PASS | PASS | PASS | PASS | `gradcheck_ops_test.go` + `autograd_test.go`. |
| `reshape` | PASS | PASS | PASS | PASS | `gradcheck_ops_test.go` + `autograd_test.go`. |
| `view` (alias reshape) | PASS | PASS | PASS | PASS | `gradcheck_ops_test.go` (`TestGradcheckAllAutogradOpsFloat32Float64/view`). |
| `transpose` | PASS | PASS | PASS | PASS | `gradcheck_ops_test.go` + `autograd_test.go`. |

## NN differentiable ops (`src/nn/ops.go`)

| Op | Forward test | Backward test | Gradcheck float32 | Gradcheck float64 | Bukti / Catatan |
|---|---:|---:|---:|---:|---|
| `nn.linear` | PASS | PASS | PASS | PASS | `nn_test.go` `TestLinearForwardAndGradients` (f64) + `gradcheck_f32_test.go` `TestLinearGradientsBothDTypes` (f32+f64 gradcheck input/weight/bias). |
| `nn.linear.no_bias` | PASS | PASS | PASS | PASS | `gradcheck_f32_test.go` `TestLinearNoBiasGradients` (f32+f64 gradcheck). |
| `nn.matmul` | PASS | PASS | PASS | PASS | `ops_test.go` f64 + `gradcheck_f32_test.go` f32. |
| `nn.bias_add` | PASS | PASS | PASS | PASS | `ops_test.go` f64 + `gradcheck_f32_test.go` f32. |
| `nn.scale` | PASS | PASS | PASS | PASS | `ops_test.go` f64 + `gradcheck_f32_test.go` f32. |
| `nn.scale_last` | PASS | PASS | PASS | PASS | `ops_test.go` f64 + `gradcheck_f32_test.go` f32. |
| `nn.concat_time` | PASS | PASS | PASS | PASS | `ops_test.go` f64 + `gradcheck_f32_test.go` f32. |
| `nn.concat_time_prefix` | PASS | PASS | PASS | PASS | `ops_test.go` f64 + `gradcheck_f32_test.go` f32. |
| `nn.reshape` | PASS | PASS | PASS | PASS | `ops_test.go` f64 + `gradcheck_f32_test.go` f32. |
| `nn.transpose` | PASS | PASS | PASS | PASS | `ops_test.go` f64 + `gradcheck_f32_test.go` f32. |
| `nn.relu` | PASS | PASS | PASS | PASS | `nn_test.go` f64 + `gradcheck_f32_test.go` f32. |
| `nn.sigmoid` | PASS | PASS | PASS | PASS | `nn_test.go` f64 + `gradcheck_f32_test.go` f32. |
| `nn.tanh` | PASS | PASS | PASS | PASS | `nn_test.go` f64 + `gradcheck_f32_test.go` f32. |
| `nn.gelu` | PASS | PASS | PASS | PASS | `nn_test.go` f64 + `gradcheck_f32_test.go` f32. |
| `nn.silu` | PASS | PASS | PASS | PASS | `nn_test.go` f64 + `gradcheck_f32_test.go` f32. |
| `nn.softmax` | PASS | PASS | PASS | PASS | `nn_test.go` f64 + `gradcheck_f32_test.go` f32. |
| `nn.log_softmax` | PASS | PASS | PASS | PASS | `nn_test.go` f64 + `gradcheck_f32_test.go` f32. |
| `nn.layer_norm` | PASS | PASS | PASS | PASS | `ops_test.go` f64 + `gradcheck_f32_test.go` f32. |
| `nn.rms_norm` | PASS | PASS | PASS | PASS | `ops_test.go` f64 + `gradcheck_f32_test.go` f32. |
| `nn.mse.mean` | PASS | PASS | PASS | PASS | `ops_test.go` f64 + `gradcheck_f32_test.go` f32. |
| `nn.mse.sum` | PASS | PASS | PASS | PASS | `ops_test.go` f64 + `gradcheck_f32_test.go` f32. |
| `nn.mse.none` | PASS | PASS | PASS | PASS | `ops_test.go` f64 + `gradcheck_f32_test.go` f32. |
| `nn.cross_entropy` | PASS | PASS | PASS | PASS | `ops_test.go` f64 + `gradcheck_f32_test.go` f32. |
| `nn.conv2d` | PASS | PASS | PASS | PASS | `ops_extra_test.go` f64 + `gradcheck_f32_test.go` f32. |
| `nn.max_pool2d` | PASS | PASS | PASS | PASS | `ops_extra_test.go` f64 + `gradcheck_f32_test.go` f32. |
| `nn.avg_pool2d` | PASS | PASS | PASS | PASS | `ops_extra_test.go` f64 + `gradcheck_f32_test.go` f32. |
| `nn.embedding` | PASS | PASS | PASS | PASS | `ops_extra_test.go` f64 + `gradcheck_f32_test.go` f32 (weight). Indices non-differentiable. |
| `nn.rope` | PASS | PASS | PASS | PASS | `ops_extra_test.go` f64 + `gradcheck_f32_test.go` f32 (input). cos/sin control. |
| `nn.attention` | PASS | PASS | PASS | PASS | `ops_extra_test.go` f64 + `gradcheck_f32_test.go` f32 (q/k/v). Mask path diuji terpisah. |

## Gap prioritas

1. **Gradcheck float32/f64 per op**: ditutup untuk op autograd builtin dan nn differentiable yang terdaftar melalui `autograd/gradcheck_ops_test.go` dan `nn/gradcheck_f32_test.go` + test f64 existing. Pertahankan saat menambah op baru.
2. **`nn.linear.no_bias` / `autograd.view`**: ditutup dengan gradcheck eksplisit.
3. **Bukti end-to-end training multi-layer**: ada `src/optim/convergence_test.go` (`TestMLPConvergenceRegression`, Linear->ReLU->Linear, MSE, SGD, autograd backward). Tetap perlu coverage lebih luas/variasi model.
4. **Fuzz graph/lifetime/metadata tensor**: ditambah `FuzzAutogradBinaryOps`, `FuzzAutogradGraphLifetime`, `FuzzTensorMetadataShapes` (smoke 2s PASS). Masih bisa diperluas untuk malformed graph IR/metadata lebih agresif.

## Cara memperbarui matriks

- Saat menambah/mengubah op differentiable, perbarui baris matriks dan tambahkan path test.
- Centang PASS hanya jika test ada dan dijalankan hijau di verifikasi yang relevan.
- Jangan klaim gradcheck f32/f64 tanpa test eksplisit atau bukti `CheckGradient`/gradcheck yang menjalankan dtype tersebut.
