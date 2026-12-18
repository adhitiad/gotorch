# Autograd API

This document describes the first Go-native automatic-differentiation engine in GoTorch. It is a small, explicit API intended to establish graph, gradient, ownership and numerical contracts before neural-network layers and broad CPU kernels are introduced.

## Scope

This API provides:

- An append-only reverse-mode graph (Tape) and immutable Variable handles.
- requiresGrad state for input and derived variables.
- Reverse-mode vector-Jacobian products, gradient accumulation and ZeroGrad.
- Built-in differentiable Add, Sub, Mul, Div, Neg, Exp, Log, Sum, Mean, SumAxis, MeanAxis, SumAxes, MeanAxes, MatMul, Solve, ReLU, Abs, Sqrt, Sigmoid, Tanh, Max, Min, Gt, Lt, Eq, Concat, Stack, Split, Where, Gather, Scatter, Reshape, View, Transpose, Cholesky, Eigen, LeastSquares, LU, QR, and SVD for float32/float64.
- Per-Tape custom operation registration with backward and optional forward-mode rules.
- Forward-mode Jacobian-vector products (JVP).
- A central finite-difference CheckGradient helper for scalar-valued functions.

This is not yet a full neural-network/training API. Batched matrix multiplication beyond the rank-2 primitive, convolution differentiation in core autograd (see the `nn` support matrix in [Neural Networks](NEURAL_NETWORKS.md)), complex/low-precision gradients, graph compilation, and parallel backward scheduling are not part of core autograd. Higher-order differentiation is supported only for the operation set listed under [Higher-order gradients](#higher-order-gradients) below; every other operation reached by the gradient graph fails with `errs.ErrUnsupportedOperation`. The built-in arithmetic is a small Pure Go reference path; the compute layer owns the general CPU kernel registry, dispatch and optimization strategy.

## Create variables and record operations

```go
 input, err := tensor.From([]float64{1, 2, 3}, 3)
 if err != nil {
 return err
 }
 defer input.Close()

 tape := autograd.NewTape()
 defer tape.Close()

 x, err := tape.NewVariable(input, true)
 if err != nil {
 return err
 }
 squared, err := tape.Mul(x, x)
 if err != nil {
 return err
 }
 shifted, err := tape.Add(squared, x)
 if err != nil {
 return err
 }
 loss, err := tape.Sum(shifted)
 if err != nil {
 return err
 }
 if err := tape.Backward(context.Background(), loss); err != nil {
 return err
 }

 gradient, err := x.Grad()
 if err != nil {
 return err
 }
 defer gradient.Close()
 values, err := tensor.Read[float64](gradient) // [3, 5, 7]
```
Elementwise Add, Sub, Mul, dan Div mendukung operand same-shape dan broadcasting multidimensi (trailing-dimension alignment; dimensi sama atau salah satu bernilai 1; dimensi yang hilang diperlakukan sebagai 1; skalar rank-0 broadcast dengan shape apa pun). Backward mereduksi gradien ke shape input dengan menjumlahkan dimensi broadcast (unbroadcast). Neg, Exp, dan Log adalah operasi unar elemen-wise.

Reduksi: Sum/Mean mereduksi semua elemen menjadi skalar rank-0. SumAxis/MeanAxis mereduksi sepanjang satu axis; SumAxes/MeanAxes mereduksi sepanjang satu/lebih axis, atau semua axis jika axes kosong/nil. keepDims=true mempertahankan axis tereduksi sebagai ukuran 1. Denominator Mean adalah produk ukuran axis tereduksi; mean atas reduksi kosong mengembalikan error. Sum atas reduksi kosong mengembalikan 0.

Linear solve: Tape.Solve(A, B) menyelesaikan A X = B untuk A rank-2 persegi dan B rank-1 atau rank-2, dengan eliminasi Gaussian partial pivoting. Matriks singular/near-singular ditolak; tidak memakai inverse eksplisit. VJP: dB = A^{-T} G, dA = -(A^{-T} G) X^T; JVP: dX = A^{-1}(dB - dA X).

Faktorisasi: setiap operasi mengembalikan faktor sebagai Variable terpisah dan mendukung VJP serta JVP pada A yang memenuhi syarat diferensiasi:

- `Cholesky(A)` mengembalikan `L` dengan `A = L*L^T` untuk A simetris positif definit. Gradien disimetriskan karena A dianggap simetris.
- `Eigen(A)` mengembalikan `(values, vectors)` untuk A simetris, dengan nilai eigen menaik. Nilai eigen berulang atau hampir berulang ditolak dengan `errs.ErrInvalidState` karena tidak terdiferensiasi. Vektor eigen memiliki gauge tanda; gradien dihitung pada gauge output aktual.
- `LeastSquares(A, B)` mengembalikan solusi minimum-norm. Gradien membutuhkan A full column rank; rank-deficient A ditolak saat backward/JVP dengan `errs.ErrInvalidState`.
- `LU(A)` mengembalikan `(L, U, P)` dengan `P*A = L*U` untuk A persegi non-singular. `P` adalah leaf tanpa gradien karena permutasi piecewise constant.
- `QR(A)` mengembalikan `(Q, R)` tereduksi. Gradien membutuhkan `m >= n` dan R non-singular; bentuk lain ditolak dengan `errs.ErrUnsupportedOperation`.
- `SVD(A)` mengembalikan `(U, S, V^T)` tereduksi. Gradien membutuhkan `m >= n`, singular value positif dan tidak berulang; pelanggaran dilaporkan dengan `errs.ErrInvalidState` atau `errs.ErrUnsupportedOperation`.

Faktorisasi dihitung dengan implementasi Pure Go di `src/linalg` dan diverifikasi dengan finite-difference gradcheck serta perbandingan JVP terhadap turunan arah.

Operasi built-in ini mendukung float32 dan float64 saja. Semantik domain float mengikuti IEEE-754 dan selaras dengan compute reference: Div dengan denominator nol menghasilkan Inf/NaN; Log(0) menghasilkan -Inf; Log(nilai negatif) menghasilkan NaN. Shape broadcast yang tidak kompatibel atau dtype tidak didukung mengembalikan error bertipe. Tidak ada konversi dtype implisit.
## Tensor and graph ownership

- `Tape.NewVariable` deep-copies its input. Changing or closing the caller's original Tensor cannot change the value saved by the graph.
- `Tape.Apply` deep-copies the operation output and stores parent node IDs. Parents must belong to the same Tape and must already exist; append order is topological, so graph cycles cannot be introduced through the public API. `Tape.SetBorrowedOutputs(true)` switches Apply to retaining the output handle instead (inference-only mode: the caller must not mutate the output afterwards); the Tape still owns an independent handle, so closing the caller's handle does not invalidate the node. The default deep-copy mode is unchanged.
- `Variable.Value` and `Variable.Grad` return independent Tensor copies. The caller owns and must close those copies. `Variable.Metadata` returns the immutable descriptor (shape, strides, dtype, layout) without copying the value tensor; prefer it when only shape or dtype is needed.
- `Variable.Detach()` returns a new leaf Variable on the same Tape with copied value and `requiresGrad=false`. It shares no graph history; backward through the detached Variable does not propagate to the original parents.
- `Variable.RequiresGrad()` reports whether the node participates in reverse-mode AD. Non-differentiable dtypes cannot be marked `requiresGrad`.
- Tape owns all graph values and committed gradient buffers. `Tape.Close` releases them and invalidates its Variables. Close is idempotent.
- `Tape.Reset` releases every recorded node and gradient but keeps registered operations, so the Tape can record a fresh graph without re-registration. Variables recorded before Reset become stale: using them returns `errs.ErrInvalidState`, even after node IDs are reused. Reset rejects closed tapes and cannot run while Backward or JVP is executing.
- A Tape cannot be closed, mutated, or zeroed while Backward or JVP is running. Graph execution is serialized per Tape; separate Tapes can execute independently.
- Every non-checkpointed differentiable node retains its forward value until `Tape.Close`. Checkpointed nodes may release forward output and recompute it during backward. This favors predictable lifetime semantics; activation-memory optimization is opt-in through checkpointing.

## Graph contract

- The graph is append-only and Tape-local. Node identity is the stable append index within the Tape; Variable handles reference `(tape, id)`.
- Topological order is insertion order. `Apply` only accepts parent Variables that already exist on the same Tape, so cycles cannot be introduced through the public API.
- Parent/child relations are stored as parent node IDs on each recorded node. Nodes with `requiresGrad=false` do not participate in gradient accumulation; backward still traverses graph structure but skips nodes without upstream gradient contribution where possible.
- A node requires gradient when any differentiable input requires gradient and the operation/output dtype is differentiable.
- Graph lifetime is owned by Tape. `Tape.Close` releases all node values and committed gradients and invalidates Variables. Node value snapshots are retained until close unless checkpointing explicitly recomputes them.

## Reverse-mode gradients

`Backward(ctx, target)` seeds target with ones, then applies registered vector-Jacobian products in reverse topological order. This makes it convenient for scalar losses while remaining defined for non-scalar targets.

`BackwardWithGradient(ctx, target, seed)` accepts an explicit upstream Tensor with exactly the target's shape and dtype.

The same graph can be reused after backward. Repeated backward calls accumulate gradients into reachable `requiresGrad` Variables until `ZeroGrad` clears them. `ZeroGrad()` clears all gradients; `ZeroGrad(x, y)` clears only selected Variables. Intermediate and leaf Variables retain committed gradients until cleared or Tape close. A Variable without a committed gradient returns `errs.ErrNoGradient`.

Backward commit is atomic at Tape level. If backward fails due to callback error, invalid VJP, shape/dtype mismatch, or cancellation, previously committed gradients remain unchanged and no partial new gradient set is exposed as valid. The engine validates VJP count, shape, and dtype before accumulation.

Cancellation is checked at safe boundaries (before start, per node, before commit). A running callback is not forcibly interrupted; it should honor `ctx`. If cancellation is observed, backward returns `ctx.Err()` and does not commit staged gradients.

## Dtype support

Differentiable autograd operations currently support **float32 and float64 only**. Bool, integer, Float16Bits, BFloat16Bits, and complex tensors may exist in tensor/runtime packages but cannot be used with `requiresGrad=true` and are not accepted by differentiable autograd ops. Unsupported dtypes return `ErrUnsupportedDType` or an equivalent typed error; no implicit dtype conversion is performed.

## Custom operations

`autograd.Operation` contract:

- `Name`: stable, non-empty, trimmed, unique per Tape.
- `Backward` (required): `func(ctx, gradOutput, inputs, output) ([]*Tensor, error)` returns one gradient per input in input order. `nil` gradient is allowed only for a non-differentiable input. Returned tensors are engine-owned after return.
- `Forward` (optional): required only when JVP traverses the node. Must return newly owned tangent with output signature.
- `Recompute` (optional): used by activation checkpointing to recompute forward output from input snapshots during backward.
- Callbacks receive read-only snapshots; they must not close/mutate/retain them. They should honor `ctx`.

Register operations per Tape; there is no global mutable registry:

```go
 err := tape.RegisterOperation(autograd.Operation{
 Name: "scale_two",
 Backward: func(
 ctx context.Context,
 gradOutput *tensor.Tensor,
 inputs []*tensor.Tensor,
 output *tensor.Tensor,
 ) ([]*tensor.Tensor, error) {
 // Return one newly allocated gradient Tensor per input.
 // Return nil only for an input that is not differentiable.
 return []*tensor.Tensor{scaledGradient}, nil
 },
 Forward: func(
 ctx context.Context,
 inputs []*tensor.Tensor,
 tangents []*tensor.Tensor,
 output *tensor.Tensor,
 ) (*tensor.Tensor, error) {
 // tangents[i] is nil when that input has no tangent.
 return outputTangent, nil
 },
 })
```
Then compute the forward result with the caller's operation and record it:

```go
 result, err := tape.Apply("scale_two", []*autograd.Variable{x}, forwardResult)
```
Backward callbacks receive independently owned snapshots of gradOutput, input values and output. Treat them as read-only and do not close them. They must return a slice with one entry per input; each non-nil returned Tensor transfers ownership to the engine. The engine checks shape/dtype, accumulates and closes returned gradients. Callback errors are wrapped with the operation name.

The backward rule is mandatory when registering a custom operation. Forward-mode support is optional; requesting JVP through a node without a forward rule returns errs.ErrUnsupportedOperation. Do not retain callback snapshots after the callback returns.

## Forward-mode JVP

Tape.JVP(ctx, target, seeds) propagates tangent tensors in graph order and returns an independently owned tangent for target. The seed map may contain leaf or intermediate Variables from the same Tape. Unseeded values contribute zero tangent. If target has no incoming tangent, JVP returns a zero Tensor with target's shape/dtype.

Each operation reached by a non-zero tangent must have a registered Forward rule. All built-in dense, reduction, shape/indexing, and `Solve` operations have both VJP and JVP rules; a custom operation may omit `Forward`, in which case JVP returns `errs.ErrUnsupportedOperation`.

## Finite-difference gradient checking

autograd.CheckGradient compares reverse-mode gradients to central finite differences for a function that returns a rank-zero scalar:

- Defaults are dtype-aware: float32 uses a step of 1e-3; float64 uses 1e-6.
- Absolute/relative tolerances can be supplied in GradientCheckOptions.
- The default maximum is 256 input elements to bound the number of function evaluations.
- The result includes per-element analytical/numerical values and maximum errors. A numerical mismatch sets Passed=false; invalid inputs and execution errors return an error.
- The base scalar and both step evaluations must be finite. A NaN or Inf primal value returns an error wrapping `errs.ErrInvalidArgument` naming the offending element, because central finite differences are undefined on a non-finite or singular stencil. It is not reported as Passed=false, which would incorrectly suggest a gradient-rule bug.

Finite differences are a development/test tool, not a production training primitive. Non-smooth functions and poorly scaled objectives may need explicit step/tolerance settings.

At singular or non-finite points (`div` by zero, `log(0)`, `log(negative)`, `sqrt(negative)`), do not use CheckGradient. Gradients there follow the IEEE-754 evaluation of the derivative formula and are validated with analytic tests instead: for example `d/dx log(x) = 1/x` yields `+Inf` at zero and `-1` at `-1`, while `div` yields `+Inf` for the numerator and `-Inf` for a zero denominator with a positive dividend. The same values apply to JVP rules.

## Higher-order gradients

`Tape.Hessian(ctx, target, wrt)` returns the full Hessian of a rank-zero scalar `target` with respect to `wrt`. `Tape.HessianVectorProduct(ctx, target, wrt, vector)` returns `H*vector` without forming the full Hessian.

The implementation builds a gradient graph (graph-of-backward): every primal node is replayed on the gradient tape (`GraphForward`), then each backward rule runs as tape operations (`GraphBackward`). The gradient is therefore itself differentiable and is validated against analytic Hessians and against finite differences of the first-order gradient. The gradient graph is also checked for first-order parity with ordinary `Backward`.

Supported for higher order: `add`, `sub`, `mul`, `div`, `neg`, `exp`, `log`, `sum`, `mean`, `matmul`, `relu`, `abs`, `sqrt`, `sigmoid`, `tanh`, `sum_axis`, `sum_axes`, `mean_axis`, `mean_axes`, `reshape`, `view` and `transpose`. Any other operation in the differentiated region returns `errs.ErrUnsupportedOperation`; no approximate or silently wrong gradient is produced. Checkpointed nodes are replayed on the gradient tape. `SupportRegistry` reports higher-order support per operation.

## Concurrency and cancellation

Tensor snapshots are isolated from external mutation. Each Tape protects graph structure and committed gradient state. Backward and JVP execute one at a time per Tape; graph mutation, ZeroGrad and Close return errs.ErrInvalidState while an execution is active. Custom callbacks should honor ctx cancellation and must not call graph mutation methods on the same Tape. Separate Tapes have independent locks and may be used concurrently.

## Semantics

- **View/mutation:** autograd menyimpan snapshot nilai yang di-copy saat `NewVariable`/`Apply`. Mutasi tensor eksternal atau view setelah direkam tidak mengubah nilai node graph. In-place mutation pada tensor yang sudah berpartisipasi di graph bukan kontrak yang didukung; gunakan operasi yang mengembalikan tensor baru.
- **Detach:** `Variable.Detach()` mengembalikan leaf baru pada Tape yang sama dengan nilai copy dan `requiresGrad=false`; tidak berbagi riwayat graph.
- **No-grad:** node dengan `requiresGrad=false` tidak mengakumulasi gradien. `ZeroGrad()`/`ZeroGrad(vars...)` membersihkan gradien yang tersimpan.
- **Graph retention:** Tape menahan nilai node non-checkpoint dan gradien ter-commit sampai `Close()`/`ZeroGrad()` sesuai aturan. `Close()` melepaskan state graph.
- **Checkpoint recomputation:** node checkpoint dapat melepaskan output forward dan merekomputasi saat backward melalui `Recompute`; backward gagal atomik (gradien ter-commit tidak berubah parsial).
- **Gather/scatter duplicate index:** backward `gather` mengakumulasi gradien ke semua posisi sumber yang dirujuk index duplikat. Backward `scatter` mengikuti semantik forward last-write-wins: hanya source writer terakhir pada destination yang menerima gradien; writer sebelumnya menerima grad 0; grad data pada destination yang tertimpa menjadi 0.

## Limitations

This API does not claim higher-order derivatives beyond the documented graph-of-backward scope, complex or low-precision gradients, batched matmul beyond the rank-2 primitive, parallel/batched backward, graph pruning, convolution, or general non-symmetric eigen decomposition. LU with rectangular A, QR with `m < n` or singular R, SVD with `m < n` or repeated/zero singular values, repeated eigenvalues, and rank-deficient least squares are not differentiable and are rejected explicitly. Broadcast gradients, checkpoint recomputation, rank-2 `MatMul`, dense unary/binary/comparison operations, reductions, shape/indexing operations, `Solve`, and the factorization operations listed above are implemented and documented.

