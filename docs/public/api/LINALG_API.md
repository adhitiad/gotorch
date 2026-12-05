# Linear algebra API

Package `github.com/adhitiad/gotorch/src/linalg` provides a Pure Go linear algebra reference layer. It does not require CGo and does not link BLAS or LAPACK. Optimized backends must be added through a separate explicit contract; they cannot change the semantics documented here.

All operations accept float32 or float64 tensors and return the same dtype. Internally, computations are performed in float64 and cast back on return. Returned tensors are owned by the caller and must be closed.

## Primitives

- `Dot(a, b)`: dot product of two rank-1 vectors with the same dtype and length.
- `Norm(x, kind)`: L1, L2, or infinity norm of a rank-1 vector. Empty vectors are rejected.
- `Outer(a, b)`: outer product of two rank-1 vectors as an m x n matrix.
- `MatMul(a, b)`: matrix multiplication for rank >= 2. The last two dimensions are `[m,k] x [k,n] -> [m,n]`; leading batch dimensions follow NumPy broadcasting (right-aligned, dimension 1 expands). The result contains the broadcast batch shape followed by `[m,n]`.
- `MatVec(a, x)`: rank-2 matrix times rank-1 vector.
- `Transpose(x, axes...)`: axis permutation for any rank. With no axes the axis order is reversed; with axes the permutation must be complete and unique.
- `Diag(x)`: extracts the diagonal of a rank-2 matrix, or builds a diagonal matrix from a rank-1 vector.

## Dense solve

`Solve(a, b)` solves `A X = B` for a square rank-2 `A` and rank-1 or rank-2 `B`. It uses Gaussian elimination with partial pivoting and never forms an explicit inverse. The output rank matches `B`. A pivot at or below `1e-12` times the matrix scale is rejected as singular or ill-conditioned with `errs.ErrInvalidState`.

## Factorizations

- `LU(a)`: `P*A = L*U` with partial pivoting. For an m x n input, `L` is m x k unit lower, `U` is k x n upper, `P` is m x m, and `k = min(m, n)`. An exactly zero pivot is rejected with `errs.ErrInvalidState`; near-singular matrices are still factored, so callers must check the residual or conditioning.
- `Cholesky(a)`: lower `L` with `A = L*L^T` for a symmetric positive-definite square matrix. A non-symmetric input is rejected with `errs.ErrInvalidArgument`; a non-positive-definite matrix with `errs.ErrInvalidState`.
- `QR(a)`: reduced `A = Q*R` via Householder reflectors. For an m x n input, `Q` is m x k and `R` is k x n with `k = min(m, n)`. Zero columns are allowed; rank deficiency is not treated as an error.
- `SVD(a)`: reduced `A = U*diag(S)*V^T` via one-sided Jacobi, with singular values sorted descending. `U` is m x k, `S` is k, `V^T` is k x n, and `k = min(m, n)`. `U` and `V` are orthonormal even when singular values are zero. Non-convergence is reported with `errs.ErrInvalidState`.
- `Eigen(a)`: symmetric eigen decomposition `A = V*diag(values)*V^T` via Jacobi rotations, with eigenvalues sorted ascending and eigenvectors as the columns of `V`. The input must be square and symmetric. A non-symmetric input returns `errs.ErrUnsupportedOperation`; use `EigenGeneral` instead.
- `Schur(a)`: complex Schur form `A = Z*T*Z^H` for a square real input. `T` is upper triangular with the eigenvalues on its diagonal, and `Z` is unitary. The algorithm reduces to upper Hessenberg form with Householder reflectors and runs shifted complex QR iterations with deflation. Output dtype is `Complex64` for float32 input and `Complex128` for float64 input.
- `EigenGeneral(a)`: full eigen decomposition for a square real matrix, including non-symmetric input. Eigenvalues are returned as a complex vector in Schur-diagonal order; eigenvectors are the complex columns of an `[n,n]` matrix, normalized to unit 2-norm with a deterministic normalization convention. Repeated or defective eigenvalues may produce a non-basis set of eigenvectors, which is not an error. Schur non-convergence returns `errs.ErrInvalidState`.
- `EigenvaluesRealImag(a)`: the real and imaginary parts of the eigenvalues as two tensors with the input float dtype, for callers that do not want to handle complex tensors.
- `LeastSquares(a, b)`: minimizes `||A*X - B||_2` for rank-2 `A` and rank-1 or rank-2 `B`. It uses the SVD and returns the minimum-norm solution for rank-deficient systems. Singular values at or below `max(m,n)*eps*s_max` are treated as zero.

## Error contract

- `errs.ErrInvalidShape`: rank or dimension mismatch, non-square input where a square matrix is required, invalid transpose axes, or dtype mismatch between operands.
- `errs.ErrInvalidArgument`: nil input, non-finite (NaN/Inf) values, or a non-symmetric input to Cholesky.
- `errs.ErrInvalidState`: exactly singular pivot, non-positive-definite Cholesky input, non-convergent SVD/eigen/Schur iteration, or a full-rank matrix where a null vector was requested.
- `errs.ErrUnsupportedOperation`: non-symmetric input to `Eigen` (use `EigenGeneral`).
- `errs.ErrUnsupportedDType`: any dtype other than float32 or float64.

## Numerical notes

The implementations are reference-quality Pure Go algorithms intended for correctness, small and medium matrices, and cross-platform reproducibility. All factorization entry points reject non-finite input before doing arithmetic. Residual, orthogonality, and reconstruction tests cover every factorization; conditioning is exercised with Hilbert matrices and with a diagonal matrix whose condition number is exactly known. Ill-conditioned inputs can produce large forward error even when the backward error is small, which is inherent to the problem and not hidden by the API.

`Schur`, `EigenGeneral` and `EigenvaluesRealImag` are not differentiable and are not connected to autograd; autograd supports real float32/float64 only. Their complex outputs are storage-level tensors readable with `tensor.Read[complex64]` or `tensor.Read[complex128]`.
