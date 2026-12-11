//go:build gotorch_blas && (linux || windows)

package compute

import (
	"fmt"
	"runtime"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Solve menyelesaikan A X = B memakai LAPACK xGESV untuk A rank-2 persegi dan
// B rank-1/rank-2 float32/float64. Matriks singular dilaporkan dengan
// errs.ErrInvalidState.
func (l *LAPACKDense) Solve(a, b *tensor.Tensor) (*tensor.Tensor, error) {
	api, release, err := l.begin()
	if err != nil {
		return nil, err
	}
	defer release()
	av, dt, adims, err := readLAPACKNumbers(a)
	if err != nil {
		return nil, err
	}
	if len(adims) != 2 || adims[0] != adims[1] {
		return nil, fmt.Errorf("%w: LAPACK solve requires a square rank-2 matrix", errs.ErrInvalidShape)
	}
	if err := ensureFiniteLAPACK(av, "solve matrix"); err != nil {
		return nil, err
	}
	bv, bdt, bdims, err := readLAPACKNumbers(b)
	if err != nil {
		return nil, err
	}
	if bdt != dt {
		return nil, fmt.Errorf("%w: solve dtype mismatch %s and %s", errs.ErrInvalidShape, dt, bdt)
	}
	n := int(adims[0])
	cols := 1
	switch len(bdims) {
	case 1:
		if bdims[0] != adims[0] {
			return nil, fmt.Errorf("%w: solve rhs length %d != %d", errs.ErrInvalidShape, bdims[0], adims[0])
		}
	case 2:
		if bdims[0] != adims[0] {
			return nil, fmt.Errorf("%w: solve rhs rows %d != %d", errs.ErrInvalidShape, bdims[0], adims[0])
		}
		cols = int(bdims[1])
	default:
		return nil, fmt.Errorf("%w: LAPACK solve rhs must be rank-1 or rank-2", errs.ErrInvalidShape)
	}
	if err := ensureFiniteLAPACK(bv, "solve rhs"); err != nil {
		return nil, err
	}
	if err := checkLAPACKDimensions(adims[0], adims[1], int64(cols)); err != nil {
		return nil, err
	}
	if n == 0 || cols == 0 {
		return lapackTensor(dt, []float64{}, bdims...)
	}
	ac := toColumnMajor(av, n, n)
	bc := toColumnMajor(bv, n, cols)
	ipiv := make([]int32, n)
	nn, nrhs, lda, ldb := int32(n), int32(cols), int32(n), int32(n)
	info := int32(0)
	if dt == dtype.Float32 {
		af, bf := float32Values(ac), float32Values(bc)
		api.sgesv(&nn, &nrhs, &af[0], &lda, &ipiv[0], &bf[0], &ldb, &info)
		runtime.KeepAlive(af)
		runtime.KeepAlive(bf)
		if err := checkLAPACKInfo("sgesv", info); err != nil {
			return nil, err
		}
		bc = float64Values(bf)
	} else {
		api.dgesv(&nn, &nrhs, &ac[0], &lda, &ipiv[0], &bc[0], &ldb, &info)
		runtime.KeepAlive(ac)
		runtime.KeepAlive(bc)
		if err := checkLAPACKInfo("dgesv", info); err != nil {
			return nil, err
		}
	}
	solution := fromColumnMajor(bc, n, cols)
	if len(bdims) == 1 {
		return lapackTensor(dt, solution, int64(n))
	}
	return lapackTensor(dt, solution, int64(n), int64(cols))
}

// Cholesky menghitung faktor lower L (A = L*L^T) memakai LAPACK xPOTRF untuk A
// simetris positif definit. Input non-simetris ditolak; xPOTRF hanya membaca
// segitiga bawah, jadi simetri divalidasi di sini.
func (l *LAPACKDense) Cholesky(a *tensor.Tensor) (*tensor.Tensor, error) {
	api, release, err := l.begin()
	if err != nil {
		return nil, err
	}
	defer release()
	av, dt, dims, err := readLAPACKNumbers(a)
	if err != nil {
		return nil, err
	}
	if len(dims) != 2 || dims[0] != dims[1] {
		return nil, fmt.Errorf("%w: LAPACK cholesky requires a square rank-2 matrix", errs.ErrInvalidShape)
	}
	if err := ensureFiniteLAPACK(av, "cholesky matrix"); err != nil {
		return nil, err
	}
	n := int(dims[0])
	tolerance := lapackRelativeTolerance(dt) * lapackMaxAbs(av)
	for i := 0; i < n; i++ {
		for j := 0; j < i; j++ {
			diff := av[i*n+j] - av[j*n+i]
			if diff > tolerance || diff < -tolerance {
				return nil, fmt.Errorf("%w: LAPACK cholesky requires a symmetric matrix", errs.ErrInvalidArgument)
			}
		}
	}
	if err := checkLAPACKDimensions(dims[0], dims[1]); err != nil {
		return nil, err
	}
	if n == 0 {
		return lapackTensor(dt, []float64{}, 0, 0)
	}
	ac := toColumnMajor(av, n, n)
	uplo := byte('L')
	nn, lda := int32(n), int32(n)
	info := int32(0)
	if dt == dtype.Float32 {
		af := float32Values(ac)
		api.spotrf(&uplo, &nn, &af[0], &lda, &info)
		runtime.KeepAlive(af)
		if err := checkLAPACKInfo("spotrf", info); err != nil {
			return nil, err
		}
		ac = float64Values(af)
	} else {
		api.dpotrf(&uplo, &nn, &ac[0], &lda, &info)
		runtime.KeepAlive(ac)
		if err := checkLAPACKInfo("dpotrf", info); err != nil {
			return nil, err
		}
	}
	out := make([]float64, n*n)
	for i := 0; i < n; i++ {
		for j := 0; j <= i; j++ {
			out[i*n+j] = ac[j*n+i]
		}
	}
	return lapackTensor(dt, out, int64(n), int64(n))
}

// LeastSquares menyelesaikan min ||A X - B|| memakai LAPACK xGELS. Untuk A
// underdetermined, LAPACK mengembalikan solusi minimum-norm.
func (l *LAPACKDense) LeastSquares(a, b *tensor.Tensor) (*tensor.Tensor, error) {
	api, release, err := l.begin()
	if err != nil {
		return nil, err
	}
	defer release()
	av, dt, adims, err := readLAPACKNumbers(a)
	if err != nil {
		return nil, err
	}
	if len(adims) != 2 {
		return nil, fmt.Errorf("%w: LAPACK least squares requires a rank-2 matrix", errs.ErrInvalidShape)
	}
	if err := ensureFiniteLAPACK(av, "least squares matrix"); err != nil {
		return nil, err
	}
	m, n := int(adims[0]), int(adims[1])
	bv, bdt, bdims, err := readLAPACKNumbers(b)
	if err != nil {
		return nil, err
	}
	if bdt != dt {
		return nil, fmt.Errorf("%w: least squares dtype mismatch %s and %s", errs.ErrInvalidShape, dt, bdt)
	}
	cols := 1
	switch len(bdims) {
	case 1:
		if bdims[0] != adims[0] {
			return nil, fmt.Errorf("%w: least squares rhs length %d != %d", errs.ErrInvalidShape, bdims[0], adims[0])
		}
	case 2:
		if bdims[0] != adims[0] {
			return nil, fmt.Errorf("%w: least squares rhs rows %d != %d", errs.ErrInvalidShape, bdims[0], adims[0])
		}
		cols = int(bdims[1])
	default:
		return nil, fmt.Errorf("%w: LAPACK least squares rhs must be rank-1 or rank-2", errs.ErrInvalidShape)
	}
	if err := ensureFiniteLAPACK(bv, "least squares rhs"); err != nil {
		return nil, err
	}
	if err := checkLAPACKDimensions(adims[0], adims[1], int64(cols)); err != nil {
		return nil, err
	}
	// Produk workspace least-squares (ldb*cols, n*cols) tidak boleh
	// diamplifikasi dari input kecil menjadi alokasi fatal: ldb=max(m,n)
	// dan cols berasal dari dimensi rhs, sehingga produk dapat jauh
	// melampaui ukuran input nyata (mis. A [1,1e6], B [1,1e6]).
	if err := checkLAPACKStagedProduct(int64(n), int64(cols), "least squares solution"); err != nil {
		return nil, err
	}
	if m == 0 || n == 0 || cols == 0 {
		zeros := make([]float64, n*cols)
		if len(bdims) == 1 {
			return lapackTensor(dt, zeros, int64(n))
		}
		return lapackTensor(dt, zeros, int64(n), int64(cols))
	}
	ldb := m
	if n > m {
		ldb = n
	}
	if err := checkLAPACKStagedProduct(int64(ldb), int64(cols), "least squares padded rhs"); err != nil {
		return nil, err
	}
	ac := toColumnMajor(av, m, n)
	bc := make([]float64, ldb*cols)
	for j := 0; j < cols; j++ {
		for i := 0; i < m; i++ {
			bc[j*ldb+i] = bv[j*m+i]
		}
	}
	trans := byte('N')
	mm, nn, nrhs := int32(m), int32(n), int32(cols)
	lda, ldb32 := int32(m), int32(ldb)
	info := int32(0)
	if dt == dtype.Float32 {
		af, bf := float32Values(ac), float32Values(bc)
		lwork := int32(-1)
		var query float32
		api.sgels(&trans, &mm, &nn, &nrhs, &af[0], &lda, &bf[0], &ldb32, &query, &lwork, &info)
		if err := checkLAPACKInfo("sgels workspace query", info); err != nil {
			return nil, err
		}
		lwork = int32(query)
		if lwork < 0 || int64(lwork) > stagedMaxElements {
			return nil, fmt.Errorf("%w: least squares float32 workspace %d exceeds limit %d", errs.ErrResourceExhausted, lwork, stagedMaxElements)
		}
		work := make([]float32, lwork)
		api.sgels(&trans, &mm, &nn, &nrhs, &af[0], &lda, &bf[0], &ldb32, &work[0], &lwork, &info)
		runtime.KeepAlive(af)
		runtime.KeepAlive(bf)
		runtime.KeepAlive(work)
		if err := checkLAPACKInfo("sgels", info); err != nil {
			return nil, err
		}
		bc = float64Values(bf)
	} else {
		lwork := int32(-1)
		var query float64
		api.dgels(&trans, &mm, &nn, &nrhs, &ac[0], &lda, &bc[0], &ldb32, &query, &lwork, &info)
		if err := checkLAPACKInfo("dgels workspace query", info); err != nil {
			return nil, err
		}
		lwork = int32(query)
		if lwork < 0 || int64(lwork) > stagedMaxElements {
			return nil, fmt.Errorf("%w: least squares float64 workspace %d exceeds limit %d", errs.ErrResourceExhausted, lwork, stagedMaxElements)
		}
		work := make([]float64, lwork)
		api.dgels(&trans, &mm, &nn, &nrhs, &ac[0], &lda, &bc[0], &ldb32, &work[0], &lwork, &info)
		runtime.KeepAlive(ac)
		runtime.KeepAlive(bc)
		runtime.KeepAlive(work)
		if err := checkLAPACKInfo("dgels", info); err != nil {
			return nil, err
		}
	}
	solution := make([]float64, n*cols)
	for j := 0; j < cols; j++ {
		for i := 0; i < n; i++ {
			solution[j*n+i] = bc[j*ldb+i]
		}
	}
	if len(bdims) == 1 {
		return lapackTensor(dt, solution, int64(n))
	}
	return lapackTensor(dt, solution, int64(n), int64(cols))
}
