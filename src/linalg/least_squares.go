package linalg

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// LeastSquares menyelesaikan masalah kuadrat terkecil min ||A*X - B||_2 untuk A
// rank-2 m x n dan B rank-1 (m) atau rank-2 (m x k), mengembalikan X berukuran
// n atau n x k. Solusi minimum-norm dipakai saat A rank-deficient: SVD dengan
// toleransi max(m,n)*eps*s_max, sehingga singular value kecil dianggap nol.
func LeastSquares(a, b *tensor.Tensor) (*tensor.Tensor, error) {
	av, adt, aDims, err := readMatrix(a)
	if err != nil {
		return nil, err
	}
	if err := ensureFinite(av, "least squares matrix"); err != nil {
		return nil, err
	}
	m, n := aDims[0], aDims[1]
	if b == nil {
		return nil, errs.ErrInvalidArgument
	}
	meta, err := b.Metadata()
	if err != nil {
		return nil, err
	}
	switch meta.Shape().Rank() {
	case 1:
		bv, bdt, bm, err := readVector(b)
		if err != nil {
			return nil, err
		}
		if bdt != adt {
			return nil, fmt.Errorf("%w: least squares dtype mismatch %s and %s", errs.ErrInvalidShape, adt, bdt)
		}
		if bm != m {
			return nil, fmt.Errorf("%w: least squares dimension mismatch %d and %d", errs.ErrInvalidShape, m, bm)
		}
		if err := ensureFinite(bv, "least squares right-hand side"); err != nil {
			return nil, err
		}
		x, err := leastSquaresDense(av, bv, m, n, 1)
		if err != nil {
			return nil, err
		}
		return vectorFromFloat64(adt, x)
	case 2:
		bm, bdt, bDims, err := readMatrix(b)
		if err != nil {
			return nil, err
		}
		if bdt != adt {
			return nil, fmt.Errorf("%w: least squares dtype mismatch %s and %s", errs.ErrInvalidShape, adt, bdt)
		}
		if bDims[0] != m {
			return nil, fmt.Errorf("%w: least squares dimension mismatch %d and %d", errs.ErrInvalidShape, m, bDims[0])
		}
		if err := ensureFinite(bm, "least squares right-hand side"); err != nil {
			return nil, err
		}
		x, err := leastSquaresDense(av, bm, m, n, bDims[1])
		if err != nil {
			return nil, err
		}
		return matrixFromFloat64(adt, x, int64(n), int64(bDims[1]))
	default:
		return nil, fmt.Errorf("%w: least squares rhs must be rank-1 or rank-2, got rank %d", errs.ErrInvalidShape, meta.Shape().Rank())
	}
}

// leastSquaresDense menghitung solusi minimum-norm via SVD.
func leastSquaresDense(a, b []float64, m, n, cols int) ([]float64, error) {
	// x berukuran n*cols dapat teramplifikasi jauh melampaui input
	// (mis. A 1xN dengan B 1xN); batasi sebelum alokasi apa pun.
	xCount, err := checkedAllocCount([]int64{int64(n), int64(cols)}, 8)
	if err != nil {
		return nil, err
	}
	u, s, vt, err := svdDense(a, m, n)
	if err != nil {
		return nil, err
	}
	k := m
	if n < k {
		k = n
	}
	x := make([]float64, xCount)
	if k == 0 {
		return x, nil
	}
	const eps = 2.220446049250313e-16
	limit := float64(m)
	if n > m {
		limit = float64(n)
	}
	limit *= eps * s[0]
	utb := make([]float64, k*cols)
	for i := 0; i < k; i++ {
		for c := 0; c < cols; c++ {
			var sum float64
			for r := 0; r < m; r++ {
				sum += u[r*k+i] * b[r*cols+c]
			}
			utb[i*cols+c] = sum
		}
	}
	for i := 0; i < k; i++ {
		for c := 0; c < cols; c++ {
			if s[i] > limit {
				utb[i*cols+c] /= s[i]
			} else {
				utb[i*cols+c] = 0
			}
		}
	}
	for i := 0; i < n; i++ {
		for c := 0; c < cols; c++ {
			var sum float64
			for j := 0; j < k; j++ {
				sum += vt[j*n+i] * utb[j*cols+c]
			}
			x[i*cols+c] = sum
		}
	}
	return x, nil
}
