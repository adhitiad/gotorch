package linalg

import (
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Cholesky menghitung faktor Cholesky lower L untuk matriks simetris positif
// definit A rank-2 persegi, sehingga A = L*L^T. Input non-simetris ditolak
// dengan errs.ErrInvalidArgument; matriks yang bukan positif definit ditolak
// dengan errs.ErrInvalidState.
func Cholesky(a *tensor.Tensor) (*tensor.Tensor, error) {
	av, dt, dims, err := readMatrix(a)
	if err != nil {
		return nil, err
	}
	if dims[0] != dims[1] {
		return nil, fmt.Errorf("%w: cholesky requires a square matrix, got %dx%d", errs.ErrInvalidShape, dims[0], dims[1])
	}
	if err := ensureFinite(av, "cholesky input"); err != nil {
		return nil, err
	}
	n := dims[0]
	tolerance := relativeTolerance(dt) * maxAbs(av)
	for i := 0; i < n; i++ {
		for j := 0; j < i; j++ {
			if math.Abs(av[i*n+j]-av[j*n+i]) > tolerance {
				return nil, fmt.Errorf("%w: cholesky requires a symmetric matrix", errs.ErrInvalidArgument)
			}
		}
	}
	l := make([]float64, n*n)
	for i := 0; i < n; i++ {
		for j := 0; j <= i; j++ {
			sum := av[i*n+j]
			for k := 0; k < j; k++ {
				sum -= l[i*n+k] * l[j*n+k]
			}
			if i == j {
				if sum <= 0 {
					return nil, fmt.Errorf("%w: matrix is not positive definite at index %d", errs.ErrInvalidState, i)
				}
				l[i*n+i] = math.Sqrt(sum)
				continue
			}
			l[i*n+j] = sum / l[j*n+j]
		}
	}
	return matrixFromFloat64(dt, l, int64(n), int64(n))
}
