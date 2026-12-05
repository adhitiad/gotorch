package linalg

import (
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// LU memfaktorisasi matriks A rank-2 menjadi P*A = L*U dengan partial pivoting.
// L adalah unit lower m x k, U upper k x n, dan P matriks permutasi m x m,
// dengan k = min(m, n). Pivot yang tepat nol (matriks singular) ditolak dengan
// errs.ErrInvalidState; matriks near-singular tetap difaktorisasi dan pemanggil
// harus memeriksa residual/kondisi.
func LU(a *tensor.Tensor) (l, u, p *tensor.Tensor, err error) {
	av, dt, dims, err := readMatrix(a)
	if err != nil {
		return nil, nil, nil, err
	}
	if err := ensureFinite(av, "lu input"); err != nil {
		return nil, nil, nil, err
	}
	m, n := dims[0], dims[1]
	k := m
	if n < k {
		k = n
	}
	lu := append([]float64(nil), av...)
	perm := make([]int, m)
	for i := range perm {
		perm[i] = i
	}
	for col := 0; col < k; col++ {
		pivot := col
		best := math.Abs(lu[col*n+col])
		for r := col + 1; r < m; r++ {
			if av := math.Abs(lu[r*n+col]); av > best {
				best = av
				pivot = r
			}
		}
		if best == 0 {
			return nil, nil, nil, fmt.Errorf("%w: matrix is singular at column %d", errs.ErrInvalidState, col)
		}
		if pivot != col {
			for j := 0; j < n; j++ {
				lu[col*n+j], lu[pivot*n+j] = lu[pivot*n+j], lu[col*n+j]
			}
			perm[col], perm[pivot] = perm[pivot], perm[col]
		}
		pv := lu[col*n+col]
		for r := col + 1; r < m; r++ {
			factor := lu[r*n+col] / pv
			lu[r*n+col] = factor
			if factor == 0 {
				continue
			}
			for j := col + 1; j < n; j++ {
				lu[r*n+j] -= factor * lu[col*n+j]
			}
		}
	}
	lv := make([]float64, m*k)
	for i := 0; i < m; i++ {
		for j := 0; j < k; j++ {
			switch {
			case i == j:
				lv[i*k+j] = 1
			case i > j:
				lv[i*k+j] = lu[i*n+j]
			}
		}
	}
	uv := make([]float64, k*n)
	for i := 0; i < k; i++ {
		for j := i; j < n; j++ {
			uv[i*n+j] = lu[i*n+j]
		}
	}
	pv := make([]float64, m*m)
	for i := 0; i < m; i++ {
		pv[i*m+perm[i]] = 1
	}
	l, err = matrixFromFloat64(dt, lv, int64(m), int64(k))
	if err != nil {
		return nil, nil, nil, err
	}
	u, err = matrixFromFloat64(dt, uv, int64(k), int64(n))
	if err != nil {
		_ = l.Close()
		return nil, nil, nil, err
	}
	p, err = matrixFromFloat64(dt, pv, int64(m), int64(m))
	if err != nil {
		_ = l.Close()
		_ = u.Close()
		return nil, nil, nil, err
	}
	return l, u, p, nil
}

// luSolveDense menyelesaikan A X = B memakai faktorisasi LU dengan partial
// pivoting. Pivot yang tepat nol ditolak; near-singular diteruskan.
func luSolveDense(a []float64, n int, b []float64, cols int) ([]float64, error) {
	if len(a) != n*n || len(b) != n*cols {
		return nil, fmt.Errorf("%w: solve buffer size mismatch", errs.ErrInvalidArgument)
	}
	if n == 0 {
		return []float64{}, nil
	}
	m := append([]float64(nil), a...)
	x := append([]float64(nil), b...)
	for col := 0; col < n; col++ {
		pivot := col
		best := math.Abs(m[col*n+col])
		for r := col + 1; r < n; r++ {
			if av := math.Abs(m[r*n+col]); av > best {
				best = av
				pivot = r
			}
		}
		if best == 0 {
			return nil, fmt.Errorf("%w: matrix is singular at column %d", errs.ErrInvalidState, col)
		}
		if pivot != col {
			for j := 0; j < n; j++ {
				m[col*n+j], m[pivot*n+j] = m[pivot*n+j], m[col*n+j]
			}
			for j := 0; j < cols; j++ {
				x[col*cols+j], x[pivot*cols+j] = x[pivot*cols+j], x[col*cols+j]
			}
		}
		pv := m[col*n+col]
		for r := col + 1; r < n; r++ {
			factor := m[r*n+col] / pv
			if factor == 0 {
				continue
			}
			for j := col; j < n; j++ {
				m[r*n+j] -= factor * m[col*n+j]
			}
			for j := 0; j < cols; j++ {
				x[r*cols+j] -= factor * x[col*cols+j]
			}
		}
	}
	for i := n - 1; i >= 0; i-- {
		pv := m[i*n+i]
		for j := 0; j < cols; j++ {
			sum := x[i*cols+j]
			for k := i + 1; k < n; k++ {
				sum -= m[i*n+k] * x[k*cols+j]
			}
			x[i*cols+j] = sum / pv
		}
	}
	return x, nil
}
