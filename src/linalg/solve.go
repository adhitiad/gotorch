package linalg

import (
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Solve menyelesaikan sistem linear A x = b untuk A rank-2 persegi
// (float32/float64) dan b rank-1 atau rank-2. Solusi memakai eliminasi
// Gaussian dengan partial pivoting; matriks singular/near-singular ditolak.
// Output mempertahankan dtype dan rank b (rank-1 -> vektor, rank-2 -> matriks).
func Solve(a, b *tensor.Tensor) (*tensor.Tensor, error) {
	am, adt, adims, err := readMatrix(a)
	if err != nil {
		return nil, err
	}
	if err := ensureFinite(am, "solve matrix"); err != nil {
		return nil, err
	}
	if adims[0] != adims[1] {
		return nil, fmt.Errorf("%w: solve requires square matrix, got %dx%d", errs.ErrInvalidShape, adims[0], adims[1])
	}
	n := adims[0]

	meta, err := b.Metadata()
	if err != nil {
		return nil, err
	}
	switch meta.Shape().Rank() {
	case 1:
		bv, bdt, bn, err := readVector(b)
		if err != nil {
			return nil, err
		}
		if bdt != adt {
			return nil, fmt.Errorf("%w: solve dtype mismatch %s and %s", errs.ErrInvalidShape, adt, bdt)
		}
		if bn != n {
			return nil, fmt.Errorf("%w: solve dimension mismatch %d and %d", errs.ErrInvalidShape, n, bn)
		}
		if err := ensureFinite(bv, "solve rhs"); err != nil {
			return nil, err
		}
		x, err := solveDense(am, n, bv, 1)
		if err != nil {
			return nil, err
		}
		return vectorFromFloat64(adt, x)
	case 2:
		bm, bdt, bdims, err := readMatrix(b)
		if err != nil {
			return nil, err
		}
		if bdt != adt {
			return nil, fmt.Errorf("%w: solve dtype mismatch %s and %s", errs.ErrInvalidShape, adt, bdt)
		}
		if bdims[0] != n {
			return nil, fmt.Errorf("%w: solve dimension mismatch %d and %d", errs.ErrInvalidShape, n, bdims[0])
		}
		if err := ensureFinite(bm, "solve rhs"); err != nil {
			return nil, err
		}
		x, err := solveDense(am, n, bm, bdims[1])
		if err != nil {
			return nil, err
		}
		return matrixFromFloat64(adt, x, int64(n), int64(bdims[1]))
	default:
		return nil, fmt.Errorf("%w: solve rhs must be rank-1 or rank-2, got rank %d", errs.ErrInvalidShape, meta.Shape().Rank())
	}
}

// solveDense menyelesaikan A X = B dengan B berukuran n x cols (row-major).
func solveDense(a []float64, n int, b []float64, cols int) ([]float64, error) {
	if n == 0 {
		return []float64{}, nil
	}
	if len(a) != n*n || len(b) != n*cols {
		return nil, fmt.Errorf("%w: solve buffer size mismatch", errs.ErrInvalidArgument)
	}
	m := append([]float64(nil), a...)
	x := append([]float64(nil), b...)
	// Ekuilibrasi baris pangkat-dua (eksak) sebelum eliminasi: tanpa
	// ini toleransi singular global 1e-12*scale menolak matriks
	// diagonal diag(1e20, 1) yang eliminasinya eksak.
	for i := 0; i < n; i++ {
		rowMax := 0.0
		for j := 0; j < n; j++ {
			if av := math.Abs(m[i*n+j]); av > rowMax {
				rowMax = av
			}
		}
		if rowMax == 0 {
			continue
		}
		_, exp := math.Frexp(rowMax)
		for j := 0; j < n; j++ {
			m[i*n+j] = math.Ldexp(m[i*n+j], -exp)
		}
		for c := 0; c < cols; c++ {
			x[i*cols+c] = math.Ldexp(x[i*cols+c], -exp)
		}
	}
	scale := 0.0
	for _, v := range m {
		if av := math.Abs(v); av > scale {
			scale = av
		}
	}
	tol := 1e-12 * scale
	if tol == 0 {
		tol = 1e-300
	}
	for col := 0; col < n; col++ {
		pivot := col
		best := math.Abs(m[col*n+col])
		for r := col + 1; r < n; r++ {
			if av := math.Abs(m[r*n+col]); av > best {
				best = av
				pivot = r
			}
		}
		if best <= tol {
			return nil, fmt.Errorf("%w: singular or ill-conditioned matrix", errs.ErrInvalidState)
		}
		if pivot != col {
			for j := col; j < n; j++ {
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
