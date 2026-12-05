package linalg

import (
	"fmt"
	"math"
	"math/cmplx"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// complexTensorFrom membangun tensor kompleks dari nilai complex128. Input
// float32 menghasilkan Complex64; input float64 menghasilkan Complex128.
func complexTensorFrom(dt dtype.DType, values []complex128, dims ...int64) (*tensor.Tensor, error) {
	switch dt {
	case dtype.Float32:
		out := make([]complex64, len(values))
		for i, v := range values {
			out[i] = complex64(v)
		}
		return tensor.From(out, dims...)
	case dtype.Float64:
		return tensor.From(values, dims...)
	default:
		return nil, fmt.Errorf("%w: complex output from %s", errs.ErrUnsupportedDType, dt)
	}
}

// complexMatMul mengalikan matriks kompleks row-major m x k dengan k x n.
func complexMatMul(a []complex128, m, k int, b []complex128, n int) []complex128 {
	out := make([]complex128, m*n)
	for i := 0; i < m; i++ {
		for kk := 0; kk < k; kk++ {
			aik := a[i*k+kk]
			if aik == 0 {
				continue
			}
			for j := 0; j < n; j++ {
				out[i*n+j] += aik * b[kk*n+j]
			}
		}
	}
	return out
}

// complexAdjoint mengembalikan transpose konjugat dari matriks m x n.
func complexAdjoint(a []complex128, m, n int) []complex128 {
	out := make([]complex128, m*n)
	for i := 0; i < m; i++ {
		for j := 0; j < n; j++ {
			out[j*m+i] = cmplx.Conj(a[i*n+j])
		}
	}
	return out
}

// complexIdentity membangun matriks identitas kompleks n x n.
func complexIdentity(n int) []complex128 {
	out := make([]complex128, n*n)
	for i := 0; i < n; i++ {
		out[i*n+i] = 1
	}
	return out
}

// complexFrobenius menghitung norma Frobenius matriks kompleks.
func complexFrobenius(values []complex128) float64 {
	var sum float64
	for _, v := range values {
		sum += real(v)*real(v) + imag(v)*imag(v)
	}
	return math.Sqrt(sum)
}

// complexMaxAbs mengembalikan magnitudo terbesar.
func complexMaxAbs(values []complex128) float64 {
	scale := 0.0
	for _, v := range values {
		if a := cmplx.Abs(v); a > scale {
			scale = a
		}
	}
	return scale
}

// complexGivens menghitung rotasi uniter G = [[c, s], [-conj(s), c]] dengan c
// real sehingga G [x; y] = [r; 0].
func complexGivens(x, y complex128) (c float64, s complex128) {
	if y == 0 {
		return 1, 0
	}
	if x == 0 {
		return 0, cmplx.Conj(y) / complex(cmplx.Abs(y), 0)
	}
	ax, ay := cmplx.Abs(x), cmplx.Abs(y)
	r := math.Hypot(ax, ay)
	return ax / r, x * cmplx.Conj(y) / complex(r*ax, 0)
}

// unitPhase mengembalikan faktor fase agar komponen terbesar menjadi real
// positif. Vektor nol dikembalikan tanpa perubahan.
func unitPhase(v []complex128) []complex128 {
	out := append([]complex128(nil), v...)
	best, bestMag := -1, 0.0
	for i, value := range out {
		if mag := cmplx.Abs(value); mag > bestMag {
			best, bestMag = i, mag
		}
	}
	if best < 0 || bestMag == 0 {
		return out
	}
	phase := cmplx.Conj(out[best]) / complex(bestMag, 0)
	for i := range out {
		out[i] *= phase
	}
	return out
}

// normalizeComplex membagi vektor dengan norma-2-nya.
func normalizeComplex(v []complex128) ([]complex128, error) {
	norm := complexFrobenius(v)
	if norm == 0 || math.IsNaN(norm) || math.IsInf(norm, 0) {
		return nil, fmt.Errorf("%w: cannot normalize a zero or non-finite eigenvector", errs.ErrInvalidState)
	}
	out := make([]complex128, len(v))
	for i, value := range v {
		out[i] = value / complex(norm, 0)
	}
	return out, nil
}

// complexNullVector mencari vektor null tak nol dari matriks kompleks n x n
// dengan eliminasi Gaussian partial pivoting. Matriks full rank ditolak.
func complexNullVector(matrix []complex128, n int) ([]complex128, error) {
	if n == 0 {
		return nil, errs.ErrInvalidShape
	}
	a := append([]complex128(nil), matrix...)
	tolerance := 1e-12 * complexMaxAbs(a)
	if tolerance == 0 {
		tolerance = 1e-300
	}
	pivotRows := make([]int, 0, n)
	pivotCols := make([]int, 0, n)
	row := 0
	for col := 0; col < n && row < n; col++ {
		best, bestMag := row, cmplx.Abs(a[row*n+col])
		for r := row + 1; r < n; r++ {
			if mag := cmplx.Abs(a[r*n+col]); mag > bestMag {
				best, bestMag = r, mag
			}
		}
		if bestMag <= tolerance {
			continue
		}
		if best != row {
			for j := 0; j < n; j++ {
				a[row*n+j], a[best*n+j] = a[best*n+j], a[row*n+j]
			}
		}
		pivot := a[row*n+col]
		for r := row + 1; r < n; r++ {
			factor := a[r*n+col] / pivot
			if factor == 0 {
				continue
			}
			for j := col; j < n; j++ {
				a[r*n+j] -= factor * a[row*n+j]
			}
		}
		pivotRows = append(pivotRows, row)
		pivotCols = append(pivotCols, col)
		row++
	}
	if len(pivotCols) == n {
		return nil, fmt.Errorf("%w: matrix is full rank; no null vector", errs.ErrInvalidState)
	}
	isPivot := make([]bool, n)
	for _, col := range pivotCols {
		isPivot[col] = true
	}
	free := -1
	for j := n - 1; j >= 0; j-- {
		if !isPivot[j] {
			free = j
			break
		}
	}
	if free < 0 {
		return nil, errs.ErrInvalidState
	}
	y := make([]complex128, n)
	y[free] = 1
	for p := len(pivotCols) - 1; p >= 0; p-- {
		r, col := pivotRows[p], pivotCols[p]
		var sum complex128
		for j := col + 1; j < n; j++ {
			sum += a[r*n+j] * y[j]
		}
		y[col] = -sum / a[r*n+col]
	}
	return normalizeComplex(y)
}
