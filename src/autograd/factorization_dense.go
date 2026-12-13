package autograd

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
)

// denseMatMul mengalikan matriks row-major m x k dengan k x n.
func denseMatMul(a []float64, m, k int, b []float64, n int) []float64 {
	out := make([]float64, m*n)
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

// denseTranspose memindahkan matriks row-major m x n menjadi n x m.
func denseTranspose(a []float64, m, n int) []float64 {
	out := make([]float64, m*n)
	for i := 0; i < m; i++ {
		for j := 0; j < n; j++ {
			out[j*m+i] = a[i*n+j]
		}
	}
	return out
}

// solveUpperDense menyelesaikan U X = B untuk U upper n x n dan B n x cols.
func solveUpperDense(u []float64, n int, b []float64, cols int) ([]float64, error) {
	x := append([]float64(nil), b...)
	for i := n - 1; i >= 0; i-- {
		pivot := u[i*n+i]
		if pivot == 0 {
			return nil, fmt.Errorf("%w: singular triangular factor at index %d", errs.ErrInvalidState, i)
		}
		for c := 0; c < cols; c++ {
			sum := x[i*cols+c]
			for k := i + 1; k < n; k++ {
				sum -= u[i*n+k] * x[k*cols+c]
			}
			x[i*cols+c] = sum / pivot
		}
	}
	return x, nil
}

// solveLowerUnitDense menyelesaikan L X = B untuk L unit lower n x n.
func solveLowerUnitDense(l []float64, n int, b []float64, cols int) ([]float64, error) {
	x := append([]float64(nil), b...)
	for i := 0; i < n; i++ {
		if l[i*n+i] == 0 {
			return nil, fmt.Errorf("%w: singular triangular factor at index %d", errs.ErrInvalidState, i)
		}
		for c := 0; c < cols; c++ {
			sum := x[i*cols+c]
			for k := 0; k < i; k++ {
				sum -= l[i*n+k] * x[k*cols+c]
			}
			x[i*cols+c] = sum / l[i*n+i]
		}
	}
	return x, nil
}

// solveLowerDense menyelesaikan L X = B untuk L lower n x n (diagonal non-nol).
func solveLowerDense(l []float64, n int, b []float64, cols int) ([]float64, error) {
	x := append([]float64(nil), b...)
	for i := 0; i < n; i++ {
		pivot := l[i*n+i]
		if pivot == 0 {
			return nil, fmt.Errorf("%w: singular triangular factor at index %d", errs.ErrInvalidState, i)
		}
		for c := 0; c < cols; c++ {
			sum := x[i*cols+c]
			for k := 0; k < i; k++ {
				sum -= l[i*n+k] * x[k*cols+c]
			}
			x[i*cols+c] = sum / pivot
		}
	}
	return x, nil
}

// trilHalfDiag mengambil segitiga bawah dengan diagonal dibagi dua.
func trilHalfDiag(a []float64, n int) []float64 {
	out := make([]float64, n*n)
	for i := 0; i < n; i++ {
		for j := 0; j <= i; j++ {
			v := a[i*n+j]
			if i == j {
				v *= 0.5
			}
			out[i*n+j] = v
		}
	}
	return out
}

// strictLower mengambil segitiga bawah tanpa diagonal.
func strictLower(a []float64, n int) []float64 {
	out := make([]float64, n*n)
	for i := 1; i < n; i++ {
		for j := 0; j < i; j++ {
			out[i*n+j] = a[i*n+j]
		}
	}
	return out
}

// upperPart mengambil segitiga atas termasuk diagonal.
func upperPart(a []float64, n int) []float64 {
	out := make([]float64, n*n)
	for i := 0; i < n; i++ {
		for j := i; j < n; j++ {
			out[i*n+j] = a[i*n+j]
		}
	}
	return out
}

// symmetrize mengembalikan (A + A^T)/2.
func symmetrize(a []float64, n int) []float64 {
	out := make([]float64, n*n)
	for i := 0; i < n; i++ {
		for j := 0; j < n; j++ {
			out[i*n+j] = 0.5 * (a[i*n+j] + a[j*n+i])
		}
	}
	return out
}

// sameDims melaporkan apakah dua shape identik.
func sameDims(a, b []int64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
