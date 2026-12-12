package linalg

import (
	"fmt"
	"math"
	"sort"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// SVD menghitung singular value decomposition tereduksi A = U*diag(S)*V^T
// untuk matriks rank-2 m x n. U berukuran m x k, S vektor k, dan V^T k x n
// dengan k = min(m, n); singular value diurutkan menurun. Algoritma
// one-sided Jacobi: akurat untuk matriks kecil/menengah dan Pure Go.
// Ketidakkonvergenan dilaporkan dengan errs.ErrInvalidState.
func SVD(a *tensor.Tensor) (u, s, vt *tensor.Tensor, err error) {
	av, dt, dims, err := readMatrix(a)
	if err != nil {
		return nil, nil, nil, err
	}
	if err := ensureFinite(av, "svd input"); err != nil {
		return nil, nil, nil, err
	}
	m, n := dims[0], dims[1]
	uv, sv, vtv, err := svdDense(av, m, n)
	if err != nil {
		return nil, nil, nil, err
	}
	k := m
	if n < k {
		k = n
	}
	u, err = matrixFromFloat64(dt, uv, int64(m), int64(k))
	if err != nil {
		return nil, nil, nil, err
	}
	s, err = vectorFromFloat64(dt, sv)
	if err != nil {
		_ = u.Close()
		return nil, nil, nil, err
	}
	vt, err = matrixFromFloat64(dt, vtv, int64(k), int64(n))
	if err != nil {
		_ = u.Close()
		_ = s.Close()
		return nil, nil, nil, err
	}
	return u, s, vt, nil
}

// svdDense menghitung SVD tereduksi dari matriks row-major m x n (m,n >= 0).
func svdDense(a []float64, m, n int) ([]float64, []float64, []float64, error) {
	if m < 0 || n < 0 || len(a) != m*n {
		return nil, nil, nil, fmt.Errorf("%w: svd buffer size mismatch", errs.ErrInvalidArgument)
	}
	k := m
	if n < k {
		k = n
	}
	if k == 0 {
		return []float64{}, []float64{}, []float64{}, nil
	}
	// Penskalaan pangkat-dua sebelum Jacobi sisi-satu: alpha/beta/gamma
	// adalah jumlah kuadrat mentah yang overflow untuk entri besar.
	// Singular value diskalakan balik tepat sebelum pengembalian.
	work, scaleExp := scaledByPowerOfTwo(a)
	rows, cols := m, n
	transposed := false
	if rows < cols {
		work = transposeDense(work, rows, cols)
		rows, cols = cols, rows
		transposed = true
	}
	v := make([]float64, cols*cols)
	for i := 0; i < cols; i++ {
		v[i*cols+i] = 1
	}
	const eps = 2.220446049250313e-16
	const maxSweeps = 60
	converged := false
	for sweep := 0; sweep < maxSweeps; sweep++ {
		changed := false
		for p := 0; p < cols-1; p++ {
			for q := p + 1; q < cols; q++ {
				var alpha, beta, gamma float64
				for i := 0; i < rows; i++ {
					bp, bq := work[i*cols+p], work[i*cols+q]
					alpha += bp * bp
					beta += bq * bq
					gamma += bp * bq
				}
				if alpha == 0 || beta == 0 || math.Abs(gamma) <= eps*math.Sqrt(alpha*beta) {
					continue
				}
				zeta := (beta - alpha) / (2 * gamma)
				t := 1.0
				if zeta != 0 {
					t = math.Copysign(1, zeta) / (math.Abs(zeta) + math.Sqrt(1+zeta*zeta))
				}
				c := 1 / math.Sqrt(1+t*t)
				s := c * t
				for i := 0; i < rows; i++ {
					bp, bq := work[i*cols+p], work[i*cols+q]
					work[i*cols+p] = c*bp - s*bq
					work[i*cols+q] = s*bp + c*bq
				}
				for i := 0; i < cols; i++ {
					vp, vq := v[i*cols+p], v[i*cols+q]
					v[i*cols+p] = c*vp - s*vq
					v[i*cols+q] = s*vp + c*vq
				}
				changed = true
			}
		}
		if !changed {
			converged = true
			break
		}
	}
	if !converged {
		return nil, nil, nil, fmt.Errorf("%w: svd did not converge", errs.ErrInvalidState)
	}
	sing := make([]float64, cols)
	for j := 0; j < cols; j++ {
		var sum float64
		for i := 0; i < rows; i++ {
			sum += work[i*cols+j] * work[i*cols+j]
		}
		sing[j] = math.Sqrt(sum)
	}
	order := make([]int, cols)
	for i := range order {
		order[i] = i
	}
	sort.Slice(order, func(i, j int) bool { return sing[order[i]] > sing[order[j]] })
	sortedWork := make([]float64, rows*cols)
	sortedV := make([]float64, cols*cols)
	sortedS := make([]float64, cols)
	for newJ, oldJ := range order {
		sortedS[newJ] = sing[oldJ]
		for i := 0; i < rows; i++ {
			sortedWork[i*cols+newJ] = work[i*cols+oldJ]
		}
		for i := 0; i < cols; i++ {
			sortedV[i*cols+newJ] = v[i*cols+oldJ]
		}
	}
	work, v, sing = sortedWork, sortedV, sortedS
	u := make([]float64, rows*cols)
	tolerance := float64(rows) * eps * sing[0]
	for j := 0; j < cols; j++ {
		if sing[j] <= tolerance {
			continue
		}
		for i := 0; i < rows; i++ {
			u[i*cols+j] = work[i*cols+j] / sing[j]
		}
	}
	for j := 0; j < cols; j++ {
		if sing[j] > tolerance {
			continue
		}
		bestCandidate, bestNorm := -1, 0.0
		for candidate := 0; candidate < rows; candidate++ {
			residual := make([]float64, rows)
			residual[candidate] = 1
			orthogonalize(residual, u, rows, cols)
			if norm := frobenius(residual); norm > bestNorm {
				bestNorm, bestCandidate = norm, candidate
			}
		}
		if bestCandidate < 0 || bestNorm == 0 {
			return nil, nil, nil, fmt.Errorf("%w: svd failed to complete the left singular basis", errs.ErrInternal)
		}
		residual := make([]float64, rows)
		residual[bestCandidate] = 1
		orthogonalize(residual, u, rows, cols)
		norm := frobenius(residual)
		for i := 0; i < rows; i++ {
			u[i*cols+j] = residual[i] / norm
		}
	}
	vt := make([]float64, cols*cols)
	for i := 0; i < cols; i++ {
		for j := 0; j < cols; j++ {
			vt[i*cols+j] = v[j*cols+i]
		}
	}
	for i := range sing {
		sing[i] = math.Ldexp(sing[i], scaleExp)
	}
	if transposed {
		return v, sing, transposeDense(u, rows, cols), nil
	}
	return u, sing, vt, nil
}

// orthogonalize memproyeksikan residual keluar dari kolom-kolom basis.
func orthogonalize(residual, basis []float64, rows, cols int) {
	for c := 0; c < cols; c++ {
		var dot float64
		for i := 0; i < rows; i++ {
			dot += residual[i] * basis[i*cols+c]
		}
		for i := 0; i < rows; i++ {
			residual[i] -= dot * basis[i*cols+c]
		}
	}
}

// transposeDense memindahkan matriks row-major rows x cols menjadi cols x rows.
func transposeDense(values []float64, rows, cols int) []float64 {
	out := make([]float64, len(values))
	for i := 0; i < rows; i++ {
		for j := 0; j < cols; j++ {
			out[j*rows+i] = values[i*cols+j]
		}
	}
	return out
}
