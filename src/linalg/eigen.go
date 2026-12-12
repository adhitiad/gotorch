package linalg

import (
	"fmt"
	"math"
	"sort"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Eigen menghitung dekomposisi eigen matriks *simetris* rank-2 persegi:
// A = V*diag(values)*V^T dengan V ortogonal (kolom eigenvector) dan nilai eigen
// diurutkan menaik. Rotasi Jacobi dipakai karena stabil untuk matriks simetris.
// Matriks non-simetris ditolak dengan errs.ErrUnsupportedOperation karena
// dekomposisi eigen umum membutuhkan bentuk Schur (belum diimplementasikan);
// ketidakkonvergenan dilaporkan dengan errs.ErrInvalidState.
func Eigen(a *tensor.Tensor) (values, vectors *tensor.Tensor, err error) {
	av, dt, dims, err := readMatrix(a)
	if err != nil {
		return nil, nil, err
	}
	if dims[0] != dims[1] {
		return nil, nil, fmt.Errorf("%w: eigen requires a square matrix, got %dx%d", errs.ErrInvalidShape, dims[0], dims[1])
	}
	if err := ensureFinite(av, "eigen input"); err != nil {
		return nil, nil, err
	}
	n := dims[0]
	tolerance := relativeTolerance(dt) * maxAbs(av)
	for i := 0; i < n; i++ {
		for j := 0; j < i; j++ {
			if math.Abs(av[i*n+j]-av[j*n+i]) > tolerance {
				return nil, nil, fmt.Errorf("%w: general non-symmetric eigen decomposition is not implemented; input must be symmetric", errs.ErrUnsupportedOperation)
			}
		}
	}
	// Penskalaan pangkat-dua sebelum Jacobi: norma Frobenius target dan
	// jumlah kuadrat off-diagonal mentah overflow ke +Inf untuk entri
	// ~1e308, yang membuat kriteria konvergensi selalu benar. Nilai
	// eigen diskalakan balik saat dibaca dari diagonal.
	m, scaleExp := scaledByPowerOfTwo(av)
	v := make([]float64, n*n)
	for i := 0; i < n; i++ {
		v[i*n+i] = 1
	}
	scale := frobenius(m)
	target := relativeTolerance(dt) * scale
	const maxSweeps = 100
	converged := false
	for sweep := 0; sweep < maxSweeps; sweep++ {
		var off2 float64
		for i := 0; i < n; i++ {
			for j := i + 1; j < n; j++ {
				off2 += m[i*n+j] * m[i*n+j]
			}
		}
		if math.Sqrt(off2) <= target {
			converged = true
			break
		}
		skip := target / float64(n+1)
		for p := 0; p < n-1; p++ {
			for q := p + 1; q < n; q++ {
				apq := m[p*n+q]
				if math.Abs(apq) <= skip {
					continue
				}
				theta := (m[q*n+q] - m[p*n+p]) / (2 * apq)
				t := 1.0
				if theta != 0 {
					t = math.Copysign(1, theta) / (math.Abs(theta) + math.Sqrt(1+theta*theta))
				}
				c := 1 / math.Sqrt(1+t*t)
				s := t * c
				app, aqq := m[p*n+p], m[q*n+q]
				m[p*n+p] = app - t*apq
				m[q*n+q] = aqq + t*apq
				m[p*n+q] = 0
				m[q*n+p] = 0
				for k := 0; k < n; k++ {
					if k == p || k == q {
						continue
					}
					akp, akq := m[k*n+p], m[k*n+q]
					m[k*n+p] = c*akp - s*akq
					m[k*n+q] = s*akp + c*akq
					m[p*n+k] = m[k*n+p]
					m[q*n+k] = m[k*n+q]
				}
				for k := 0; k < n; k++ {
					vkp, vkq := v[k*n+p], v[k*n+q]
					v[k*n+p] = c*vkp - s*vkq
					v[k*n+q] = s*vkp + c*vkq
				}
			}
		}
	}
	if !converged {
		return nil, nil, fmt.Errorf("%w: eigen decomposition did not converge", errs.ErrInvalidState)
	}
	eigenvalues := make([]float64, n)
	for i := 0; i < n; i++ {
		eigenvalues[i] = math.Ldexp(m[i*n+i], scaleExp)
	}
	order := make([]int, n)
	for i := range order {
		order[i] = i
	}
	sort.Slice(order, func(i, j int) bool { return eigenvalues[order[i]] < eigenvalues[order[j]] })
	sortedValues := make([]float64, n)
	sortedVectors := make([]float64, n*n)
	for newJ, oldJ := range order {
		sortedValues[newJ] = eigenvalues[oldJ]
		for i := 0; i < n; i++ {
			sortedVectors[i*n+newJ] = v[i*n+oldJ]
		}
	}
	values, err = vectorFromFloat64(dt, sortedValues)
	if err != nil {
		return nil, nil, err
	}
	vectors, err = matrixFromFloat64(dt, sortedVectors, int64(n), int64(n))
	if err != nil {
		_ = values.Close()
		return nil, nil, err
	}
	return values, vectors, nil
}
