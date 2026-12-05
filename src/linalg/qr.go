package linalg

import (
	"math"

	"github.com/adhitiad/gotorch/src/tensor"
)

// QR menghitung faktorisasi QR tereduksi A = Q*R untuk matriks rank-2 m x n
// memakai reflektor Householder. Q berukuran m x k dan R k x n dengan
// k = min(m, n). Kolom yang seluruhnya nol dilewati tanpa error.
func QR(a *tensor.Tensor) (q, r *tensor.Tensor, err error) {
	av, dt, dims, err := readMatrix(a)
	if err != nil {
		return nil, nil, err
	}
	if err := ensureFinite(av, "qr input"); err != nil {
		return nil, nil, err
	}
	m, n := dims[0], dims[1]
	k := m
	if n < k {
		k = n
	}
	rv := append([]float64(nil), av...)
	qv := make([]float64, m*m)
	for i := 0; i < m; i++ {
		qv[i*m+i] = 1
	}
	v := make([]float64, m)
	for j := 0; j < k; j++ {
		var norm2 float64
		for i := j; i < m; i++ {
			norm2 += rv[i*n+j] * rv[i*n+j]
		}
		if norm2 == 0 {
			continue
		}
		norm := math.Sqrt(norm2)
		alpha := -math.Copysign(norm, rv[j*n+j])
		v[j] = rv[j*n+j] - alpha
		for i := j + 1; i < m; i++ {
			v[i] = rv[i*n+j]
		}
		var vnorm2 float64
		for i := j; i < m; i++ {
			vnorm2 += v[i] * v[i]
		}
		if vnorm2 == 0 {
			continue
		}
		for col := j; col < n; col++ {
			var dot float64
			for i := j; i < m; i++ {
				dot += v[i] * rv[i*n+col]
			}
			factor := 2 * dot / vnorm2
			for i := j; i < m; i++ {
				rv[i*n+col] -= factor * v[i]
			}
		}
		for row := 0; row < m; row++ {
			var dot float64
			for i := j; i < m; i++ {
				dot += qv[row*m+i] * v[i]
			}
			factor := 2 * dot / vnorm2
			for i := j; i < m; i++ {
				qv[row*m+i] -= factor * v[i]
			}
		}
	}
	qvReduced := make([]float64, m*k)
	for i := 0; i < m; i++ {
		copy(qvReduced[i*k:(i+1)*k], qv[i*m:i*m+k])
	}
	rvReduced := make([]float64, k*n)
	copy(rvReduced, rv[:k*n])
	q, err = matrixFromFloat64(dt, qvReduced, int64(m), int64(k))
	if err != nil {
		return nil, nil, err
	}
	r, err = matrixFromFloat64(dt, rvReduced, int64(k), int64(n))
	if err != nil {
		_ = q.Close()
		return nil, nil, err
	}
	return q, r, nil
}
