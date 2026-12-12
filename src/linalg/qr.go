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
	// Reflektor disimpan sebagai vektor satuan (hasil penskalaan) dengan
	// biaya memori m*k — sama dengan ukuran Q tereduksi — bukan membangun
	// Q penuh m*m yang dapat melampaui input jauh (matriks tinggi-kurus).
	units := make([][]float64, k)
	v := make([]float64, m)
	for j := 0; j < k; j++ {
		scale := 0.0
		for i := j; i < m; i++ {
			if ax := math.Abs(rv[i*n+j]); ax > scale {
				scale = ax
			}
		}
		if scale == 0 {
			continue
		}
		ssq := 0.0
		for i := j; i < m; i++ {
			r := rv[i*n+j] / scale
			ssq += r * r
		}
		norm := scale * math.Sqrt(ssq)
		alpha := -math.Copysign(norm, rv[j*n+j])
		for i := j; i < m; i++ {
			v[i] = rv[i*n+j]
		}
		v[j] -= alpha
		if !normalizeSegment(v, j) {
			continue
		}
		unit := make([]float64, m)
		copy(unit[j:], v[j:])
		units[j] = unit
		for col := j; col < n; col++ {
			var dot float64
			for i := j; i < m; i++ {
				dot += unit[i] * rv[i*n+col]
			}
			factor := 2 * dot
			for i := j; i < m; i++ {
				rv[i*n+col] -= factor * unit[i]
			}
		}
	}
	// Q tereduksi = H_0 H_1 ... H_{k-1} [I_k; 0]: terapkan reflektor dari
	// yang terakhir ke pertama pada identitas m x k.
	qvReduced := make([]float64, m*k)
	for i := 0; i < k; i++ {
		qvReduced[i*k+i] = 1
	}
	for j := k - 1; j >= 0; j-- {
		unit := units[j]
		if unit == nil {
			continue
		}
		for col := 0; col < k; col++ {
			var dot float64
			for i := j; i < m; i++ {
				dot += unit[i] * qvReduced[i*k+col]
			}
			factor := 2 * dot
			for i := j; i < m; i++ {
				qvReduced[i*k+col] -= factor * unit[i]
			}
		}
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
