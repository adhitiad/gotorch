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

// complexFrobenius menghitung norma Frobenius matriks kompleks dengan
// penskalaan magnitudo maksimum: jumlah kuadrat mentah overflow ke Inf
// untuk komponen ~1e200 (mis. eigenvector [1e200, 1] yang sah).
func complexFrobenius(values []complex128) float64 {
	scale := complexMaxAbs(values)
	if scale == 0 || math.IsInf(scale, 0) || math.IsNaN(scale) {
		return scale
	}
	var sum float64
	for _, v := range values {
		re := real(v) / scale
		im := imag(v) / scale
		sum += re*re + im*im
	}
	return scale * math.Sqrt(sum)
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
	// s = x·conj(y)/(r·ax) dihitung sebagai (x/ax)·(conj(y)/r): produk
	// x·conj(y) mentah overflow ke Inf untuk |x|,|y| ~1e200.
	s = complex(real(x)/ax, imag(x)/ax) * complex(real(y)/r, -imag(y)/r)
	return ax / r, s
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

// complexTriangularNullVector mencari vektor null tak nol y untuk
// T - lambda*I, dengan T matriks segitiga atas n x n (bentuk Schur
// kompleks) dan lambda = T[eigIndex,eigIndex]. Entri di bawah
// diagonal (residu rounding Schur pada level eps*||T||) diabaikan.
//
// Metode segmen ala back-substitution triangular: mulai dari indeks
// s terkecil <= eigIndex dengan T[s,s] == lambda persis, tetapkan
// y[s] = 1 dan y[j] = 0 untuk j > s. Baris > s terpenuhi trivially,
// baris s menjadi 0, dan baris < s tidak pernah membagi dengan nol
// karena s adalah kemunculan pertama nilai eigen tersebut. Cara ini
// menangani nilai eigen berulang/defektif (menghasilkan satu
// eigenvector valid, tidak harus basis) dan matriks berskala campur
// ekstrem tanpa toleransi absolut global yang dapat membuang pivot
// sah (regresi B3: kolom berskala 1 di samping entri 1e200).
//
// Komponen disimpan pada skala bersama pangkat-dua: setiap kali
// komponen baru melampaui magnitudo semua komponen sebelumnya,
// seluruh vektor parsial diskalakan ulang (transformasi homogen,
// persamaan yang sudah diproses tetap berlaku) sehingga produk dan
// hasil bagi tidak overflow ke Inf untuk entri ~1e200.
func complexTriangularNullVector(t []complex128, n, eigIndex int) ([]complex128, error) {
	if n == 0 || eigIndex < 0 || eigIndex >= n {
		return nil, errs.ErrInvalidShape
	}
	lambda := t[eigIndex*n+eigIndex]
	start := eigIndex
	for j := 0; j < eigIndex; j++ {
		if t[j*n+j] == lambda {
			start = j
			break
		}
	}
	y := make([]complex128, n)
	y[start] = 1
	assignedMax := 1.0
	for i := start - 1; i >= 0; i-- {
		diag := t[i*n+i] - lambda
		if diag == 0 {
			return nil, fmt.Errorf("%w: triangular null vector hit a zero diagonal above the first occurrence", errs.ErrInvalidState)
		}
		rowMax := 0.0
		for j := i; j <= start; j++ {
			if av := cmplx.Abs(t[i*n+j]); av > rowMax {
				rowMax = av
			}
		}
		rowFactor := 1.0
		if rowMax > 0 && !math.IsInf(rowMax, 0) && !math.IsNaN(rowMax) {
			_, exp := math.Frexp(rowMax)
			rowFactor = math.Ldexp(1, -exp)
		}
		dScaled := complex(real(diag)*rowFactor, imag(diag)*rowFactor)
		dominant := func() {
			// Komponen y[i] mendominasi seluruh komponen sebelumnya
			// dengan rasio di luar rentang float64; komponen lama
			// dapat diabaikan pada presisi yang representable.
			for j := i + 1; j < n; j++ {
				if y[j] != 0 {
					y[j] = complex(math.Ldexp(real(y[j]), -1000), math.Ldexp(imag(y[j]), -1000))
				}
			}
			y[i] = 1
			assignedMax = 1
		}
		if dScaled == 0 {
			dominant()
			continue
		}
		var sum complex128
		for j := i + 1; j <= start; j++ {
			if y[j] == 0 {
				continue
			}
			sum += complex(real(t[i*n+j])*rowFactor, imag(t[i*n+j])*rowFactor) * y[j]
		}
		cand := -sum / dScaled
		candAbs := cmplx.Abs(cand)
		if math.IsNaN(candAbs) {
			return nil, fmt.Errorf("%w: triangular null vector produced a non-finite component", errs.ErrInvalidState)
		}
		if math.IsInf(candAbs, 0) {
			dominant()
			continue
		}
		if candAbs == 0 {
			y[i] = 0
			continue
		}
		if candAbs > assignedMax {
			_, exp := math.Frexp(candAbs)
			shift := -exp
			for j := i + 1; j < n; j++ {
				if y[j] != 0 {
					y[j] = complex(math.Ldexp(real(y[j]), shift), math.Ldexp(imag(y[j]), shift))
				}
			}
			assignedMax = math.Ldexp(assignedMax, shift)
			cand = complex(math.Ldexp(real(cand), shift), math.Ldexp(imag(cand), shift))
			candAbs = cmplx.Abs(cand)
		}
		y[i] = cand
		if candAbs > assignedMax {
			assignedMax = candAbs
		}
	}
	return normalizeComplex(y)
}
