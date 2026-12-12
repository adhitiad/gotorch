package linalg

import (
	"fmt"
	"math"
	"math/cmplx"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// hessenberg mereduksi matriks real n x n ke bentuk Hessenberg atas H dengan
// transformasi ortogonal Z, sehingga A = Z H Z^T. H dan Z dikembalikan
// row-major.
func hessenberg(a []float64, n int) (h, z []float64) {
	h = append([]float64(nil), a...)
	z = make([]float64, n*n)
	for i := 0; i < n; i++ {
		z[i*n+i] = 1
	}
	v := make([]float64, n)
	for k := 0; k < n-2; k++ {
		scale := 0.0
		for i := k + 1; i < n; i++ {
			if ax := math.Abs(h[i*n+k]); ax > scale {
				scale = ax
			}
		}
		if scale == 0 {
			continue
		}
		ssq := 0.0
		for i := k + 1; i < n; i++ {
			r := h[i*n+k] / scale
			ssq += r * r
		}
		norm := scale * math.Sqrt(ssq)
		alpha := -math.Copysign(norm, h[(k+1)*n+k])
		for i := k + 1; i < n; i++ {
			v[i] = h[i*n+k]
		}
		v[k+1] -= alpha
		if !normalizeSegment(v, k+1) {
			continue
		}
		// Kiri: H <- (I - 2vv^T) H pada baris k+1..n-1.
		for j := k; j < n; j++ {
			var dot float64
			for i := k + 1; i < n; i++ {
				dot += v[i] * h[i*n+j]
			}
			factor := 2 * dot
			for i := k + 1; i < n; i++ {
				h[i*n+j] -= factor * v[i]
			}
		}
		// Kanan: H <- H (I - 2vv^T) pada kolom k+1..n-1.
		for i := 0; i < n; i++ {
			var dot float64
			for j := k + 1; j < n; j++ {
				dot += h[i*n+j] * v[j]
			}
			factor := 2 * dot
			for j := k + 1; j < n; j++ {
				h[i*n+j] -= factor * v[j]
			}
		}
		// Akumulasi Z <- Z (I - 2vv^T).
		for i := 0; i < n; i++ {
			var dot float64
			for j := k + 1; j < n; j++ {
				dot += z[i*n+j] * v[j]
			}
			factor := 2 * dot
			for j := k + 1; j < n; j++ {
				z[i*n+j] -= factor * v[j]
			}
		}
		h[(k+1)*n+k] = alpha
		for i := k + 2; i < n; i++ {
			h[i*n+k] = 0
		}
	}
	return h, z
}

// wilkinsonShift memilih nilai eigen blok 2x2 yang lebih dekat ke a22.
func wilkinsonShift(a11, a12, a21, a22 complex128) complex128 {
	half := (a11 + a22) / 2
	delta := (a11 - a22) / 2
	disc := cmplx.Sqrt(delta*delta + a12*a21)
	first, second := half+disc, half-disc
	if cmplx.Abs(first-a22) < cmplx.Abs(second-a22) {
		return first
	}
	return second
}

// qrSweep menjalankan satu langkah QR bergeser mu pada blok aktif [lo..hi]
// dari Hessenberg kompleks t, sekaligus mengakumulasi Z <- Z G^H.
func qrSweep(t, z []complex128, n, lo, hi int, mu complex128) {
	x := t[lo*n+lo] - mu
	y := t[(lo+1)*n+lo]
	for k := lo; k < hi; k++ {
		c, s := complexGivens(x, y)
		cr := complex(c, 0)
		// Kiri: baris k dan k+1, seluruh kolom agar similarity eksak.
		for j := 0; j < n; j++ {
			t1, t2 := t[k*n+j], t[(k+1)*n+j]
			t[k*n+j] = cr*t1 + s*t2
			t[(k+1)*n+j] = -cmplx.Conj(s)*t1 + cr*t2
		}
		// Kanan: kolom k dan k+1, seluruh baris.
		for i := 0; i < n; i++ {
			t1, t2 := t[i*n+k], t[i*n+k+1]
			t[i*n+k] = cr*t1 + cmplx.Conj(s)*t2
			t[i*n+k+1] = -s*t1 + cr*t2
		}
		// Akumulasi Z <- Z G^H.
		for i := 0; i < n; i++ {
			z1, z2 := z[i*n+k], z[i*n+k+1]
			z[i*n+k] = cr*z1 + cmplx.Conj(s)*z2
			z[i*n+k+1] = -s*z1 + cr*z2
		}
		if k < hi-1 {
			x = t[(k+1)*n+k]
			y = t[(k+2)*n+k]
		}
	}
	// Tidak ada penambahan shift di akhir: rotasi implisit sudah menghasilkan
	// Q^H H Q, yang ekuivalen dengan RQ + mu*I.
}

// schurComplex menghitung bentuk Schur kompleks T (upper triangular) dan Z
// uniter sehingga A = Z T Z^H dari Hessenberg real h dan Z real awal.
func schurComplex(hReal, zReal []float64, n int) (t, z []complex128, err error) {
	t = make([]complex128, n*n)
	for i := range t {
		t[i] = complex(hReal[i], 0)
	}
	z = complexIdentity(n)
	for i := 0; i < n; i++ {
		for j := 0; j < n; j++ {
			z[i*n+j] = complex(zReal[i*n+j], 0)
		}
	}
	if n == 0 {
		return t, z, nil
	}
	scale := complexMaxAbs(t)
	const eps = 2.220446049250313e-16
	hi := n - 1
	iterations := 0
	for hi >= 0 {
		lo := hi
		for lo > 0 {
			threshold := eps * (cmplx.Abs(t[(lo-1)*n+lo-1]) + cmplx.Abs(t[lo*n+lo]))
			if floor := eps * scale; threshold < floor {
				threshold = floor
			}
			if cmplx.Abs(t[lo*n+lo-1]) <= threshold {
				t[lo*n+lo-1] = 0
				break
			}
			lo--
		}
		if lo == hi {
			hi--
			iterations = 0
			continue
		}
		if iterations > 60*(hi-lo+1) {
			return nil, nil, fmt.Errorf("%w: schur decomposition did not converge at block [%d,%d]", errs.ErrInvalidState, lo, hi)
		}
		a11, a12 := t[(hi-1)*n+hi-1], t[(hi-1)*n+hi]
		a21, a22 := t[hi*n+hi-1], t[hi*n+hi]
		mu := wilkinsonShift(a11, a12, a21, a22)
		if iterations > 0 && iterations%10 == 0 {
			// Exceptional shift untuk memutus siklus tanpa deflasi.
			mu = a22 + complex(0.75*cmplx.Abs(a21), 0.5*cmplx.Abs(a21))
		}
		qrSweep(t, z, n, lo, hi, mu)
		iterations++
	}
	return t, z, nil
}

// Schur menghitung bentuk Schur kompleks A = Z*T*Z^H untuk A rank-2 persegi
// float32/float64: T upper triangular (diagonal = nilai eigen) dan Z uniter.
// Output adalah tensor kompleks (Complex64 untuk input float32, Complex128
// untuk input float64). Tidak terintegrasi dengan autograd.
func Schur(a *tensor.Tensor) (tform, z *tensor.Tensor, err error) {
	av, dt, dims, err := readMatrix(a)
	if err != nil {
		return nil, nil, err
	}
	if dims[0] != dims[1] {
		return nil, nil, fmt.Errorf("%w: schur requires a square matrix, got %dx%d", errs.ErrInvalidShape, dims[0], dims[1])
	}
	if err := ensureFinite(av, "schur input"); err != nil {
		return nil, nil, err
	}
	n := dims[0]
	h, zr := hessenberg(av, n)
	tc, zc, err := schurComplex(h, zr, n)
	if err != nil {
		return nil, nil, err
	}
	tform, err = complexTensorFrom(dt, tc, int64(n), int64(n))
	if err != nil {
		return nil, nil, err
	}
	z, err = complexTensorFrom(dt, zc, int64(n), int64(n))
	if err != nil {
		_ = tform.Close()
		return nil, nil, err
	}
	return tform, z, nil
}
