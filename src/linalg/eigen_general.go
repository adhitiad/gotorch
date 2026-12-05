package linalg

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// EigenGeneral menghitung dekomposisi eigen penuh untuk matriks real rank-2
// persegi (tidak harus simetris) dengan bentuk Schur kompleks. Nilai eigen
// dikembalikan sebagai vektor kompleks berurutan sesuai diagonal Schur, dan
// vektor eigen sebagai kolom matriks kompleks. Output Complex64 untuk input
// float32 dan Complex128 untuk input float64. Matriks dengan nilai eigen
// berulang/defektif dapat menghasilkan vektor eigen yang tidak membentuk basis;
// hal itu tidak dianggap error selama vektor null dapat dihitung. Tidak
// terintegrasi dengan autograd.
func EigenGeneral(a *tensor.Tensor) (values, vectors *tensor.Tensor, err error) {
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
	h, zr := hessenberg(av, n)
	t, z, err := schurComplex(h, zr, n)
	if err != nil {
		return nil, nil, err
	}
	eigenvalues := make([]complex128, n)
	for i := 0; i < n; i++ {
		eigenvalues[i] = t[i*n+i]
	}
	eigenvectors := make([]complex128, n*n)
	scratch := make([]complex128, n*n)
	for i := 0; i < n; i++ {
		copy(scratch, t)
		for j := 0; j < n; j++ {
			scratch[j*n+j] -= eigenvalues[i]
		}
		y, err := complexNullVector(scratch, n)
		if err != nil {
			return nil, nil, fmt.Errorf("eigenvector %d: %w", i, err)
		}
		v := complexMatMul(z, n, n, y, 1)
		v, err = normalizeComplex(v)
		if err != nil {
			return nil, nil, err
		}
		v = unitPhase(v)
		for j := 0; j < n; j++ {
			eigenvectors[j*n+i] = v[j]
		}
	}
	values, err = complexTensorFrom(dt, eigenvalues, int64(n))
	if err != nil {
		return nil, nil, err
	}
	vectors, err = complexTensorFrom(dt, eigenvectors, int64(n), int64(n))
	if err != nil {
		_ = values.Close()
		return nil, nil, err
	}
	return values, vectors, nil
}

// EigenvaluesRealImag mengembalikan bagian real dan imaginer nilai eigen
// (diagonal bentuk Schur) sebagai dua tensor dengan dtype input asli. Berguna
// bila pemanggil tidak ingin menangani tensor kompleks untuk nilai eigen.
func EigenvaluesRealImag(a *tensor.Tensor) (realPart, imagPart *tensor.Tensor, err error) {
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
	h, zr := hessenberg(av, n)
	t, _, err := schurComplex(h, zr, n)
	if err != nil {
		return nil, nil, err
	}
	realValues := make([]float64, n)
	imagValues := make([]float64, n)
	for i := 0; i < n; i++ {
		realValues[i] = real(t[i*n+i])
		imagValues[i] = imag(t[i*n+i])
	}
	realPart, err = tensorFromFloat64(dt, realValues, int64(n))
	if err != nil {
		return nil, nil, err
	}
	imagPart, err = tensorFromFloat64(dt, imagValues, int64(n))
	if err != nil {
		_ = realPart.Close()
		return nil, nil, err
	}
	return realPart, imagPart, nil
}
