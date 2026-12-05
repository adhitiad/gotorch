package linalg

import (
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func schurFixture(t *testing.T, values []float64, n int) (*tensor.Tensor, *tensor.Tensor, *tensor.Tensor) {
	t.Helper()
	a, err := tensor.From(values, int64(n), int64(n))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = a.Close() })
	tform, z, err := Schur(a)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		_ = tform.Close()
		_ = z.Close()
	})
	return a, tform, z
}

func checkSchur(t *testing.T, a []float64, tform, z []complex128, n int, tolerance float64) {
	t.Helper()
	ac := make([]complex128, n*n)
	for i, v := range a {
		ac[i] = complex(v, 0)
	}
	zh := complexAdjoint(z, n, n)
	reconstructed := complexMatMul(complexMatMul(z, n, n, tform, n), n, n, zh, n)
	if err := complexRelativeError(reconstructed, ac); err > tolerance {
		t.Fatalf("A = Z*T*Z^H relative error = %g, want <= %g", err, tolerance)
	}
	identity := complexMatMul(z, n, n, zh, n)
	if err := complexRelativeError(identity, complexIdentity(n)); err > tolerance {
		t.Fatalf("Z*Z^H = I relative error = %g, want <= %g", err, tolerance)
	}
	for i := 0; i < n; i++ {
		for j := 0; j < i; j++ {
			if abs := math.Hypot(real(tform[i*n+j]), imag(tform[i*n+j])); abs > tolerance {
				t.Fatalf("T[%d,%d] = %v, want 0 (upper triangular)", i, j, tform[i*n+j])
			}
		}
	}
}

func TestSchurReconstruction(t *testing.T) {
	cases := []struct {
		name      string
		n         int
		values    []float64
		tolerance float64
	}{
		{"rotation", 2, []float64{0, -1, 1, 0}, 1e-12},
		{"symmetric", 3, []float64{2, 1, 0.5, 1, 3, 0.2, 0.5, 0.2, 1}, 1e-12},
		{"triangular", 3, []float64{1, 2, 3, 0, 4, 5, 0, 0, 6}, 1e-12},
		{"general", 4, []float64{1, 2, 0, -1, 3, 1, 4, 2, 0.5, -2, 1, 1, 2, 3, -1, 4}, 1e-10},
		{"defective", 3, []float64{2, 1, 0, 0, 2, 1, 0, 0, 2}, 1e-10},
		{"diagonal", 3, []float64{5, 0, 0, 0, -2, 0, 0, 0, 1}, 1e-12},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			a, tform, z := schurFixture(t, tc.values, tc.n)
			av, _ := readAsFloat64(t, a)
			tv, _ := readComplex(t, tform)
			zv, _ := readComplex(t, z)
			checkSchur(t, av, tv, zv, tc.n, tc.tolerance)
		})
	}
}

func TestSchurRotationEigenvalues(t *testing.T) {
	_, tform, _ := schurFixture(t, []float64{0, -1, 1, 0}, 2)
	tv, _ := readComplex(t, tform)
	got := sortedComplex([]complex128{tv[0], tv[3]})
	want := sortedComplex([]complex128{complex(0, -1), complex(0, 1)})
	if !closeComplexSlices(got, want, 1e-12) {
		t.Fatalf("eigenvalues = %v, want %v", got, want)
	}
}

func TestSchurFloat32Output(t *testing.T) {
	a, err := tensor.From([]float32{2, 1, 1, 2}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer a.Close()
	tform, z, err := Schur(a)
	if err != nil {
		t.Fatal(err)
	}
	defer tform.Close()
	defer z.Close()
	meta, err := tform.Metadata()
	if err != nil {
		t.Fatal(err)
	}
	if meta.DType() != dtype.Complex64 {
		t.Fatalf("T dtype = %s, want complex64", meta.DType())
	}
	tv, _ := readComplex(t, tform)
	zv, _ := readComplex(t, z)
	checkSchur(t, []float64{2, 1, 1, 2}, tv, zv, 2, 1e-5)
}

func TestSchurErrors(t *testing.T) {
	nonSquare, err := tensor.From([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer nonSquare.Close()
	if _, _, err := Schur(nonSquare); !errors.Is(err, errs.ErrInvalidShape) {
		t.Fatalf("non-square = %v, want ErrInvalidShape", err)
	}
	nonFinite, err := tensor.From([]float64{1, math.NaN(), 0, 1}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer nonFinite.Close()
	if _, _, err := Schur(nonFinite); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("non-finite = %v, want ErrInvalidArgument", err)
	}
	complexInput, err := tensor.From([]complex128{1, 2, 3, 4}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer complexInput.Close()
	if _, _, err := Schur(complexInput); !errors.Is(err, errs.ErrUnsupportedDType) {
		t.Fatalf("complex input = %v, want ErrUnsupportedDType", err)
	}
}
