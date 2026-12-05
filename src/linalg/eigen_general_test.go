package linalg

import (
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func eigenGeneralFixture(t *testing.T, values []float64, n int) (valuesT, vectorsT *tensor.Tensor, eigenvalues []complex128, eigenvectors []complex128) {
	t.Helper()
	a, err := tensor.From(values, int64(n), int64(n))
	if err != nil {
		t.Fatal(err)
	}
	defer a.Close()
	valuesT, vectorsT, err = EigenGeneral(a)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		_ = valuesT.Close()
		_ = vectorsT.Close()
	})
	eigenvalues, _ = readComplex(t, valuesT)
	eigenvectors, _ = readComplex(t, vectorsT)
	return valuesT, vectorsT, eigenvalues, eigenvectors
}

// checkEigenpairs memverifikasi A*v_i = lambda_i*v_i dan ||v_i|| = 1.
func checkEigenpairs(t *testing.T, a []float64, eigenvalues, eigenvectors []complex128, n int, tolerance float64) {
	t.Helper()
	ac := make([]complex128, n*n)
	for i, v := range a {
		ac[i] = complex(v, 0)
	}
	for i := 0; i < n; i++ {
		v := make([]complex128, n)
		for j := 0; j < n; j++ {
			v[j] = eigenvectors[j*n+i]
		}
		if norm := complexFrobenius(v); math.Abs(norm-1) > tolerance {
			t.Fatalf("eigenvector %d norm = %g, want 1", i, norm)
		}
		av := complexMatMul(ac, n, n, v, 1)
		lambda := eigenvalues[i]
		var worst float64
		for j := 0; j < n; j++ {
			diff := av[j] - lambda*v[j]
			if mag := math.Hypot(real(diff), imag(diff)); mag > worst {
				worst = mag
			}
		}
		if worst > tolerance {
			t.Fatalf("eigenpair %d residual = %g, want <= %g (lambda=%v)", i, worst, tolerance, lambda)
		}
	}
}

func TestEigenGeneralKnownSpectrum(t *testing.T) {
	// Companion matrix untuk x^3 - 5x^2 + 17x - 13 = 0 dengan akar 1, 2+3i, 2-3i.
	companion := []float64{5, -17, 13, 1, 0, 0, 0, 1, 0}
	_, _, eigenvalues, eigenvectors := eigenGeneralFixture(t, companion, 3)
	got := sortedComplex(eigenvalues)
	want := sortedComplex([]complex128{1, complex(2, -3), complex(2, 3)})
	if !closeComplexSlices(got, want, 1e-9) {
		t.Fatalf("eigenvalues = %v, want %v", got, want)
	}
	checkEigenpairs(t, companion, eigenvalues, eigenvectors, 3, 1e-8)
}

func TestEigenGeneralRotation(t *testing.T) {
	rotation := []float64{0, -1, 1, 0}
	_, _, eigenvalues, eigenvectors := eigenGeneralFixture(t, rotation, 2)
	got := sortedComplex(eigenvalues)
	want := sortedComplex([]complex128{complex(0, -1), complex(0, 1)})
	if !closeComplexSlices(got, want, 1e-12) {
		t.Fatalf("eigenvalues = %v, want %v", got, want)
	}
	checkEigenpairs(t, rotation, eigenvalues, eigenvectors, 2, 1e-12)
}

func TestEigenGeneralResidual(t *testing.T) {
	cases := []struct {
		name   string
		n      int
		values []float64
	}{
		{"symmetric", 3, []float64{2, 1, 0.5, 1, 3, 0.2, 0.5, 0.2, 1}},
		{"triangular", 3, []float64{1, 2, 3, 0, 4, 5, 0, 0, 6}},
		{"general", 4, []float64{1, 2, 0, -1, 3, 1, 4, 2, 0.5, -2, 1, 1, 2, 3, -1, 4}},
		{"defective", 3, []float64{2, 1, 0, 0, 2, 1, 0, 0, 2}},
		{"singular", 3, []float64{1, 2, 3, 2, 4, 6, 1, 1, 1}},
		{"identity", 3, []float64{1, 0, 0, 0, 1, 0, 0, 0, 1}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, _, eigenvalues, eigenvectors := eigenGeneralFixture(t, tc.values, tc.n)
			checkEigenpairs(t, tc.values, eigenvalues, eigenvectors, tc.n, 1e-8)
		})
	}
}

func TestEigenGeneralMatchesSymmetricEigen(t *testing.T) {
	values := []float64{2, 1, 0.5, 1, 3, 0.2, 0.5, 0.2, 1}
	a, err := tensor.From(values, 3, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer a.Close()
	symmetricValues, _, err := Eigen(a)
	if err != nil {
		t.Fatal(err)
	}
	defer symmetricValues.Close()
	generalValues, _, err := EigenGeneral(a)
	if err != nil {
		t.Fatal(err)
	}
	defer generalValues.Close()
	want, _ := readAsFloat64(t, symmetricValues)
	got, _ := readComplex(t, generalValues)
	sorted := sortedComplex(got)
	for i := range want {
		if math.Abs(real(sorted[i])-want[i]) > 1e-9 || math.Abs(imag(sorted[i])) > 1e-9 {
			t.Fatalf("eigenvalue %d = %v, want real %g", i, sorted[i], want[i])
		}
	}
}

func TestEigenGeneralFloat32Output(t *testing.T) {
	a, err := tensor.From([]float32{0, -1, 1, 0}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer a.Close()
	values, vectors, err := EigenGeneral(a)
	if err != nil {
		t.Fatal(err)
	}
	defer values.Close()
	defer vectors.Close()
	meta, err := values.Metadata()
	if err != nil {
		t.Fatal(err)
	}
	if meta.DType() != dtype.Complex64 {
		t.Fatalf("values dtype = %s, want complex64", meta.DType())
	}
	got, _ := readComplex(t, values)
	want := sortedComplex([]complex128{complex(0, -1), complex(0, 1)})
	if !closeComplexSlices(sortedComplex(got), want, 1e-6) {
		t.Fatalf("eigenvalues = %v, want %v", got, want)
	}
}

func TestEigenvaluesRealImag(t *testing.T) {
	rotation := []float64{0, -1, 1, 0}
	a, err := tensor.From(rotation, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer a.Close()
	realPart, imagPart, err := EigenvaluesRealImag(a)
	if err != nil {
		t.Fatal(err)
	}
	defer realPart.Close()
	defer imagPart.Close()
	re, _ := readAsFloat64(t, realPart)
	im, _ := readAsFloat64(t, imagPart)
	for i := range re {
		if math.Abs(re[i]) > 1e-12 {
			t.Fatalf("real[%d] = %g, want 0", i, re[i])
		}
	}
	if math.Abs(math.Abs(im[0])-1) > 1e-12 || math.Abs(math.Abs(im[1])-1) > 1e-12 {
		t.Fatalf("imag = %v, want +/-1", im)
	}
}

func TestEigenGeneralErrors(t *testing.T) {
	nonSquare, err := tensor.From([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer nonSquare.Close()
	if _, _, err := EigenGeneral(nonSquare); !errors.Is(err, errs.ErrInvalidShape) {
		t.Fatalf("non-square = %v, want ErrInvalidShape", err)
	}
	nonFinite, err := tensor.From([]float64{1, math.Inf(1), 0, 1}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer nonFinite.Close()
	if _, _, err := EigenGeneral(nonFinite); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("non-finite = %v, want ErrInvalidArgument", err)
	}
	complexInput, err := tensor.From([]complex128{1, 2, 3, 4}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer complexInput.Close()
	if _, _, err := EigenGeneral(complexInput); !errors.Is(err, errs.ErrUnsupportedDType) {
		t.Fatalf("complex input = %v, want ErrUnsupportedDType", err)
	}
}
