package linalg

import (
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func mustF64Tensor(t *testing.T, values []float64, dims ...int64) *tensor.Tensor {
	t.Helper()
	v, err := tensor.From(values, dims...)
	if err != nil {
		t.Fatal(err)
	}
	return v
}

func TestQRHugeTallMatrixDoesNotAllocateSquareQ(t *testing.T) {
	// Input hanya 200000x2 (3.2 MB float64). Implementasi lama membuat
	// Q penuh m*m = 4e10 elemen dan panic OOM sebelum error apa pun.
	m := 200000
	values := make([]float64, m*2)
	for i := range m {
		values[2*i] = float64(i%7 + 1)
		values[2*i+1] = float64(i%5 + 1)
	}
	a := mustF64Tensor(t, values, int64(m), 2)
	defer a.Close()
	q, r, err := QR(a)
	if err != nil {
		t.Fatalf("QR tall: %v", err)
	}
	defer q.Close()
	defer r.Close()
	qMeta, err := q.Metadata()
	if err != nil {
		t.Fatal(err)
	}
	if dims := qMeta.Shape().Dims(); len(dims) != 2 || dims[0] != int64(m) || dims[1] != 2 {
		t.Fatalf("Q shape = %v, want [%d 2]", dims, m)
	}
}

func TestQRLargeFiniteValuesNoNormOverflow(t *testing.T) {
	a := mustF64Tensor(t, []float64{1e200, 1, 1e200, 0, 0, 1}, 3, 2)
	defer a.Close()
	q, r, err := QR(a)
	if err != nil {
		t.Fatalf("QR large values: %v", err)
	}
	defer q.Close()
	defer r.Close()
	qv, err := tensor.Read[float64](q)
	if err != nil {
		t.Fatal(err)
	}
	rv, err := tensor.Read[float64](r)
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range append(append([]float64{}, qv...), rv...) {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			t.Fatalf("QR produced non-finite output value %v (Q=%v R=%v)", v, qv, rv)
		}
	}
	// Rekonstruksi Q*R harus mendekati A secara relatif.
	for row := 0; row < 3; row++ {
		for col := 0; col < 2; col++ {
			got := qv[row*2]*rv[col] + qv[row*2+1]*rv[2+col]
			want := []float64{1e200, 1, 1e200, 0, 0, 1}[row*2+col]
			rel := math.Abs(got-want) / math.Max(1, math.Abs(want))
			if rel > 1e-9 {
				t.Fatalf("reconstruction[%d,%d] = %v, want %v (rel %g)", row, col, got, want, rel)
			}
		}
	}
}

func TestOuterAndDiagRejectOversizedAllocations(t *testing.T) {
	av := make([]float64, 2_000_000)
	bv := make([]float64, 2_000_000)
	a := mustF64Tensor(t, av, int64(len(av)))
	defer a.Close()
	b := mustF64Tensor(t, bv, int64(len(bv)))
	defer b.Close()
	if _, err := Outer(a, b); !errors.Is(err, errs.ErrResourceExhausted) {
		t.Fatalf("Outer huge error = %v, want ErrResourceExhausted", err)
	}
	if _, err := Diag(a); !errors.Is(err, errs.ErrResourceExhausted) {
		t.Fatalf("Diag huge error = %v, want ErrResourceExhausted", err)
	}
}

func TestNormInfPropagatesNaN(t *testing.T) {
	x := mustF64Tensor(t, []float64{math.NaN(), 1}, 2)
	defer x.Close()
	out, err := Norm(x, NormInf)
	if err != nil {
		t.Fatal(err)
	}
	defer out.Close()
	values, err := tensor.Read[float64](out)
	if err != nil {
		t.Fatal(err)
	}
	if len(values) != 1 || !math.IsNaN(values[0]) {
		t.Fatalf("NormInf([NaN,1]) = %v, want [NaN]", values)
	}
}

func TestSolveRejectsNonFiniteInputs(t *testing.T) {
	a := mustF64Tensor(t, []float64{math.NaN(), 0, 0, 1}, 2, 2)
	defer a.Close()
	b := mustF64Tensor(t, []float64{1, 1}, 2)
	defer b.Close()
	if _, err := Solve(a, b); err == nil {
		t.Fatal("Solve with NaN matrix succeeded, want error")
	}
	a2 := mustF64Tensor(t, []float64{1, 0, 0, 1}, 2, 2)
	defer a2.Close()
	b2 := mustF64Tensor(t, []float64{math.Inf(1), 1}, 2)
	defer b2.Close()
	if _, err := Solve(a2, b2); err == nil {
		t.Fatal("Solve with Inf rhs succeeded, want error")
	}
}
