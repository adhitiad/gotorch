package linalg

import (
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestDot(t *testing.T) {
	a, err := tensor.From([]float64{1, 2, 3}, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer a.Close()
	b, err := tensor.From([]float64{4, 5, 6}, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer b.Close()
	out, err := Dot(a, b)
	if err != nil {
		t.Fatal(err)
	}
	defer out.Close()
	got, err := tensor.At[float64](out)
	if err != nil {
		t.Fatal(err)
	}
	if got != 32 {
		t.Fatalf("got=%v want=32", got)
	}
}

func TestNorm(t *testing.T) {
	x, err := tensor.From([]float64{-3, 4}, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer x.Close()
	l2, err := Norm(x, NormL2)
	if err != nil {
		t.Fatal(err)
	}
	defer l2.Close()
	gotL2, err := tensor.At[float64](l2)
	if err != nil {
		t.Fatal(err)
	}
	if gotL2 != 5 {
		t.Fatalf("l2=%v", gotL2)
	}

	l1, err := Norm(x, NormL1)
	if err != nil {
		t.Fatal(err)
	}
	defer l1.Close()
	gotL1, err := tensor.At[float64](l1)
	if err != nil {
		t.Fatal(err)
	}
	if gotL1 != 7 {
		t.Fatalf("l1=%v", gotL1)
	}

	inf, err := Norm(x, NormInf)
	if err != nil {
		t.Fatal(err)
	}
	defer inf.Close()
	gotInf, err := tensor.At[float64](inf)
	if err != nil {
		t.Fatal(err)
	}
	if gotInf != 4 {
		t.Fatalf("inf=%v", gotInf)
	}
}

func TestOuter(t *testing.T) {
	a, err := tensor.From([]float32{1, 2}, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer a.Close()
	b, err := tensor.From([]float32{3, 4, 5}, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer b.Close()
	out, err := Outer(a, b)
	if err != nil {
		t.Fatal(err)
	}
	defer out.Close()
	got, err := tensor.Read[float32](out)
	if err != nil {
		t.Fatal(err)
	}
	want := []float32{3, 4, 5, 6, 8, 10}
	for i := range want {
		if math.Abs(float64(got[i]-want[i])) > 1e-6 {
			t.Fatalf("got=%v want=%v", got, want)
		}
	}
}

func TestLinalgErrors(t *testing.T) {
	a, err := tensor.From([]float64{1, 2}, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer a.Close()
	b, err := tensor.From([]float64{1, 2, 3}, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer b.Close()
	if _, err := Dot(a, b); !errors.Is(err, errs.ErrInvalidShape) {
		t.Fatalf("dot err=%v", err)
	}
	if _, err := Norm(a, "bad"); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("norm err=%v", err)
	}
	empty, err := tensor.From([]float64{}, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer empty.Close()
	if _, err := Norm(empty, NormL2); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("empty norm err=%v", err)
	}
}

func TestMatMulAndMatVec(t *testing.T) {
	a, err := tensor.From([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer a.Close()
	b, err := tensor.From([]float64{7, 8, 9, 10, 11, 12}, 3, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer b.Close()
	out, err := MatMul(a, b)
	if err != nil {
		t.Fatal(err)
	}
	defer out.Close()
	got, err := tensor.Read[float64](out)
	if err != nil {
		t.Fatal(err)
	}
	want := []float64{58, 64, 139, 154}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("matmul got=%v want=%v", got, want)
		}
	}

	x, err := tensor.From([]float64{1, 2, 3}, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer x.Close()
	mv, err := MatVec(a, x)
	if err != nil {
		t.Fatal(err)
	}
	defer mv.Close()
	gotMV, err := tensor.Read[float64](mv)
	if err != nil {
		t.Fatal(err)
	}
	wantMV := []float64{14, 32}
	for i := range wantMV {
		if gotMV[i] != wantMV[i] {
			t.Fatalf("matvec got=%v want=%v", gotMV, wantMV)
		}
	}
}

func TestDiag(t *testing.T) {
	v, err := tensor.From([]float64{1, 2, 3}, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer v.Close()
	m, err := Diag(v)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	gotM, err := tensor.Read[float64](m)
	if err != nil {
		t.Fatal(err)
	}
	wantM := []float64{1, 0, 0, 0, 2, 0, 0, 0, 3}
	for i := range wantM {
		if gotM[i] != wantM[i] {
			t.Fatalf("diag matrix got=%v want=%v", gotM, wantM)
		}
	}

	back, err := Diag(m)
	if err != nil {
		t.Fatal(err)
	}
	defer back.Close()
	gotV, err := tensor.Read[float64](back)
	if err != nil {
		t.Fatal(err)
	}
	wantV := []float64{1, 2, 3}
	for i := range wantV {
		if gotV[i] != wantV[i] {
			t.Fatalf("diag vector got=%v want=%v", gotV, wantV)
		}
	}
}
