package autograd

import (
	"testing"

	"github.com/adhitiad/gotorch/src/tensor"
)

func bughuntVar(t *testing.T, tape *Tape, dims ...int64) *Variable {
	t.Helper()
	numel := int64(1)
	for _, d := range dims {
		numel *= d
	}
	values := make([]float64, numel)
	for i := range values {
		values[i] = float64(i + 1)
	}
	tn, err := tensor.From(values, dims...)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = tn.Close() })
	v, err := tape.NewVariable(tn, false)
	if err != nil {
		t.Fatal(err)
	}
	return v
}

// Bug hunt: Tape.Split sizes negatif harus error, bukan panic makeslice.
func TestBughuntSplitNegativeSize(t *testing.T) {
	tape := NewTape()
	defer tape.Close()
	v := bughuntVar(t, tape, 2, 3)
	if _, err := tape.Split(v, 0, []int64{-1, 3}); err == nil {
		t.Fatal("negative split size accepted, want error")
	}
}

// Bug hunt: MatMul dengan dimensi dalam nol dan tepi raksasa tidak
// boleh overflow int64 pada m*n (panic makeslice).
func TestBughuntMatMulCrossProductOverflow(t *testing.T) {
	tape := NewTape()
	defer tape.Close()
	a := bughuntVar(t, tape, 3037000500, 0)
	b := bughuntVar(t, tape, 0, 3037000500)
	if _, err := tape.MatMul(a, b); err == nil {
		t.Fatal("overflowing matmul output shape accepted, want error")
	}
}
