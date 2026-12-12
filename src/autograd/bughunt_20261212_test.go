package autograd

import (
	"context"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Bug hunt 2026-12-12: Tape.Split menangkap slice sizes pemanggil;
// mutasi sesudah konstruksi tidak boleh mengubah offset Backward.
func TestBughuntSplitCopiesSizes(t *testing.T) {
	tape := NewTape()
	defer tape.Close()
	tn, err := tensor.From([]float64{1, 2, 3, 4}, 4)
	if err != nil {
		t.Fatal(err)
	}
	defer tn.Close()
	v, err := tape.NewVariable(tn, true)
	if err != nil {
		t.Fatal(err)
	}
	sizes := []int64{2, 2}
	parts, err := tape.Split(v, 0, sizes)
	if err != nil {
		t.Fatal(err)
	}
	sizes[0] = 99
	loss, err := tape.Sum(parts[1])
	if err != nil {
		t.Fatal(err)
	}
	if err := tape.Backward(context.Background(), loss); err != nil {
		t.Fatalf("Backward after sizes mutation: %v", err)
	}
	grad, err := v.Grad()
	if err != nil {
		t.Fatal(err)
	}
	defer grad.Close()
	values, err := tensor.Read[float64](grad)
	if err != nil {
		t.Fatal(err)
	}
	want := []float64{0, 0, 1, 1}
	if len(values) != len(want) {
		t.Fatalf("grad = %v, want %v", values, want)
	}
	for i := range want {
		if values[i] != want[i] {
			t.Fatalf("grad = %v, want %v", values, want)
		}
	}
}

func TestBughuntMatMulRejectsHugeOutputAllocation(t *testing.T) {
	tape := NewTape()
	defer tape.Close()
	a := bughuntVar(t, tape, 1_000_000, 1)
	b := bughuntVar(t, tape, 1, 1_000_000)
	if _, err := tape.MatMul(a, b); !errors.Is(err, errs.ErrResourceExhausted) {
		t.Fatalf("MatMul huge error = %v, want ErrResourceExhausted", err)
	}
}

func TestBughuntBroadcastRejectsHugeOutputAllocation(t *testing.T) {
	tape := NewTape()
	defer tape.Close()
	a := bughuntVar(t, tape, 1<<20, 1)
	b := bughuntVar(t, tape, 1, 1<<20)
	if _, err := tape.Add(a, b); !errors.Is(err, errs.ErrResourceExhausted) {
		t.Fatalf("broadcast Add huge error = %v, want ErrResourceExhausted", err)
	}
}
