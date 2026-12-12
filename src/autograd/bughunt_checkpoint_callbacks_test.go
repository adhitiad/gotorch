package autograd

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Regresi D4-2: ApplyCheckpoint harus menyalin Forward/GraphForward/
// GraphBackward operasi seperti Apply biasa, agar JVP dan Hessian
// atas node checkpointed bekerja sama seperti node biasa.
func TestApplyCheckpointSupportsJVPAndHessian(t *testing.T) {
	ctx := context.Background()

	t.Run("jvp", func(t *testing.T) {
		tape := NewTape()
		defer tape.Close()
		x, err := tape.NewVariable(mustTensor(t, dtype.Float32, []float32{2, 3}), true)
		if err != nil {
			t.Fatal(err)
		}
		y, err := tape.ApplyCheckpoint("mul", []*Variable{x, x}, mustTensor(t, dtype.Float32, []float32{4, 9}))
		if err != nil {
			t.Fatal(err)
		}
		seed := mustTensor(t, dtype.Float32, []float32{1, 1})
		defer seed.Close()
		out, err := tape.JVP(ctx, y, map[*Variable]*tensor.Tensor{x: seed})
		if err != nil {
			t.Fatalf("JVP over checkpointed mul: %v", err)
		}
		defer out.Close()
		got, err := tensor.Read[float32](out)
		if err != nil {
			t.Fatal(err)
		}
		// d(x*x)/dx * 1 = 2x = [4, 6]
		if len(got) != 2 || got[0] != 4 || got[1] != 6 {
			t.Fatalf("JVP checkpointed mul = %v, want [4 6]", got)
		}
	})

	t.Run("hessian", func(t *testing.T) {
		tape := NewTape()
		defer tape.Close()
		x, err := tape.NewVariable(mustTensor(t, dtype.Float32, []float32{2, 3}), true)
		if err != nil {
			t.Fatal(err)
		}
		y, err := tape.ApplyCheckpoint("mul", []*Variable{x, x}, mustTensor(t, dtype.Float32, []float32{4, 9}))
		if err != nil {
			t.Fatal(err)
		}
		z, err := tape.Sum(y)
		if err != nil {
			t.Fatal(err)
		}
		h, err := tape.Hessian(ctx, z, x)
		if err != nil {
			t.Fatalf("Hessian over checkpointed mul: %v", err)
		}
		defer h.Close()
		got, err := tensor.Read[float32](h)
		if err != nil {
			t.Fatal(err)
		}
		// Hessian sum(x*x) = diag(2, 2) flattened row-major [2 0 0 2].
		want := []float32{2, 0, 0, 2}
		if len(got) != len(want) {
			t.Fatalf("Hessian checkpointed mul = %v, want %v", got, want)
		}
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("Hessian checkpointed mul = %v, want %v", got, want)
			}
		}
	})
}
