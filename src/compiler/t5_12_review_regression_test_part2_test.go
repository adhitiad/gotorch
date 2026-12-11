package compiler

import (
	"context"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/tensor"
)

func (e *failAfterFirstExecutor) Execute(ctx context.Context, step *ExecutionStep, inputs map[ValueID]any, outputs map[ValueID]any) error {
	e.calls++
	if e.calls == 2 {
		return errors.New("boom")
	}
	if err := e.next.Execute(ctx, step, inputs, outputs); err != nil {
		return err
	}
	if e.captured == nil {
		for _, v := range outputs {
			if tt, ok := v.(*tensor.Tensor); ok {
				e.captured = tt
			}
		}
	}
	return nil
}

// TestEngineClosesIntermediatesOnFailureRegression adalah regresi review:
// pada run yang gagal, tensor intermediate hasil produksi step kini
// ditutup engine (serial dan paralel), sedangkan tensor input milik
// pemanggil tidak disentuh.
func TestEngineClosesIntermediatesOnFailureRegression(t *testing.T) {
	run := func(t *testing.T, parallel bool) {
		g, x, y := buildT59AddMulGraph(t, false)
		workers := 1
		if parallel {
			workers = 2
		}
		plan := lowerT59Plan(t, g, workers)
		registry, err := compute.NewDefaultCPURegistry()
		if err != nil {
			t.Fatal(err)
		}
		defer registry.Close()
		cpuExec, err := NewCPUExecutor(plan, registry)
		if err != nil {
			t.Fatal(err)
		}
		wrapped := &failAfterFirstExecutor{next: cpuExec}
		engine := NewExecutionEngine(plan, wrapped)
		tx := tensorFloat32(t, 2, 2)
		defer tx.Close()
		ty := tensorFloat32(t, 3, 3)
		defer ty.Close()
		engine.SetInputValue(x.ID, tx)
		engine.SetInputValue(y.ID, ty)
		var runErr error
		if parallel {
			runErr = engine.RunParallel(context.Background(), nil)
		} else {
			runErr = engine.Run(context.Background(), nil)
		}
		if runErr == nil {
			t.Fatal("expected failure from wrapper executor")
		}
		if wrapped.captured == nil {
			t.Fatal("wrapper did not capture first-step tensor")
		}
		if _, err := tensor.Read[float32](wrapped.captured); err == nil {
			t.Fatal("intermediate tensor must be closed after failed run")
		}
		if _, err := tensor.Read[float32](tx); err != nil {
			t.Fatalf("caller input tensor must remain open: %v", err)
		}
		if _, err := tensor.Read[float32](ty); err != nil {
			t.Fatalf("caller input tensor must remain open: %v", err)
		}
	}
	t.Run("serial", func(t *testing.T) { run(t, false) })
	t.Run("parallel", func(t *testing.T) { run(t, true) })
}
