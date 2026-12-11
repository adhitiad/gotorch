package compiler

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestCPUExecutorExplainStep(t *testing.T) {
	g := NewGraph("explain-step")
	a, _ := g.AddValue(dtype.Float32, []int64{2})
	b, _ := g.AddValue(dtype.Float32, []int64{2})
	add, err := g.AddNode(OpAdd, a, b)
	if err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	if _, err := g.AddNode(OpOutput, add.Outputs[0]); err != nil {
		t.Fatalf("AddNode output: %v", err)
	}
	if err := AssignInferredOutputs(g); err != nil {
		t.Fatalf("AssignInferredOutputs: %v", err)
	}
	plan, err := LowerGraph(g, NewKernelSelector(nil), 1)
	if err != nil {
		t.Fatalf("LowerGraph: %v", err)
	}
	registry, err := compute.NewDefaultCPURegistry()
	if err != nil {
		t.Fatalf("NewDefaultCPURegistry: %v", err)
	}
	defer registry.Close()
	exec, err := NewCPUExecutor(plan, registry)
	if err != nil {
		t.Fatalf("NewCPUExecutor: %v", err)
	}
	ta, err := tensor.From[float32]([]float32{1, 2}, 2)
	if err != nil {
		t.Fatalf("tensor a: %v", err)
	}
	defer ta.Close()
	tb, err := tensor.From[float32]([]float32{3, 4}, 2)
	if err != nil {
		t.Fatalf("tensor b: %v", err)
	}
	defer tb.Close()
	steps := plan.Steps()
	decision, err := exec.ExplainStep(&steps[0], map[ValueID]any{a.ID: ta, b.ID: tb})
	if err != nil {
		t.Fatalf("ExplainStep: %v", err)
	}
	if decision.Operation != compute.OpAdd || decision.Selected != "purego-reference" {
		t.Fatalf("decision = %+v, want add selected on purego-reference for small tensors", decision)
	}
}

type cancelOnExecuteExecutor struct {
	cancel context.CancelFunc
}

func (e cancelOnExecuteExecutor) Execute(_ context.Context, step *ExecutionStep, _ map[ValueID]any, outputs map[ValueID]any) error {
	e.cancel()
	outputs[step.Outputs[0]] = struct{}{}
	return nil
}

func TestExecutionEngineCancellationOnResultsSend(t *testing.T) {
	g := buildT53AddReluGraph(t)
	plan, err := LowerGraph(g, NewKernelSelector(nil), 1)
	if err != nil {
		t.Fatalf("LowerGraph: %v", err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	engine := NewExecutionEngine(plan, cancelOnExecuteExecutor{cancel: cancel})
	for _, v := range g.Values() {
		if v.From == nil {
			engine.SetInputValue(v.ID, struct{}{})
		}
	}
	results := make(chan ExecutionResult)
	done := make(chan error, 1)
	go func() { done <- engine.Run(ctx, results) }()
	select {
	case err := <-done:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("Run error = %v, want context.Canceled", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("Run blocked sending results after cancellation")
	}
}

func TestCPUExecutorUnsupportedOpErrorPropagation(t *testing.T) {
	g := buildT53AddReluGraph(t)
	plan, err := LowerGraph(g, NewKernelSelector(nil), 1)
	if err != nil {
		t.Fatalf("LowerGraph: %v", err)
	}
	registry, err := compute.NewDefaultCPURegistry()
	if err != nil {
		t.Fatalf("NewDefaultCPURegistry: %v", err)
	}
	defer registry.Close()
	exec, err := NewCPUExecutor(plan, registry)
	if err != nil {
		t.Fatalf("NewCPUExecutor: %v", err)
	}
	step := &ExecutionStep{ID: 99, Op: OpType("nope_op"), Inputs: []ValueID{1}, Outputs: []ValueID{2}, Backend: compute.BackendReference}
	err = exec.Execute(context.Background(), step, map[ValueID]any{}, map[ValueID]any{})
	if !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("unsupported op error = %v, want ErrUnsupportedOperation", err)
	}
}

func TestBLASSelectionRequiresMatMulWork(t *testing.T) {
	build := func(m, k, n int64) *ExecutionPlan {
		g := NewGraph("blas-threshold")
		a, _ := g.AddValue(dtype.Float32, []int64{m, k})
		b, _ := g.AddValue(dtype.Float32, []int64{k, n})
		mm, err := g.AddNode(OpMatMul, a, b)
		if err != nil {
			t.Fatalf("AddNode matmul: %v", err)
		}
		if _, err := g.AddNode(OpOutput, mm.Outputs[0]); err != nil {
			t.Fatalf("AddNode output: %v", err)
		}
		if err := AssignInferredOutputs(g); err != nil {
			t.Fatalf("AssignInferredOutputs: %v", err)
		}
		selector := NewKernelSelector(BackendPreference{compute.BackendBLAS, compute.BackendReference})
		plan, err := LowerGraph(g, selector, 1)
		if err != nil {
			t.Fatalf("LowerGraph: %v", err)
		}
		return plan
	}
	small := build(2, 3, 4)
	if small.Steps()[0].Backend != compute.BackendReference {
		t.Fatalf("small matmul backend = %v, want Reference (below BLAS work threshold)", small.Steps()[0].Backend)
	}
	large := build(64, 64, 64)
	if large.Steps()[0].Backend != compute.BackendBLAS {
		t.Fatalf("large matmul backend = %v, want BLAS (above work threshold)", large.Steps()[0].Backend)
	}
}
