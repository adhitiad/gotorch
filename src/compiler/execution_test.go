package compiler

import (
	"context"
	"errors"
	"fmt"
	"testing"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

type testExecutor struct {
	steps     []ExecutionStep
	executed  []ExecutionStep
	shouldErr bool
}

func newTestExecutor() *testExecutor {
	return &testExecutor{}
}

func (e *testExecutor) Execute(ctx context.Context, step *ExecutionStep, inputs map[ValueID]any, outputs map[ValueID]any) error {
	e.executed = append(e.executed, *step)
	if e.shouldErr {
		return fmt.Errorf("exec failed for %d", step.ID)
	}
	for _, outID := range step.Outputs {
		outputs[outID] = outID
	}
	return nil
}

func TestNewExecutionPlan(t *testing.T) {
	g := NewGraph("test-graph")
	in1, _ := g.AddValue(dtype.Float32, []int64{2, 3})
	in2, _ := g.AddValue(dtype.Float32, []int64{2, 3})
	n1, _ := g.AddNode(OpAdd, in1, in2)
	n1.Outputs[0].DType = dtype.Float32
	n1.Outputs[0].Shape = []int64{2, 3}
	n2, _ := g.AddNode(OpRelu, n1.Outputs[0])
	n2.Outputs[0].DType = dtype.Float32
	n2.Outputs[0].Shape = []int64{2, 3}

	selector := NewKernelSelector(nil)
	plan, err := NewExecutionPlan(g, selector, 4)
	if err != nil {
		t.Fatalf("NewExecutionPlan: %v", err)
	}

	if plan.Len() != 2 {
		t.Fatalf("plan.Len() = %d, want 2", plan.Len())
	}
	if plan.GraphID() != g.GraphID() || plan.GraphID() == 0 {
		t.Fatalf("plan.GraphID() = %d, want graph ID %d", plan.GraphID(), g.GraphID())
	}
	if plan.MaxWorkers() != 4 {
		t.Fatalf("plan.MaxWorkers() = %d, want 4", plan.MaxWorkers())
	}

	steps := plan.Steps()
	if len(steps) != 2 {
		t.Fatalf("steps = %d, want 2", len(steps))
	}
	if steps[0].ID != n1.ID || steps[1].ID != n2.ID {
		t.Fatalf("step order = %v, want [%d %d]", steps, n1.ID, n2.ID)
	}
}

func TestExecutionPlanValues(t *testing.T) {
	g := NewGraph("test-graph")
	in1, _ := g.AddValue(dtype.Float32, []int64{2, 3})
	in2, _ := g.AddValue(dtype.Float32, []int64{2, 3})
	n1, _ := g.AddNode(OpAdd, in1, in2)
	n1.Outputs[0].DType = dtype.Float32
	n1.Outputs[0].Shape = []int64{2, 3}

	selector := NewKernelSelector(nil)
	plan, err := NewExecutionPlan(g, selector, 4)
	if err != nil {
		t.Fatalf("NewExecutionPlan: %v", err)
	}

	values := plan.Values()
	// Only produced values (outputs of nodes) are tracked, not input values
	if len(values) != 1 {
		t.Fatalf("values = %d, want 1", len(values))
	}

	if _, ok := values[in1.ID]; ok {
		t.Fatal("in1 should not be in values (input, not produced)")
	}

	outInfo, ok := values[n1.Outputs[0].ID]
	if !ok {
		t.Fatal("output not in values")
	}
	if outInfo.Producer != n1.ID {
		t.Fatalf("out Producer = %v, want %d", outInfo.Producer, n1.ID)
	}
	if len(outInfo.Consumers) != 0 {
		t.Fatalf("out Consumers = %v, want 0", outInfo.Consumers)
	}
	if !outInfo.IsOutput {
		t.Fatal("out.IsOutput should be true")
	}
}

func TestExecutionEngineRun(t *testing.T) {
	g := NewGraph("exec-test")
	in1, _ := g.AddValue(dtype.Float32, []int64{2})
	in2, _ := g.AddValue(dtype.Float32, []int64{2})
	n1, _ := g.AddNode(OpAdd, in1, in2)
	n2, _ := g.AddNode(OpAdd, n1.Outputs[0], in2)
	n1.Outputs[0].DType = dtype.Float32
	n1.Outputs[0].Shape = []int64{2}
	n2.Outputs[0].DType = dtype.Float32
	n2.Outputs[0].Shape = []int64{2}

	selector := NewKernelSelector(nil)
	plan, err := NewExecutionPlan(g, selector, 4)
	if err != nil {
		t.Fatalf("NewExecutionPlan: %v", err)
	}

	exec := newTestExecutor()
	engine := NewExecutionEngine(plan, exec)
	engine.SetInputValue(in1.ID, float64(1))
	engine.SetInputValue(in2.ID, float64(2))

	err = engine.Run(context.Background(), nil)
	if err != nil {
		t.Fatalf("Run: %v", err)
	}

	if len(exec.executed) != 2 {
		t.Fatalf("executed = %d, want 2", len(exec.executed))
	}
	if exec.executed[0].ID != n1.ID {
		t.Fatalf("first executed = %d, want %d", exec.executed[0].ID, n1.ID)
	}
	if exec.executed[1].ID != n2.ID {
		t.Fatalf("second executed = %d, want %d", exec.executed[1].ID, n2.ID)
	}
}

func TestExecutionEngineCancellation(t *testing.T) {
	g := NewGraph("exec-cancel")
	in1, _ := g.AddValue(dtype.Float32, []int64{2})
	in2, _ := g.AddValue(dtype.Float32, []int64{2})
	n1, _ := g.AddNode(OpAdd, in1, in2)
	n1.Outputs[0].DType = dtype.Float32
	n1.Outputs[0].Shape = []int64{2}
	n2, _ := g.AddNode(OpAdd, n1.Outputs[0], in2)
	n2.Outputs[0].DType = dtype.Float32
	n2.Outputs[0].Shape = []int64{2}

	selector := NewKernelSelector(nil)
	plan, err := NewExecutionPlan(g, selector, 4)
	if err != nil {
		t.Fatalf("NewExecutionPlan: %v", err)
	}

	exec := newTestExecutor()
	engine := NewExecutionEngine(plan, exec)

	ctx, cancel := context.WithCancel(context.Background())
	go func() {
		cancel()
	}()

	err = engine.Run(ctx, nil)
	if err == nil {
		t.Fatal("expected context cancellation error")
	}
}

func TestExecutionEngineExecutorError(t *testing.T) {
	g := NewGraph("exec-err")
	in1, _ := g.AddValue(dtype.Float32, []int64{2})
	n1, _ := g.AddNode(OpAdd, in1, in1)
	n1.Outputs[0].DType = dtype.Float32
	n1.Outputs[0].Shape = []int64{2}

	selector := NewKernelSelector(nil)
	plan, err := NewExecutionPlan(g, selector, 4)
	if err != nil {
		t.Fatalf("NewExecutionPlan: %v", err)
	}

	exec := &testExecutor{shouldErr: true}
	engine := NewExecutionEngine(plan, exec)

	err = engine.Run(context.Background(), nil)
	if err == nil {
		t.Fatal("expected executor error")
	}
}

func TestExecutionEngineNilPlan(t *testing.T) {
	exec := newTestExecutor()
	engine := NewExecutionEngine(nil, exec)
	if err := engine.Run(context.Background(), nil); err == nil {
		t.Fatal("nil plan should be rejected")
	}
}

func TestExecutionEngineNilExecutor(t *testing.T) {
	g := NewGraph("exec-nil-exec")
	in1, _ := g.AddValue(dtype.Float32, []int64{2})
	n1, _ := g.AddNode(OpAdd, in1, in1)
	n1.Outputs[0].DType = dtype.Float32
	n1.Outputs[0].Shape = []int64{2}

	selector := NewKernelSelector(nil)
	plan, err := NewExecutionPlan(g, selector, 4)
	if err != nil {
		t.Fatalf("NewExecutionPlan: %v", err)
	}

	engine := NewExecutionEngine(plan, nil)
	if err := engine.Run(context.Background(), nil); err == nil {
		t.Fatal("nil executor should be rejected")
	}
}

func TestKernelSelector(t *testing.T) {
	selector := NewKernelSelector(nil)

	spec := compute.KernelSpec{
		Operation: "add",
		DType:     dtype.Float32,
		Layout:    tensor.LayoutContiguous,
	}
	cpuDevice := accelerator.Device{Kind: accelerator.DeviceKindCPU, ID: "cpu:0"}
	backend, err := selector.Select(spec, cpuDevice)
	if err != nil {
		t.Fatalf("Select: %v", err)
	}
	if backend != compute.BackendReference {
		t.Fatalf("backend = %v, want %v", backend, compute.BackendReference)
	}

	// Int64 add has no documented coverage on any backend (compute reference
	// kernels are float-only), so selection fails explicitly instead of
	// planning a step no kernel can execute.
	intSpec := compute.KernelSpec{
		Operation: "add",
		DType:     dtype.Int64,
		Layout:    tensor.LayoutContiguous,
	}
	if _, err := selector.Select(intSpec, cpuDevice); !errors.Is(err, errs.ErrUnsupportedBackend) {
		t.Fatalf("Select int64 error = %v, want ErrUnsupportedBackend", err)
	}

	badSpec := compute.KernelSpec{
		Operation: "",
		DType:     dtype.Float32,
		Layout:    tensor.LayoutContiguous,
	}
	if _, err := selector.Select(badSpec, cpuDevice); err == nil {
		t.Fatal("invalid spec should be rejected")
	}
}

func TestKernelSelectorNilPreference(t *testing.T) {
	selector := NewKernelSelector(nil)
	if selector == nil {
		t.Fatal("NewSelector(nil) should not return nil")
	}
	if selector.preference == nil {
		t.Fatal("selector.preference should not be nil")
	}
	if len(selector.preference) != 3 {
		t.Fatalf("preference len = %d, want 3", len(selector.preference))
	}
}
