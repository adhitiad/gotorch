package compiler

import (
	"context"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func buildAddReluGraph(t *testing.T) (*Graph, ValueID, ValueID, ValueID) {
	t.Helper()
	g := NewGraph("cpu-add-relu")
	in1, err := g.AddValue(dtype.Float32, []int64{2, 2})
	if err != nil {
		t.Fatalf("AddValue: %v", err)
	}
	in2, err := g.AddValue(dtype.Float32, []int64{2, 2})
	if err != nil {
		t.Fatalf("AddValue: %v", err)
	}
	addN, err := g.AddNode(OpAdd, in1, in2)
	if err != nil {
		t.Fatalf("AddNode add: %v", err)
	}
	reluN, err := g.AddNode(OpRelu, addN.Outputs[0])
	if err != nil {
		t.Fatalf("AddNode relu: %v", err)
	}
	outN, err := g.AddNode(OpOutput, reluN.Outputs[0])
	if err != nil {
		t.Fatalf("AddNode output: %v", err)
	}
	if err := AssignInferredOutputs(g); err != nil {
		t.Fatalf("AssignInferredOutputs: %v", err)
	}
	return g, in1.ID, in2.ID, outN.Outputs[0].ID
}

func TestCPUExecutorRunsAddRelu(t *testing.T) {
	g, in1, in2, outID := buildAddReluGraph(t)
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
	defer exec.Close()
	if err := exec.LoadConstants(g); err != nil {
		t.Fatalf("LoadConstants: %v", err)
	}
	engine := NewExecutionEngine(plan, exec)

	a, err := tensor.From[float32]([]float32{-1, 2, -3, 4}, 2, 2)
	if err != nil {
		t.Fatalf("tensor.From a: %v", err)
	}
	defer a.Close()
	b, err := tensor.From[float32]([]float32{1, -5, 3, 0}, 2, 2)
	if err != nil {
		t.Fatalf("tensor.From b: %v", err)
	}
	defer b.Close()
	engine.SetInputValue(in1, a)
	engine.SetInputValue(in2, b)
	if err := engine.Run(context.Background(), nil); err != nil {
		t.Fatalf("Run: %v", err)
	}
	outAny, ok := engine.Outputs()[outID]
	if !ok {
		t.Fatalf("output %d not found", outID)
	}
	out, ok := outAny.(*tensor.Tensor)
	if !ok {
		t.Fatalf("output is %T, want *tensor.Tensor", outAny)
	}
	got, err := tensor.Read[float32](out)
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	want := []float32{0, 0, 0, 4}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("out[%d]=%v, want %v", i, got[i], want[i])
		}
	}
}

func TestRunCPUConvenience(t *testing.T) {
	g, in1, in2, outID := buildAddReluGraph(t)
	a, err := tensor.From[float32]([]float32{1, 2, 3, 4}, 2, 2)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer a.Close()
	b, err := tensor.From[float32]([]float32{5, 6, 7, 8}, 2, 2)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer b.Close()
	outs, err := RunCPU(context.Background(), g, map[ValueID]any{in1: a, in2: b})
	if err != nil {
		t.Fatalf("RunCPU: %v", err)
	}
	out, ok := outs[outID]
	if !ok {
		t.Fatalf("output %d missing", outID)
	}
	got, err := tensor.Read[float32](out)
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	want := []float32{6, 8, 10, 12}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("out[%d]=%v, want %v", i, got[i], want[i])
		}
	}
}

func TestRunCPUWithEagerFallbackOnUnsupportedBackend(t *testing.T) {
	g, in1, in2, outID := buildAddReluGraph(t)
	a, err := tensor.From[float32]([]float32{1, 2, 3, 4}, 2, 2)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer a.Close()
	b, err := tensor.From[float32]([]float32{5, 6, 7, 8}, 2, 2)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer b.Close()
	selector := NewKernelSelector(BackendPreference{compute.BackendBLAS})
	outs, fellBack, err := RunCPUWithSelectorAndEagerFallback(context.Background(), g, selector, 1, map[ValueID]any{in1: a, in2: b})
	if err != nil {
		t.Fatalf("RunCPUWithSelectorAndEagerFallback: %v", err)
	}
	if !fellBack {
		t.Fatal("expected eager fallback when BLAS-only selector cannot compile add/relu")
	}
	out, ok := outs[outID]
	if !ok {
		t.Fatalf("output %d missing", outID)
	}
	got, err := tensor.Read[float32](out)
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	want := []float32{6, 8, 10, 12}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("out[%d]=%v, want %v", i, got[i], want[i])
		}
	}
}

func TestRunCPUWithEagerFallbackNoFallbackWhenCompilable(t *testing.T) {
	g, in1, in2, _ := buildAddReluGraph(t)
	a, err := tensor.From[float32]([]float32{1, 2, 3, 4}, 2, 2)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer a.Close()
	b, err := tensor.From[float32]([]float32{5, 6, 7, 8}, 2, 2)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer b.Close()
	_, fellBack, err := RunCPUWithEagerFallback(context.Background(), g, map[ValueID]any{in1: a, in2: b})
	if err != nil {
		t.Fatalf("RunCPUWithEagerFallback: %v", err)
	}
	if fellBack {
		t.Fatal("did not expect eager fallback for supported CPU graph")
	}
}

func TestRunCPUWithEagerFallbackReturnsNonFallbackError(t *testing.T) {
	_, _, err := RunCPUWithEagerFallback(context.Background(), nil, nil)
	if err == nil {
		t.Fatal("expected error")
	}
	if !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("got %v, want ErrInvalidArgument", err)
	}
}
