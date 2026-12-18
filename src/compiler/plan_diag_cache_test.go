package compiler

import (
	"context"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestExecutionPlanExplain(t *testing.T) {
	g, _, _, _ := buildAddReluGraph(t)
	plan, err := LowerGraph(g, NewKernelSelector(nil), 1)
	if err != nil {
		t.Fatalf("LowerGraph: %v", err)
	}
	explain := plan.Explain()
	if explain.GraphID != g.GraphID() {
		t.Fatalf("GraphID=%d want %d", explain.GraphID, g.GraphID())
	}
	if len(explain.Steps) != len(plan.Steps()) {
		t.Fatalf("steps=%d want %d", len(explain.Steps), len(plan.Steps()))
	}
	if explain.MaxWorkers != plan.MaxWorkers() {
		t.Fatalf("MaxWorkers=%d want %d", explain.MaxWorkers, plan.MaxWorkers())
	}
}

func TestExecutionEngineRunProfiled(t *testing.T) {
	g, in1, in2, _ := buildAddReluGraph(t)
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
	a, _ := tensor.From[float32]([]float32{1, 2, 3, 4}, 2, 2)
	b, _ := tensor.From[float32]([]float32{5, 6, 7, 8}, 2, 2)
	defer a.Close()
	defer b.Close()
	engine := NewExecutionEngine(plan, exec)
	engine.SetInputValue(in1, a)
	engine.SetInputValue(in2, b)
	profile, err := engine.RunProfiled(context.Background(), nil)
	if err != nil {
		t.Fatalf("RunProfiled: %v", err)
	}
	if len(profile.Steps) != len(plan.Steps()) {
		t.Fatalf("profile steps=%d want %d", len(profile.Steps), len(plan.Steps()))
	}
	if profile.Total < 0 {
		t.Fatalf("profile total=%v want >=0", profile.Total)
	}
	for _, s := range profile.Steps {
		if s.Duration < 0 {
			t.Fatalf("step %d negative duration %v", s.StepID, s.Duration)
		}
	}
}

func TestCompileCacheInvalidateAndClear(t *testing.T) {
	g, _, _, _ := buildAddReluGraph(t)
	plan, err := LowerGraph(g, NewKernelSelector(nil), 1)
	if err != nil {
		t.Fatalf("LowerGraph: %v", err)
	}
	key := CompileCacheKey{GraphID: g.GraphID(), IRVersion: g.IRVersion(), NodeCount: g.Len(), ValueCount: g.ValueLen(), Layout: 0, MaxWorkers: 1}
	cache := NewCompileCache(1024 * 1024)
	if !cache.Put(key, plan) {
		t.Fatal("Put failed")
	}
	if cache.Get(key) == nil {
		t.Fatal("Get returned nil")
	}
	cache.Invalidate(key)
	if cache.Get(key) != nil {
		t.Fatal("Invalidate did not remove entry")
	}
	if cache.Len() != 0 {
		t.Fatalf("Len=%d want 0", cache.Len())
	}
	if !cache.Put(key, plan) {
		t.Fatal("Put after invalidate failed")
	}
	cache.Clear()
	if cache.Len() != 0 {
		t.Fatalf("Len=%d want 0 after Clear", cache.Len())
	}
	_ = time.Now()
}

func TestCompileCacheInvalidateGraph(t *testing.T) {
	g, _, _, _ := buildAddReluGraph(t)
	plan, err := LowerGraph(g, NewKernelSelector(nil), 1)
	if err != nil {
		t.Fatalf("LowerGraph: %v", err)
	}
	cache := NewUnboundedCompileCache()
	key := CompileCacheKey{GraphID: g.GraphID(), IRVersion: g.IRVersion(), MaxWorkers: 1}
	cache.Put(key, plan)
	cache.InvalidateGraph(g.GraphID())
	if cache.Len() != 0 {
		t.Fatalf("Len=%d want 0", cache.Len())
	}
}

func TestSemanticEquivalenceAfterPipelineOptimization(t *testing.T) {
	g := NewGraph("eq-pipeline")
	a, _ := g.AddValue(dtype.Float32, []int64{4})
	b, _ := g.AddValue(dtype.Float32, []int64{4})
	if err := g.SetConstantValue(a.ID, []float64{1, 2, 3, 4}); err != nil {
		t.Fatal(err)
	}
	if err := g.SetConstantValue(b.ID, []float64{5, 6, 7, 8}); err != nil {
		t.Fatal(err)
	}
	addN, _ := g.AddNode(OpAdd, a, b)
	rl, _ := g.AddNode(OpRelu, addN.Outputs[0])
	if _, err := g.AddNode(OpOutput, rl.Outputs[0]); err != nil {
		t.Fatal(err)
	}
	if err := AssignInferredOutputs(g); err != nil {
		t.Fatal(err)
	}
	ref, err := g.Clone()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := RunPipeline(g, nil); err != nil {
		t.Fatalf("RunPipeline: %v", err)
	}
	compiled, err := RunCPU(context.Background(), g, nil)
	if err != nil {
		t.Fatalf("RunCPU compiled: %v", err)
	}
	eager, err := RunEager(context.Background(), ref, nil)
	if err != nil {
		t.Fatalf("RunEager ref: %v", err)
	}
	assertTensorClose(t, firstOutputTensor(t, compiled), firstOutputTensor(t, eager), 1e-5)
}
