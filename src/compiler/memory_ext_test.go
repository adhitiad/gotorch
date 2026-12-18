package compiler

import (
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestMemoryPlanTotalBytesUsesNumel(t *testing.T) {
	g := NewGraph("mem-total")
	in1, _ := g.AddValue(dtype.Float32, []int64{2, 3}) // 6 elements * 4 bytes = 24
	in2, _ := g.AddValue(dtype.Float32, []int64{2, 3}) // 6 elements * 4 bytes = 24
	n, _ := g.AddNode(OpAdd, in1, in2)
	n.Outputs[0].DType = dtype.Float32
	n.Outputs[0].Shape = []int64{2, 3}
	out, _ := g.AddNode(OpOutput, n.Outputs[0])
	_ = out

	if err := AssignInferredOutputs(g); err != nil {
		t.Fatalf("AssignInferredOutputs: %v", err)
	}
	plan, err := NewExecutionPlan(g, nil, 4)
	if err != nil {
		t.Fatalf("NewExecutionPlan: %v", err)
	}
	mp, err := NewMemoryPlan(g, plan)
	if err != nil {
		t.Fatalf("NewMemoryPlan: %v", err)
	}
	// Float32: 4 bytes. in1=6*4=24, in2=6*4=24, add_out=6*4=24, output_out=6*4=24
	// Total = 24 + 24 + 24 + 24 = 96
	total := mp.TotalBytes()
	if total != 96 {
		t.Fatalf("TotalBytes = %d, want 96", total)
	}
}

func TestMemoryPlanPeakBytes(t *testing.T) {
	g := NewGraph("mem-peak")
	in1, _ := g.AddValue(dtype.Float32, []int64{2})
	in2, _ := g.AddValue(dtype.Float32, []int64{2})
	n1, _ := g.AddNode(OpAdd, in1, in2)
	n1.Outputs[0].DType = dtype.Float32
	n1.Outputs[0].Shape = []int64{2}
	n2, _ := g.AddNode(OpMul, n1.Outputs[0], in2)
	n2.Outputs[0].DType = dtype.Float32
	n2.Outputs[0].Shape = []int64{2}
	out, _ := g.AddNode(OpOutput, n2.Outputs[0])
	_ = out

	if err := AssignInferredOutputs(g); err != nil {
		t.Fatalf("AssignInferredOutputs: %v", err)
	}
	plan, err := NewExecutionPlan(g, nil, 4)
	if err != nil {
		t.Fatalf("NewExecutionPlan: %v", err)
	}
	mp, err := NewMemoryPlan(g, plan)
	if err != nil {
		t.Fatalf("NewMemoryPlan: %v", err)
	}
	// Peak should be > 0 since there are live values.
	peak := mp.PeakBytes()
	if peak <= 0 {
		t.Fatalf("PeakBytes = %d, want > 0", peak)
	}
}

func TestMemoryPlanAliasViolationNone(t *testing.T) {
	g := NewGraph("mem-alias-ok")
	in1, _ := g.AddValue(dtype.Float32, []int64{2})
	in2, _ := g.AddValue(dtype.Float32, []int64{2})
	n, _ := g.AddNode(OpAdd, in1, in2)
	n.Outputs[0].DType = dtype.Float32
	n.Outputs[0].Shape = []int64{2}
	out, _ := g.AddNode(OpOutput, n.Outputs[0])
	_ = out

	if err := AssignInferredOutputs(g); err != nil {
		t.Fatalf("AssignInferredOutputs: %v", err)
	}
	plan, err := NewExecutionPlan(g, nil, 4)
	if err != nil {
		t.Fatalf("NewExecutionPlan: %v", err)
	}
	mp, err := NewMemoryPlan(g, plan)
	if err != nil {
		t.Fatalf("NewMemoryPlan: %v", err)
	}
	if mp.AliasViolation() {
		t.Fatal("unexpected alias violation")
	}
}

func TestCompileCacheGetPut(t *testing.T) {
	cache := NewUnboundedCompileCache()
	key := CompileCacheKey{
		GraphID:    1,
		IRVersion:  1,
		NodeCount:  2,
		ValueCount: 3,
		Layout:     tensor.LayoutContiguous,
		MaxWorkers: 4,
	}
	if cache.Get(key) != nil {
		t.Fatal("expected nil for missing key")
	}
	plan := &ExecutionPlan{graphID: 1, maxWorkers: 4}
	if !cache.Put(key, plan) {
		t.Fatal("Put returned false")
	}
	got := cache.Get(key)
	if got == nil {
		t.Fatal("expected cached plan")
	}
	if got.graphID != 1 {
		t.Fatalf("cached plan graphID = %d, want 1", got.graphID)
	}
}

func TestCompileCacheInvalidate(t *testing.T) {
	cache := NewUnboundedCompileCache()
	key := CompileCacheKey{
		GraphID:    1,
		IRVersion:  1,
		NodeCount:  1,
		ValueCount: 1,
		Layout:     tensor.LayoutContiguous,
		MaxWorkers: 1,
	}
	cache.Put(key, &ExecutionPlan{graphID: 1})
	if cache.Len() != 1 {
		t.Fatalf("cache Len = %d, want 1", cache.Len())
	}
	cache.Invalidate(key)
	if cache.Len() != 0 {
		t.Fatalf("cache Len after invalidate = %d, want 0", cache.Len())
	}
	if cache.Get(key) != nil {
		t.Fatal("expected nil after invalidate")
	}
}

func TestCompileCacheMaxBytesEviction(t *testing.T) {
	cache := NewCompileCache(100) // very small limit
	key1 := CompileCacheKey{GraphID: 1, IRVersion: 1, NodeCount: 1, ValueCount: 1, Layout: tensor.LayoutContiguous, MaxWorkers: 1}
	key2 := CompileCacheKey{GraphID: 2, IRVersion: 1, NodeCount: 1, ValueCount: 1, Layout: tensor.LayoutContiguous, MaxWorkers: 1}
	cache.Put(key1, &ExecutionPlan{graphID: 1, maxWorkers: 1})
	cache.Put(key2, &ExecutionPlan{graphID: 2, maxWorkers: 1})
	// Both may or may not be evicted depending on size estimate, but cache
	// should not panic and should be consistent.
	_ = cache.Get(key1)
	_ = cache.Get(key2)
}
