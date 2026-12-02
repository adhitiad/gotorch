package compiler

import (
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
)

func TestNewMemoryPlan(t *testing.T) {
	g := NewGraph("test-graph")
	in1, _ := g.AddValue(dtype.Float32, []int64{2, 3})
	in2, _ := g.AddValue(dtype.Float32, []int64{2, 3})
	n1, _ := g.AddNode(OpAdd, in1, in2)
	n1.Outputs[0].DType = dtype.Float32
	n1.Outputs[0].Shape = []int64{2, 3}
	n2, _ := g.AddNode(OpMul, n1.Outputs[0], in2)
	n2.Outputs[0].DType = dtype.Float32
	n2.Outputs[0].Shape = []int64{2, 3}

	selector := NewKernelSelector(nil)
	plan, err := NewExecutionPlan(g, selector, 4)
	if err != nil {
		t.Fatalf("NewExecutionPlan: %v", err)
	}

	if _, err := NewMemoryPlan(g, plan); err != nil {
		t.Fatalf("NewMemoryPlan: %v", err)
	}

	if plan.Len() != 2 {
		t.Fatalf("plan.Len() = %d, want 2", plan.Len())
	}
}

func TestMemoryPlanAllocatorID(t *testing.T) {
	g := NewGraph("test-graph")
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

	mp, err := NewMemoryPlan(g, plan)
	if err != nil {
		t.Fatalf("NewMemoryPlan: %v", err)
	}

	if mp.AllocatorID(n1.Outputs[0].ID) == -1 {
		t.Fatal("n1 output should have an allocator ID")
	}
	if mp.AllocatorID(n2.Outputs[0].ID) == -1 {
		t.Fatal("n2 output should have an allocator ID")
	}
}

func TestMemoryPlanLiveRange(t *testing.T) {
	g := NewGraph("test-graph")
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

	mp, err := NewMemoryPlan(g, plan)
	if err != nil {
		t.Fatalf("NewMemoryPlan: %v", err)
	}

	lr := mp.LiveRange(n1.Outputs[0].ID)
	if lr[0] == -1 || lr[1] == -1 {
		t.Fatalf("n1 output live range not set: %v", lr)
	}
}

func TestMemoryPlanNilGraph(t *testing.T) {
	if _, err := NewMemoryPlan(nil, nil); err == nil {
		t.Fatal("nil graph should be rejected")
	}
}

func TestMemoryPlanNilPlan(t *testing.T) {
	g := NewGraph("test-graph")
	if _, err := NewMemoryPlan(g, nil); err == nil {
		t.Fatal("nil plan should be rejected")
	}
}

func TestMemoryPlanNilMemoryPlan(t *testing.T) {
	var mp *MemoryPlan
	if mp.AllocatorID(0) != -1 {
		t.Fatal("nil plan AllocatorID should return -1")
	}
	if mp.LiveRange(0) != [2]int64{-1, -1} {
		t.Fatal("nil plan LiveRange should return [-1, -1]")
	}
	if mp.MaxAllocators() != 0 {
		t.Fatal("nil plan MaxAllocators should return 0")
	}
	if mp.TotalBytes() != 0 {
		t.Fatal("nil plan TotalBytes should return 0")
	}
	if mp.PeakBytes() != 0 {
		t.Fatal("nil plan PeakBytes should return 0")
	}
}

func TestMemoryPlanEmptyGraph(t *testing.T) {
	g := NewGraph("empty-graph")
	selector := NewKernelSelector(nil)
	plan, err := NewExecutionPlan(g, selector, 4)
	if err != nil {
		t.Fatalf("NewExecutionPlan: %v", err)
	}
	if _, err := NewMemoryPlan(g, plan); err != nil {
		t.Fatalf("empty graph should not error: %v", err)
	}
}
