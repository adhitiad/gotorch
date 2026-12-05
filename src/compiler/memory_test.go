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

func buildReuseGraph(t *testing.T) (*Graph, *MemoryPlan, *Node, *Node, *Node, *Node) {
	t.Helper()
	g := NewGraph("mem-reuse-graph")
	var inputs []*Value
	for i := 0; i < 3; i++ {
		v, err := g.AddValue(dtype.Float32, []int64{2})
		if err != nil {
			t.Fatalf("AddValue: %v", err)
		}
		inputs = append(inputs, v)
	}
	n1, err := g.AddNode(OpAdd, inputs[0], inputs[1])
	if err != nil {
		t.Fatalf("AddNode n1: %v", err)
	}
	n2, err := g.AddNode(OpAdd, n1.Outputs[0], inputs[2])
	if err != nil {
		t.Fatalf("AddNode n2: %v", err)
	}
	n3, err := g.AddNode(OpAdd, n2.Outputs[0], inputs[0])
	if err != nil {
		t.Fatalf("AddNode n3: %v", err)
	}
	n4, err := g.AddNode(OpAdd, n3.Outputs[0], inputs[1])
	if err != nil {
		t.Fatalf("AddNode n4: %v", err)
	}
	if _, err := g.AddNode(OpOutput, n4.Outputs[0]); err != nil {
		t.Fatalf("AddNode output: %v", err)
	}
	if err := AssignInferredOutputs(g); err != nil {
		t.Fatalf("AssignInferredOutputs: %v", err)
	}
	plan, err := NewExecutionPlan(g, NewKernelSelector(nil), 2)
	if err != nil {
		t.Fatalf("NewExecutionPlan: %v", err)
	}
	mp, err := NewMemoryPlan(g, plan)
	if err != nil {
		t.Fatalf("NewMemoryPlan: %v", err)
	}
	return g, mp, n1, n2, n3, n4
}

func TestMemoryPlanLiveRangeExtendsToLastConsumer(t *testing.T) {
	g := NewGraph("mem-range")
	in1, _ := g.AddValue(dtype.Float32, []int64{2})
	in2, _ := g.AddValue(dtype.Float32, []int64{2})
	n1, _ := g.AddNode(OpAdd, in1, in2)
	n1.Outputs[0].DType = dtype.Float32
	n1.Outputs[0].Shape = []int64{2}
	n2, _ := g.AddNode(OpAdd, n1.Outputs[0], in2)
	n2.Outputs[0].DType = dtype.Float32
	n2.Outputs[0].Shape = []int64{2}
	n3, _ := g.AddNode(OpAdd, n1.Outputs[0], in1)
	n3.Outputs[0].DType = dtype.Float32
	n3.Outputs[0].Shape = []int64{2}
	n4, _ := g.AddNode(OpAdd, n2.Outputs[0], n3.Outputs[0])
	n4.Outputs[0].DType = dtype.Float32
	n4.Outputs[0].Shape = []int64{2}
	if _, err := g.AddNode(OpOutput, n4.Outputs[0]); err != nil {
		t.Fatalf("AddNode output: %v", err)
	}
	if err := AssignInferredOutputs(g); err != nil {
		t.Fatalf("AssignInferredOutputs: %v", err)
	}
	plan, err := NewExecutionPlan(g, NewKernelSelector(nil), 2)
	if err != nil {
		t.Fatalf("NewExecutionPlan: %v", err)
	}
	mp, err := NewMemoryPlan(g, plan)
	if err != nil {
		t.Fatalf("NewMemoryPlan: %v", err)
	}
	// n1's output feeds two consumers (n2 at step 1, n3 at step 2) and is then
	// dead: the live range must extend to the last consumer, not stop at birth.
	lr := mp.LiveRange(n1.Outputs[0].ID)
	if lr != [2]int64{0, 2} {
		t.Fatalf("n1 output live range = %v, want [0 2]", lr)
	}
}

func TestMemoryPlanBufferReuseDisjointRanges(t *testing.T) {
	g, mp, n1, n2, n3, n4 := buildReuseGraph(t)
	_ = g
	_ = n2
	_ = n4
	// Chain graph: n1's output is last consumed by n2 (step 1) and n3's
	// producer (step 2) depends on n2, so n3's output may reuse n1's slot.
	if mp.AllocatorID(n3.Outputs[0].ID) != mp.AllocatorID(n1.Outputs[0].ID) {
		t.Fatalf("allocator IDs differ: n3=%d n1=%d; expected buffer reuse",
			mp.AllocatorID(n3.Outputs[0].ID), mp.AllocatorID(n1.Outputs[0].ID))
	}
	if mp.values[n3.Outputs[0].ID].ReuseFrom != n1.Outputs[0].ID {
		t.Fatalf("ReuseFrom = %d, want %d", mp.values[n3.Outputs[0].ID].ReuseFrom, n1.Outputs[0].ID)
	}
}

func TestMemoryPlanAliasConstraintPreventsReuse(t *testing.T) {
	g, _, _, n2, _, n4 := buildReuseGraph(t)
	if err := g.SetAliasConstraint(n2.Outputs[0].ID, true); err != nil {
		t.Fatalf("SetAliasConstraint: %v", err)
	}
	plan, err := NewExecutionPlan(g, NewKernelSelector(nil), 2)
	if err != nil {
		t.Fatalf("NewExecutionPlan: %v", err)
	}
	aliasMP, err := NewMemoryPlan(g, plan)
	if err != nil {
		t.Fatalf("NewMemoryPlan: %v", err)
	}
	if aliasMP.AllocatorID(n4.Outputs[0].ID) == aliasMP.AllocatorID(n2.Outputs[0].ID) {
		t.Fatal("alias-constrained value must not share an allocator slot")
	}
	if aliasMP.AliasViolation() {
		t.Fatal("planned alias usage must not produce an alias violation")
	}
}

func TestMemoryPlanRejectsPlanFromDifferentGraph(t *testing.T) {
	g := NewGraph("mem-plan-mismatch")
	in1, _ := g.AddValue(dtype.Float32, []int64{2})
	in2, _ := g.AddValue(dtype.Float32, []int64{2})
	n, _ := g.AddNode(OpAdd, in1, in2)
	n.Outputs[0].DType = dtype.Float32
	n.Outputs[0].Shape = []int64{2}
	if _, err := g.AddNode(OpOutput, n.Outputs[0]); err != nil {
		t.Fatalf("AddNode output: %v", err)
	}
	if err := AssignInferredOutputs(g); err != nil {
		t.Fatalf("AssignInferredOutputs: %v", err)
	}
	plan, err := NewExecutionPlan(g, NewKernelSelector(nil), 1)
	if err != nil {
		t.Fatalf("NewExecutionPlan: %v", err)
	}
	if _, err := NewMemoryPlan(g, plan); err != nil {
		t.Fatalf("NewMemoryPlan: %v", err)
	}
	other := NewGraph("mem-plan-mismatch-other")
	if _, err := NewMemoryPlan(other, plan); err == nil {
		t.Fatal("memory plan from a different graph should be rejected")
	}
}

func TestMemoryPlanAllocatorDeterministic(t *testing.T) {
	g, mp, n1, n2, n3, n4 := buildReuseGraph(t)
	_ = g
	_ = n1
	_ = n2
	_ = n3
	_ = n4
	plan, err := NewExecutionPlan(g, NewKernelSelector(nil), 2)
	if err != nil {
		t.Fatalf("NewExecutionPlan: %v", err)
	}
	mp2, err := NewMemoryPlan(g, plan)
	if err != nil {
		t.Fatalf("NewMemoryPlan: %v", err)
	}
	if mp.TotalBytes() != mp2.TotalBytes() || mp.PeakBytes() != mp2.PeakBytes() {
		t.Fatalf("memory accounting is not deterministic: total %d/%d peak %d/%d",
			mp.TotalBytes(), mp2.TotalBytes(), mp.PeakBytes(), mp2.PeakBytes())
	}
}
