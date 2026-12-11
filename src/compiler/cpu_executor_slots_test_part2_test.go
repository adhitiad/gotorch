package compiler

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
)

// TestWithMemoryPlanRejectsForeignGraph membuktikan plan dari graph lain
// ditolak eksplisit dan executor tetap dapat dipakai tanpa reuse.
func TestWithMemoryPlanRejectsForeignGraph(t *testing.T) {
	g, aID, bID, _, _, _, _, outID := buildSlotReuseGraph(t)
	plan, err := LowerGraph(g, NewKernelSelector(nil), 1)
	if err != nil {
		t.Fatalf("LowerGraph: %v", err)
	}
	other := NewGraph("foreign")
	ov, err := other.AddValue(dtype.Float64, []int64{4})
	if err != nil {
		t.Fatalf("AddValue other: %v", err)
	}
	on, err := other.AddNode(OpRelu, ov)
	if err != nil {
		t.Fatalf("AddNode other: %v", err)
	}
	if _, err := other.AddNode(OpOutput, on.Outputs[0]); err != nil {
		t.Fatalf("AddNode other output: %v", err)
	}
	if err := AssignInferredOutputs(other); err != nil {
		t.Fatalf("AssignInferredOutputs other: %v", err)
	}
	otherPlan, err := LowerGraph(other, NewKernelSelector(nil), 1)
	if err != nil {
		t.Fatalf("LowerGraph other: %v", err)
	}
	foreign, err := NewMemoryPlan(other, otherPlan)
	if err != nil {
		t.Fatalf("NewMemoryPlan other: %v", err)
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
	if _, err := exec.WithMemoryPlan(foreign); err == nil {
		t.Fatalf("WithMemoryPlan plan asing harus ditolak")
	}
	a, b := slotReuseInputs(t)
	defer a.Close()
	defer b.Close()
	outs, err := RunCPU(context.Background(), g, map[ValueID]any{aID: a, bID: b})
	if err != nil {
		t.Fatalf("RunCPU setelah penolakan: %v", err)
	}
	defer outs[outID].Close()
	assertF64Equal(t, "RunCPU pasca-tolak", readF64(t, outs[outID]), slotReuseWant)
}
