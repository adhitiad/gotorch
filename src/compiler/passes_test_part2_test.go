package compiler

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestLayoutPropagationKeepsGraphValidAndPlannable(t *testing.T) {
	g := NewGraph("layout-valid")
	in1, _ := g.AddValue(dtype.Float32, []int64{2})
	in2, _ := g.AddValue(dtype.Float32, []int64{2})
	n1, _ := g.AddNode(OpAdd, in1, in2)
	n1.Outputs[0].DType = dtype.Float32
	n1.Outputs[0].Shape = []int64{2}
	n2, _ := g.AddNode(OpMul, n1.Outputs[0], in2)
	n2.Outputs[0].DType = dtype.Float32
	n2.Outputs[0].Shape = []int64{2}
	outNode, err := g.AddNode(OpOutput, n2.Outputs[0])
	if err != nil {
		t.Fatal(err)
	}
	outNode.Outputs[0].DType = dtype.Float32
	outNode.Outputs[0].Shape = []int64{2}
	diag2, err := RunLayoutPropagation(g)
	if err != nil {
		t.Fatalf("RunLayoutPropagation: %v", err)
	}
	if diag2.Pass != "layout_propagation" {
		t.Fatalf("diag2.Pass = %q", diag2.Pass)
	}
	if err := g.ValidateWithArity(); err != nil {
		t.Fatalf("layout propagation broke graph validity: %v", err)
	}
	plan, err := NewExecutionPlan(g, NewKernelSelector(nil), 2)
	if err != nil {
		t.Fatalf("NewExecutionPlan after layout propagation: %v", err)
	}
	memoryPlan, err := NewMemoryPlan(g, plan)
	if err != nil {
		t.Fatalf("NewMemoryPlan after layout propagation: %v", err)
	}
	if memoryPlan.PeakBytes() <= 0 {
		t.Fatalf("PeakBytes = %d, want > 0 after layout propagation", memoryPlan.PeakBytes())
	}
}

func TestPipelineKeepsReferenceViaClone(t *testing.T) {
	g := NewGraph("ref")
	in1, _ := g.AddValue(dtype.Float32, []int64{2})
	in2, _ := g.AddValue(dtype.Float32, []int64{2})
	n, _ := g.AddNode(OpAdd, in1, in2)
	out, _ := g.AddNode(OpOutput, n.Outputs[0])
	n.Outputs[0].DType = dtype.Float32
	n.Outputs[0].Shape = []int64{2}

	reference, err := g.Clone()
	if err != nil {
		t.Fatal(err)
	}
	// Optimize the original.
	if _, err := RunPipeline(g, nil); err != nil {
		t.Fatal(err)
	}
	// Reference graph should be unchanged structurally.
	refN, _ := reference.Node(n.ID)
	if refN == nil {
		t.Fatal("reference graph lost node")
	}
	if refN.Op != OpAdd {
		t.Fatalf("reference node op = %v, want Add", refN.Op)
	}
	_, ok := reference.Node(out.ID)
	if !ok {
		t.Fatal("reference graph lost output node")
	}
	_ = reference
}

// TestCSEPreservesDistinctConstants membuktikan regresi audit T29.2:
// node OpConstant yang berbeda nilai tidak boleh ter-merge oleh CSE.
// Key lama (op+input+attrs) untuk konstanta selalu kosong sehingga
// semua konstanta ter-merge ke konstanta pertama dan hasil eksekusi
// berubah diam-diam. Hal yang sama berlaku untuk OpPlaceholder.
func TestCSEPreservesDistinctConstants(t *testing.T) {
	g := NewGraph("cse-const")
	in, _ := g.AddValue(dtype.Float64, []int64{2})
	mkConst := func(v float64) *Value {
		n, err := g.AddNode(OpConstant)
		if err != nil {
			t.Fatal(err)
		}
		out := n.Outputs[0]
		out.DType = dtype.Float64
		out.Shape = []int64{1}
		if err := g.SetConstantValue(out.ID, []float64{v}); err != nil {
			t.Fatal(err)
		}
		return out
	}
	c1 := mkConst(2)
	c2 := mkConst(3)
	a1, err := g.AddNode(OpAdd, in, c1)
	if err != nil {
		t.Fatal(err)
	}
	a2, err := g.AddNode(OpAdd, in, c2)
	if err != nil {
		t.Fatal(err)
	}
	sum, err := g.AddNode(OpAdd, a1.Outputs[0], a2.Outputs[0])
	if err != nil {
		t.Fatal(err)
	}
	if _, err := g.AddNode(OpOutput, sum.Outputs[0]); err != nil {
		t.Fatal(err)
	}
	if _, err := RunShapePropagation(g); err != nil {
		t.Fatal(err)
	}
	diag, err := RunCommonSubexpressionElimination(g)
	if err != nil {
		t.Fatal(err)
	}
	if diag.Changed {
		t.Fatal("CSE changed a graph whose only leaves are distinct constants")
	}
	for _, c := range []*Value{c1, c2} {
		if _, ok := g.Node(c.From.ID); !ok {
			t.Fatalf("constant node %d was eliminated by CSE", c.From.ID)
		}
	}

	xt, err := tensor.From([]float64{10, 20}, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer xt.Close()
	outs, err := RunCPU(context.Background(), g, map[ValueID]any{in.ID: xt})
	if err != nil {
		t.Fatal(err)
	}
	for _, tv := range outs {
		defer tv.Close()
		got, err := tensor.Read[float64](tv)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{25, 45} // (x+2)+(x+3)
		if len(got) != len(want) {
			t.Fatalf("len got %d want %d (%v)", len(got), len(want), got)
		}
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("result[%d] got %v want %v", i, got[i], want[i])
			}
		}
	}

	// Placeholder berbeda identitas juga tidak boleh ter-merge.
	g2 := NewGraph("cse-placeholder")
	ph1, err := g2.AddNode(OpPlaceholder)
	if err != nil {
		t.Fatal(err)
	}
	ph1.Outputs[0].DType = dtype.Float64
	ph1.Outputs[0].Shape = []int64{2}
	ph2, err := g2.AddNode(OpPlaceholder)
	if err != nil {
		t.Fatal(err)
	}
	ph2.Outputs[0].DType = dtype.Float64
	ph2.Outputs[0].Shape = []int64{3}
	if _, err := RunCommonSubexpressionElimination(g2); err != nil {
		t.Fatal(err)
	}
	if _, ok := g2.Node(ph1.ID); !ok {
		t.Fatal("first placeholder node was eliminated")
	}
	if _, ok := g2.Node(ph2.ID); !ok {
		t.Fatal("second placeholder node was eliminated by CSE")
	}
}
