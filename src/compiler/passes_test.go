package compiler

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestShapePropagationFillsKnownOutputs(t *testing.T) {
	g := NewGraph("shape-prop")
	in1, _ := g.AddValue(dtype.Float32, []int64{2, 3})
	in2, _ := g.AddValue(dtype.Float32, []int64{2, 3})
	n, _ := g.AddNode(OpAdd, in1, in2)
	// Output dtype/shape intentionally unset before propagation.
	n.Outputs[0].DType = dtype.Invalid
	n.Outputs[0].Shape = nil

	if err := g.Validate(); err != nil {
		t.Fatalf("Validate: %v", err)
	}
	diag, err := RunShapePropagation(g)
	if err != nil {
		t.Fatalf("RunShapePropagation: %v", err)
	}
	if diag.Pass != "shape_propagation" {
		t.Fatalf("diag.Pass = %q, want shape_propagation", diag.Pass)
	}
	if n.Outputs[0].DType != dtype.Float32 {
		t.Fatalf("output DType = %v, want Float32", n.Outputs[0].DType)
	}
	if len(n.Outputs[0].Shape) != 2 || n.Outputs[0].Shape[0] != 2 || n.Outputs[0].Shape[1] != 3 {
		t.Fatalf("output Shape = %v, want [2 3]", n.Outputs[0].Shape)
	}
}

func TestShapePropagationNilGraph(t *testing.T) {
	var g *Graph
	if _, err := RunShapePropagation(g); err == nil {
		t.Fatal("nil graph should be rejected")
	}
}

func TestShapePropagationReportsMetadataChange(t *testing.T) {
	g := NewGraph("shape-prop-changed")
	in1, _ := g.AddValue(dtype.Float32, []int64{2, 3})
	in2, _ := g.AddValue(dtype.Float32, []int64{2, 3})
	n, _ := g.AddNode(OpAdd, in1, in2)
	n.Outputs[0].DType = dtype.Invalid
	n.Outputs[0].Shape = nil

	diag, err := RunShapePropagation(g)
	if err != nil {
		t.Fatalf("first RunShapePropagation: %v", err)
	}
	if !diag.Changed {
		t.Fatal("first propagation should report changed metadata")
	}
	if n.Outputs[0].DType != dtype.Float32 || len(n.Outputs[0].Shape) != 2 {
		t.Fatalf("output metadata not committed: dtype=%v shape=%v", n.Outputs[0].DType, n.Outputs[0].Shape)
	}

	diag, err = RunShapePropagation(g)
	if err != nil {
		t.Fatalf("second RunShapePropagation: %v", err)
	}
	if diag.Changed {
		t.Fatal("second propagation should report no metadata change")
	}
}

func TestCommonSubexpressionElimination(t *testing.T) {
	g := NewGraph("cse")
	in1, _ := g.AddValue(dtype.Float32, []int64{2})
	in2, _ := g.AddValue(dtype.Float32, []int64{2})
	// Two identical add nodes on the same inputs.
	n1, _ := g.AddNode(OpAdd, in1, in2)
	n2, _ := g.AddNode(OpAdd, in1, in2)
	if _, err := g.AddNode(OpOutput, n2.Outputs[0]); err != nil {
		t.Fatalf("AddNode output: %v", err)
	}

	// Propagate shapes first so outputs are known.
	if _, err := RunShapePropagation(g); err != nil {
		t.Fatalf("RunShapePropagation: %v", err)
	}

	diag, err := RunCommonSubexpressionElimination(g)
	if err != nil {
		t.Fatalf("RunCommonSubexpressionElimination: %v", err)
	}
	if diag.Pass != "common_subexpression_elimination" {
		t.Fatalf("diag.Pass = %q", diag.Pass)
	}
	if !diag.Changed {
		t.Fatal("expected duplicate computation to be eliminated")
	}
	// n2 should be gone; n1 remains.
	if _, ok := g.Node(n2.ID); ok {
		t.Fatal("duplicate add node was not eliminated")
	}
	if _, ok := g.Node(n1.ID); !ok {
		t.Fatal("original add node was removed")
	}
	// Output node should now consume n1's output.
	consumers := 0
	for _, node := range g.Nodes() {
		for _, in := range node.Inputs {
			if in.ID == n1.Outputs[0].ID {
				consumers++
			}
		}
	}
	if consumers != 1 {
		t.Fatalf("expected 1 consumer of n1 output, got %d", consumers)
	}
}

func TestCommonSubexpressionEliminationSkipsSideEffect(t *testing.T) {
	g := NewGraph("cse-side-effect")
	in1, _ := g.AddValue(dtype.Float32, []int64{2})
	n1, _ := g.AddNode(OpRelu, in1)
	n2, _ := g.AddNode(OpRelu, in1)
	n1.Attrs[AttrSideEffect] = true
	n2.Attrs[AttrSideEffect] = true
	n1.Outputs[0].DType = dtype.Float32
	n1.Outputs[0].Shape = []int64{2}
	n2.Outputs[0].DType = dtype.Float32
	n2.Outputs[0].Shape = []int64{2}
	outNode, _ := g.AddNode(OpOutput, n2.Outputs[0])
	_ = outNode

	diag, err := RunCommonSubexpressionElimination(g)
	if err != nil {
		t.Fatalf("RunCommonSubexpressionElimination: %v", err)
	}
	if diag.Changed {
		t.Fatal("side-effect nodes should not be deduplicated")
	}
	if _, ok := g.Node(n1.ID); !ok {
		t.Fatal("side-effect node was removed")
	}
	if _, ok := g.Node(n2.ID); !ok {
		t.Fatal("side-effect node was removed")
	}
}

func TestCommonSubexpressionEliminationNilGraph(t *testing.T) {
	var g *Graph
	if _, err := RunCommonSubexpressionElimination(g); err == nil {
		t.Fatal("nil graph should be rejected")
	}
}

func TestGraphClone(t *testing.T) {
	g := NewGraph("clone")
	in1, _ := g.AddValue(dtype.Float32, []int64{2, 3})
	in2, _ := g.AddValue(dtype.Float32, []int64{2, 3})
	if err := g.SetConstantValue(in1.ID, []float64{1, 2, 3, 4, 5, 6}); err != nil {
		t.Fatalf("SetConstantValue: %v", err)
	}
	n, _ := g.AddNode(OpAdd, in1, in2)
	n.Outputs[0].DType = dtype.Float32
	n.Outputs[0].Shape = []int64{2, 3}
	if _, err := g.AddNode(OpOutput, n.Outputs[0]); err != nil {
		t.Fatalf("AddNode output: %v", err)
	}

	clone, err := g.Clone()
	if err != nil {
		t.Fatalf("Clone: %v", err)
	}
	if clone == g {
		t.Fatal("Clone returned the same graph")
	}
	if clone.GraphID() != g.GraphID() {
		t.Fatal("clone GraphID differs")
	}
	if clone.nextNodeID != g.nextNodeID || clone.nextValueID != g.nextValueID {
		t.Fatal("clone ID counters differ")
	}
	// Same structure.
	if clone.Len() != g.Len() || clone.ValueLen() != g.ValueLen() {
		t.Fatal("clone size differs")
	}
	// Mutating the clone must not affect the original.
	cn, _ := clone.Node(n.ID)
	cn.Attrs[AttrSideEffect] = true
	on, _ := g.Node(n.ID)
	if _, ok := on.Attrs[AttrSideEffect]; ok {
		t.Fatal("original graph attrs mutated via clone")
	}
	// Constant value preserved.
	data, ok := clone.GetConstantValue(in1.ID)
	if !ok {
		t.Fatal("clone lost constant value")
	}
	if len(data) != 6 || data[0] != 1 || data[5] != 6 {
		t.Fatalf("clone constant value = %v", data)
	}
}

func TestGraphCloneNilGraph(t *testing.T) {
	var g *Graph
	if _, err := g.Clone(); err == nil {
		t.Fatal("nil graph clone should be rejected")
	}
}

func TestRunPipeline(t *testing.T) {
	g := NewGraph("pipeline")
	in1, _ := g.AddValue(dtype.Float32, []int64{2})
	in2, _ := g.AddValue(dtype.Float32, []int64{2})
	if err := g.SetConstantValue(in1.ID, []float64{1, 2}); err != nil {
		t.Fatalf("SetConstantValue: %v", err)
	}
	if err := g.SetConstantValue(in2.ID, []float64{3, 4}); err != nil {
		t.Fatalf("SetConstantValue: %v", err)
	}
	n, _ := g.AddNode(OpAdd, in1, in2)
	if _, err := g.AddNode(OpOutput, n.Outputs[0]); err != nil {
		t.Fatalf("AddNode output: %v", err)
	}

	diags, err := RunPipeline(g, nil)
	if err != nil {
		t.Fatalf("RunPipeline: %v", err)
	}
	names := []string{}
	for _, d := range diags {
		names = append(names, d.Pass)
	}
	want := []string{"shape_propagation", "constant_fold", "common_subexpression_elimination", "dead_code_elimination", "layout_propagation", "fusion"}
	if len(names) != len(want) {
		t.Fatalf("pass names = %v, want %v", names, want)
	}
	for i := range want {
		if names[i] != want[i] {
			t.Fatalf("pass order[%d] = %q, want %q", i, names[i], want[i])
		}
	}
}

func TestRunPipelineDisablePass(t *testing.T) {
	g := NewGraph("pipeline-disable")
	in1, _ := g.AddValue(dtype.Float32, []int64{2})
	in2, _ := g.AddValue(dtype.Float32, []int64{2})
	if err := g.SetConstantValue(in1.ID, []float64{1, 2}); err != nil {
		t.Fatalf("SetConstantValue: %v", err)
	}
	if err := g.SetConstantValue(in2.ID, []float64{3, 4}); err != nil {
		t.Fatalf("SetConstantValue: %v", err)
	}
	n, _ := g.AddNode(OpAdd, in1, in2)
	if _, err := g.AddNode(OpOutput, n.Outputs[0]); err != nil {
		t.Fatalf("AddNode output: %v", err)
	}

	cfg := &PassConfig{Disabled: map[string]bool{"fusion": true}}
	diags, err := RunPipeline(g, cfg)
	if err != nil {
		t.Fatalf("RunPipeline: %v", err)
	}
	for _, d := range diags {
		if d.Pass == "fusion" {
			t.Fatal("fusion pass ran despite being disabled")
		}
	}
}

func TestRunPipelineNilGraph(t *testing.T) {
	var g *Graph
	if _, err := RunPipeline(g, nil); err == nil {
		t.Fatal("nil graph should be rejected")
	}
}

func TestRunPipelineRejectsInvalidGraph(t *testing.T) {
	// Graph violating arity should be rejected by the pipeline.
	g := NewGraph("invalid-arity")
	in1, _ := g.AddValue(dtype.Float32, []int64{2})
	in2, _ := g.AddValue(dtype.Float32, []int64{2})
	n, err := g.AddNode(OpRelu, in1)
	if err != nil {
		t.Fatal(err)
	}
	// Manually add a second input to violate Relu's arity contract.
	n.Inputs = append(n.Inputs, in2)
	n.Outputs[0].DType = dtype.Float32
	n.Outputs[0].Shape = []int64{2}

	if _, err := RunPipeline(g, nil); err == nil {
		t.Fatal("invalid-arity graph should be rejected by pipeline")
	}
}

func TestLayoutPropagation(t *testing.T) {
	g := NewGraph("layout")
	in1, _ := g.AddValue(dtype.Float32, []int64{2})
	n, _ := g.AddNode(OpRelu, in1)
	n.Outputs[0].DType = dtype.Float32
	n.Outputs[0].Shape = []int64{2}
	if _, err := g.AddNode(OpOutput, n.Outputs[0]); err != nil {
		t.Fatal(err)
	}
	diag, err := RunLayoutPropagation(g)
	if err != nil {
		t.Fatalf("RunLayoutPropagation: %v", err)
	}
	if diag.Pass != "layout_propagation" {
		t.Fatalf("diag.Pass = %q", diag.Pass)
	}
}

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
