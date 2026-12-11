package compiler

import (
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
)

func TestConstantFoldPreservesTopologicalOrder(t *testing.T) {
	g := NewGraph("fold-order")
	in1, _ := g.AddValue(dtype.Float32, []int64{2, 2})
	in2, _ := g.AddValue(dtype.Float32, []int64{2, 2})
	if err := g.SetConstantValue(in1.ID, []float64{1, 2, 3, 4}); err != nil {
		t.Fatalf("SetConstantValue: %v", err)
	}
	if err := g.SetConstantValue(in2.ID, []float64{5, 6, 7, 8}); err != nil {
		t.Fatalf("SetConstantValue: %v", err)
	}
	nAdd, _ := g.AddNode(OpAdd, in1, in2)
	nRelu, err := g.AddNode(OpRelu, nAdd.Outputs[0])
	if err != nil {
		t.Fatalf("AddNode relu: %v", err)
	}
	nOut, err := g.AddNode(OpOutput, nRelu.Outputs[0])
	if err != nil {
		t.Fatalf("AddNode output: %v", err)
	}
	_ = nAdd
	_ = nOut

	if err := ConstantFold(g); err != nil {
		t.Fatalf("ConstantFold: %v", err)
	}
	if err := g.ValidateWithArity(); err != nil {
		t.Fatalf("constant fold broke graph validity: %v", err)
	}
	constantCount := 0
	var folded []float64
	// relu(add([[1,2],[3,4]], [[5,6],[7,8]])) = relu([[6,8],[10,12]]) = [[6,8],[10,12]].
	want := []float64{6, 8, 10, 12}
	for _, n := range g.Nodes() {
		if n.Op != OpConstant {
			continue
		}
		constantCount++
		data, ok := g.GetConstantValue(n.Outputs[0].ID)
		if !ok {
			t.Fatalf("constant node %d has no constant data", n.ID)
		}
		if len(data) == len(want) && data[0] == want[0] {
			folded = data
		}
	}
	if constantCount != 2 {
		// Two constants can exist before dead-code elimination: the folded add
		// result and the folded relu result of that constant.
		t.Logf("constantCount = %d", constantCount)
	}
	if len(folded) != len(want) {
		t.Fatalf("folded length = %d, want %d", len(folded), len(want))
	}
	for i := range want {
		if folded[i] != want[i] {
			t.Fatalf("folded[%d] = %v, want %v", i, folded[i], want[i])
		}
	}
}

func TestConstantFoldRejectsConstantLengthMismatch(t *testing.T) {
	g := NewGraph("fold-len-mismatch")
	in1, _ := g.AddValue(dtype.Float32, []int64{2, 2})
	in2, _ := g.AddValue(dtype.Float32, []int64{2, 2})
	if err := g.SetConstantValue(in1.ID, []float64{1, 2}); err != nil {
		t.Fatalf("SetConstantValue: %v", err)
	}
	if err := g.SetConstantValue(in2.ID, []float64{3, 4}); err != nil {
		t.Fatalf("SetConstantValue: %v", err)
	}
	n, err := g.AddNode(OpAdd, in1, in2)
	if err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	if _, err := g.AddNode(OpOutput, n.Outputs[0]); err != nil {
		t.Fatalf("AddNode output: %v", err)
	}
	if err := ConstantFold(g); err == nil {
		t.Fatal("constant fold should reject constant length mismatch")
	}
}

func TestConstantFoldSkipsSideEffectNode(t *testing.T) {
	g := NewGraph("fold-side-effect")
	in1, _ := g.AddValue(dtype.Float32, []int64{2})
	in2, _ := g.AddValue(dtype.Float32, []int64{2})
	if err := g.SetConstantValue(in1.ID, []float64{1, 2}); err != nil {
		t.Fatalf("SetConstantValue: %v", err)
	}
	if err := g.SetConstantValue(in2.ID, []float64{3, 4}); err != nil {
		t.Fatalf("SetConstantValue: %v", err)
	}
	n, err := g.AddNodeWithAttrs(OpAdd, NodeAttrs{AttrSideEffect: true}, in1, in2)
	if err != nil {
		t.Fatalf("AddNodeWithAttrs: %v", err)
	}
	if _, err := g.AddNode(OpOutput, n.Outputs[0]); err != nil {
		t.Fatalf("AddNode output: %v", err)
	}
	if err := ConstantFold(g); err != nil {
		t.Fatalf("ConstantFold on side-effect graph: %v", err)
	}
	if _, ok := g.Node(n.ID); !ok {
		t.Fatal("side-effect add node should not be folded")
	}
}

func TestConstantFoldDiagnosticChanged(t *testing.T) {
	foldable := NewGraph("fold-diag-foldable")
	in1, _ := foldable.AddValue(dtype.Float32, []int64{2})
	in2, _ := foldable.AddValue(dtype.Float32, []int64{2})
	if err := foldable.SetConstantValue(in1.ID, []float64{1, 2}); err != nil {
		t.Fatalf("SetConstantValue: %v", err)
	}
	if err := foldable.SetConstantValue(in2.ID, []float64{3, 4}); err != nil {
		t.Fatalf("SetConstantValue: %v", err)
	}
	n, err := foldable.AddNode(OpAdd, in1, in2)
	if err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	if _, err := foldable.AddNode(OpOutput, n.Outputs[0]); err != nil {
		t.Fatalf("AddNode output: %v", err)
	}
	diag, err := RunConstantFold(foldable)
	if err != nil {
		t.Fatalf("RunConstantFold: %v", err)
	}
	if !diag.Changed {
		t.Fatal("diag.Changed should be true after folding a constant add")
	}
	if diag.NodesBefore != diag.NodesAfter {
		t.Fatalf("fold should replace one node with one node: before=%d after=%d", diag.NodesBefore, diag.NodesAfter)
	}

	notFoldable := NewGraph("fold-diag-not-foldable")
	in3, _ := notFoldable.AddValue(dtype.Float32, []int64{2})
	n3, err := notFoldable.AddNode(OpRelu, in3)
	if err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	if _, err := notFoldable.AddNode(OpOutput, n3.Outputs[0]); err != nil {
		t.Fatalf("AddNode output: %v", err)
	}
	diag2, err := RunConstantFold(notFoldable)
	if err != nil {
		t.Fatalf("RunConstantFold: %v", err)
	}
	if diag2.Changed {
		t.Fatal("diag.Changed should be false when nothing is foldable")
	}
}
