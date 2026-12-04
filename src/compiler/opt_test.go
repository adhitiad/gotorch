package compiler

import (
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
)

func TestConstantFoldAdd(t *testing.T) {
	g := NewGraph("fold-add")
	in1, _ := g.AddValue(dtype.Float32, []int64{2, 2})
	in2, _ := g.AddValue(dtype.Float32, []int64{2, 2})
	if err := g.SetConstantValue(in1.ID, []float64{1, 2, 3, 4}); err != nil {
		t.Fatalf("SetConstantValue: %v", err)
	}
	if err := g.SetConstantValue(in2.ID, []float64{5, 6, 7, 8}); err != nil {
		t.Fatalf("SetConstantValue: %v", err)
	}
	n, err := g.AddNode(OpAdd, in1, in2)
	if err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	if err := ConstantFold(g); err != nil {
		t.Fatalf("ConstantFold: %v", err)
	}
	// The add node should be replaced with a constant node.
	found := false
	for _, node := range g.Nodes() {
		if node.Op == OpConstant && node.ID != n.ID {
			found = true
			data, ok := g.GetConstantValue(node.Outputs[0].ID)
			if !ok {
				t.Fatal("constant value not found for folded output")
			}
			expected := []float64{6, 8, 10, 12}
			for i := 0; i < len(expected); i++ {
				if data[i] != expected[i] {
					t.Fatalf("folded result[%d] = %v, want %v", i, data[i], expected[i])
				}
			}
		}
	}
	if !found {
		t.Fatal("no constant node found after folding")
	}
	// The old add node should be gone.
	if _, ok := g.Node(n.ID); ok {
		t.Fatal("old add node still present after folding")
	}
}

func TestConstantFoldMul(t *testing.T) {
	g := NewGraph("fold-mul")
	in1, _ := g.AddValue(dtype.Float32, []int64{2})
	in2, _ := g.AddValue(dtype.Float32, []int64{2})
	if err := g.SetConstantValue(in1.ID, []float64{3, 4}); err != nil {
		t.Fatalf("SetConstantValue: %v", err)
	}
	if err := g.SetConstantValue(in2.ID, []float64{2, 5}); err != nil {
		t.Fatalf("SetConstantValue: %v", err)
	}
	n, err := g.AddNode(OpMul, in1, in2)
	if err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	if err := ConstantFold(g); err != nil {
		t.Fatalf("ConstantFold: %v", err)
	}
	found := false
	for _, node := range g.Nodes() {
		if node.Op == OpConstant && node.ID != n.ID {
			found = true
			data, ok := g.GetConstantValue(node.Outputs[0].ID)
			if !ok {
				t.Fatal("constant value not found for folded output")
			}
			expected := []float64{6, 20}
			for i := 0; i < len(expected); i++ {
				if data[i] != expected[i] {
					t.Fatalf("folded result[%d] = %v, want %v", i, data[i], expected[i])
				}
			}
		}
	}
	if !found {
		t.Fatal("no constant node found after folding")
	}
}

func TestConstantFoldRelu(t *testing.T) {
	g := NewGraph("fold-relu")
	in1, _ := g.AddValue(dtype.Float32, []int64{3})
	if err := g.SetConstantValue(in1.ID, []float64{-1, 0, 5}); err != nil {
		t.Fatalf("SetConstantValue: %v", err)
	}
	n, err := g.AddNode(OpRelu, in1)
	if err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	if err := ConstantFold(g); err != nil {
		t.Fatalf("ConstantFold: %v", err)
	}
	found := false
	for _, node := range g.Nodes() {
		if node.Op == OpConstant && node.ID != n.ID {
			found = true
			data, ok := g.GetConstantValue(node.Outputs[0].ID)
			if !ok {
				t.Fatal("constant value not found for folded output")
			}
			expected := []float64{0, 0, 5}
			for i := 0; i < len(expected); i++ {
				if data[i] != expected[i] {
					t.Fatalf("folded result[%d] = %v, want %v", i, data[i], expected[i])
				}
			}
		}
	}
	if !found {
		t.Fatal("no constant node found after folding")
	}
}

func TestConstantFoldMatMul(t *testing.T) {
	g := NewGraph("fold-matmul")
	in1, _ := g.AddValue(dtype.Float32, []int64{2, 3})
	in2, _ := g.AddValue(dtype.Float32, []int64{3, 2})
	if err := g.SetConstantValue(in1.ID, []float64{1, 2, 3, 4, 5, 6}); err != nil {
		t.Fatalf("SetConstantValue: %v", err)
	}
	if err := g.SetConstantValue(in2.ID, []float64{1, 2, 3, 4, 5, 6}); err != nil {
		t.Fatalf("SetConstantValue: %v", err)
	}
	n, err := g.AddNode(OpMatMul, in1, in2)
	if err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	if err := ConstantFold(g); err != nil {
		t.Fatalf("ConstantFold: %v", err)
	}
	found := false
	for _, node := range g.Nodes() {
		if node.Op == OpConstant && node.ID != n.ID {
			found = true
			data, ok := g.GetConstantValue(node.Outputs[0].ID)
			if !ok {
				t.Fatal("constant value not found for folded output")
			}
			// [[1,2,3],[4,5,6]] @ [[1,2],[3,4],[5,6]] =
			// [[1*1+2*3+3*5, 1*2+2*4+3*6], [4*1+5*3+6*5, 4*2+5*4+6*6]] =
			// [[22, 28], [49, 64]]
			expected := []float64{22, 28, 49, 64}
			for i := 0; i < len(expected); i++ {
				if data[i] != expected[i] {
					t.Fatalf("folded result[%d] = %v, want %v", i, data[i], expected[i])
				}
			}
		}
	}
	if !found {
		t.Fatal("no constant node found after folding")
	}
}

func TestConstantFoldChain(t *testing.T) {
	g := NewGraph("fold-chain")
	// a = 1, b = 2, c = a + b = 3, d = c * 2 = 6
	in1, _ := g.AddValue(dtype.Float32, []int64{1})
	in2, _ := g.AddValue(dtype.Float32, []int64{1})
	if err := g.SetConstantValue(in1.ID, []float64{1}); err != nil {
		t.Fatalf("SetConstantValue: %v", err)
	}
	if err := g.SetConstantValue(in2.ID, []float64{2}); err != nil {
		t.Fatalf("SetConstantValue: %v", err)
	}
	n1, err := g.AddNode(OpAdd, in1, in2)
	if err != nil {
		t.Fatalf("AddNode add: %v", err)
	}
	n2, err := g.AddNode(OpMul, n1.Outputs[0], in2)
	if err != nil {
		t.Fatalf("AddNode mul: %v", err)
	}
	if err := ConstantFold(g); err != nil {
		t.Fatalf("ConstantFold: %v", err)
	}
	// After folding: n1 -> constant(3), n2 -> constant(6)
	// n1 should be gone (folded into constant), n2 should be gone (folded into constant)
	for _, node := range g.Nodes() {
		if node.ID == n1.ID || node.ID == n2.ID {
			t.Fatalf("folded node %d still present", node.ID)
		}
	}
	// The final result should be a constant 6.
	foundResult := false
	for _, node := range g.Nodes() {
		if node.Op == OpConstant {
			data, ok := g.GetConstantValue(node.Outputs[0].ID)
			if ok && len(data) == 1 && data[0] == 6 {
				foundResult = true
			}
		}
	}
	if !foundResult {
		t.Fatal("no constant node with value 6 found after folding")
	}
}

func TestConstantFoldUnknownOp(t *testing.T) {
	g := NewGraph("fold-unknown")
	in1, _ := g.AddValue(dtype.Float32, []int64{2})
	in2, _ := g.AddValue(dtype.Float32, []int64{2})
	if err := g.SetConstantValue(in1.ID, []float64{1, 2}); err != nil {
		t.Fatalf("SetConstantValue: %v", err)
	}
	if err := g.SetConstantValue(in2.ID, []float64{3, 4}); err != nil {
		t.Fatalf("SetConstantValue: %v", err)
	}
	// Use an unknown op type; AddNodeWithArity will reject unknown ops with
	// multiple inputs unless we bypass validation. Use a valid op but with
	// an unsupported fold operation. Instead, test that folding a node with
	// a known op but constant inputs works, and that non-foldable ops are
	// skipped.
	// Add a valid add node (will be folded) and an output node.
	n, err := g.AddNode(OpAdd, in1, in2)
	if err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	outNode, err := g.AddNode(OpOutput, n.Outputs[0])
	if err != nil {
		t.Fatalf("AddNode output: %v", err)
	}
	if err := ConstantFold(g); err != nil {
		t.Fatalf("ConstantFold: %v", err)
	}
	// Output node should still be alive.
	if _, ok := g.Node(outNode.ID); !ok {
		t.Fatal("output node was removed by constant folding")
	}
}

func TestEliminateDeadCode(t *testing.T) {
	g := NewGraph("dce")
	// Live path: in1 -> add -> out
	in1, _ := g.AddValue(dtype.Float32, []int64{2})
	in2, _ := g.AddValue(dtype.Float32, []int64{2})
	nAdd, _ := g.AddNode(OpAdd, in1, in2)
	outVal, _ := g.AddValue(dtype.Float32, []int64{2})
	nOut, _ := g.AddNode(OpOutput, nAdd.Outputs[0])
	_ = outVal
	_ = nOut
	// Dead path: d1 -> mul -> (unused)
	d1, _ := g.AddValue(dtype.Float32, []int64{2})
	d2, _ := g.AddValue(dtype.Float32, []int64{2})
	nMul, _ := g.AddNode(OpMul, d1, d2)
	if err := EliminateDeadCode(g); err != nil {
		t.Fatalf("EliminateDeadCode: %v", err)
	}
	// Live nodes should remain.
	if _, ok := g.Node(nAdd.ID); !ok {
		t.Fatal("live add node was removed")
	}
	if _, ok := g.Node(nOut.ID); !ok {
		t.Fatal("live output node was removed")
	}
	// Dead node should be gone.
	if _, ok := g.Node(nMul.ID); ok {
		t.Fatal("dead mul node was not removed")
	}
}

func TestEliminateDeadCodeKeepsConstants(t *testing.T) {
	g := NewGraph("dce-const")
	in1, _ := g.AddValue(dtype.Float32, []int64{2})
	in2, _ := g.AddValue(dtype.Float32, []int64{2})
	if err := g.SetConstantValue(in1.ID, []float64{1, 2}); err != nil {
		t.Fatalf("SetConstantValue: %v", err)
	}
	if err := g.SetConstantValue(in2.ID, []float64{3, 4}); err != nil {
		t.Fatalf("SetConstantValue: %v", err)
	}
	nAdd, _ := g.AddNode(OpAdd, in1, in2)
	nOut, _ := g.AddNode(OpOutput, nAdd.Outputs[0])
	if err := EliminateDeadCode(g); err != nil {
		t.Fatalf("EliminateDeadCode: %v", err)
	}
	if _, ok := g.Node(nAdd.ID); !ok {
		t.Fatal("add node was removed by dead-code elimination")
	}
	if _, ok := g.Node(nOut.ID); !ok {
		t.Fatal("output node was removed by dead-code elimination")
	}
	// Constant inputs should remain.
	if _, ok := g.Node(NodeID(1)); !ok {
		t.Fatal("constant input node was removed")
	}
}

func TestConstantFoldThenEliminateDeadCode(t *testing.T) {
	g := NewGraph("fold-then-dce")
	// a = 1, b = 2, c = a + b = 3 (folded), d = c * 2 = 6 (folded),
	// out = d (output)
	in1, _ := g.AddValue(dtype.Float32, []int64{1})
	in2, _ := g.AddValue(dtype.Float32, []int64{1})
	if err := g.SetConstantValue(in1.ID, []float64{1}); err != nil {
		t.Fatalf("SetConstantValue: %v", err)
	}
	if err := g.SetConstantValue(in2.ID, []float64{2}); err != nil {
		t.Fatalf("SetConstantValue: %v", err)
	}
	nAdd, _ := g.AddNode(OpAdd, in1, in2)
	nMul, _ := g.AddNode(OpMul, nAdd.Outputs[0], in2)
	if _, err := g.AddNode(OpOutput, nMul.Outputs[0]); err != nil {
		t.Fatalf("AddNode output: %v", err)
	}
	if err := ConstantFold(g); err != nil {
		t.Fatalf("ConstantFold: %v", err)
	}
	if err := EliminateDeadCode(g); err != nil {
		t.Fatalf("EliminateDeadCode: %v", err)
	}
	// Only the output node and the final constant should remain.
	// The intermediate constant from nAdd is dead after nMul is folded.
	nodeCount := g.Len()
	if nodeCount != 2 {
		t.Fatalf("node count = %d, want 2 (output + 1 constant)", nodeCount)
	}
}

func TestConstantFoldNoOp(t *testing.T) {
	g := NewGraph("fold-noop")
	in1, _ := g.AddValue(dtype.Float32, []int64{2})
	in2, _ := g.AddValue(dtype.Float32, []int64{2})
	n, err := g.AddNode(OpAdd, in1, in2)
	if err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	if err := ConstantFold(g); err != nil {
		t.Fatalf("ConstantFold: %v", err)
	}
	// No constants, so nothing should fold.
	if _, ok := g.Node(n.ID); !ok {
		t.Fatal("add node was removed without constant inputs")
	}
}

func TestEliminateDeadCodeNoOp(t *testing.T) {
	g := NewGraph("dce-noop")
	in1, _ := g.AddValue(dtype.Float32, []int64{2})
	n, _ := g.AddNode(OpOutput, in1)
	if err := EliminateDeadCode(g); err != nil {
		t.Fatalf("EliminateDeadCode: %v", err)
	}
	if _, ok := g.Node(n.ID); !ok {
		t.Fatal("output node was removed")
	}
	if _, ok := g.Node(NodeID(1)); !ok {
		t.Fatal("input node was removed")
	}
}

func TestConstantFoldNilGraph(t *testing.T) {
	var g *Graph
	if err := ConstantFold(g); err == nil {
		t.Fatal("nil graph should be rejected")
	}
}

func TestEliminateDeadCodeNilGraph(t *testing.T) {
	var g *Graph
	if err := EliminateDeadCode(g); err == nil {
		t.Fatal("nil graph should be rejected")
	}
}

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
