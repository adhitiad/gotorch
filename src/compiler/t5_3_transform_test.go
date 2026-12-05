package compiler

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

func TestLayoutPropagationPreservesSideEffectOrder(t *testing.T) {
	g := NewGraph("layout-side-effect-order")
	inA, _ := g.AddValue(dtype.Float32, []int64{2})
	inB, _ := g.AddValue(dtype.Float32, []int64{2})

	u1, err := g.AddNode(OpAdd, inA, inB)
	if err != nil {
		t.Fatalf("AddNode u1: %v", err)
	}
	p1, err := g.AddNode(OpMul, inA, inB)
	if err != nil {
		t.Fatalf("AddNode p1: %v", err)
	}
	se1, err := g.AddNode(OpRelu, p1.Outputs[0])
	if err != nil {
		t.Fatalf("AddNode se1: %v", err)
	}
	se1.Attrs[AttrSideEffect] = true
	u2, err := g.AddNode(OpAdd, u1.Outputs[0], inA)
	if err != nil {
		t.Fatalf("AddNode u2: %v", err)
	}
	se2, err := g.AddNode(OpRelu, u2.Outputs[0])
	if err != nil {
		t.Fatalf("AddNode se2: %v", err)
	}
	se2.Attrs[AttrSideEffect] = true
	if _, err := g.AddNode(OpOutput, se2.Outputs[0]); err != nil {
		t.Fatalf("AddNode output: %v", err)
	}

	if _, err := RunLayoutPropagation(g); err != nil {
		t.Fatalf("RunLayoutPropagation: %v", err)
	}
	if err := g.ValidateWithArity(); err != nil {
		t.Fatalf("graph invalid after layout: %v", err)
	}
	posSE1, posSE2 := -1, -1
	for i, n := range g.Nodes() {
		switch n.ID {
		case se1.ID:
			posSE1 = i
		case se2.ID:
			posSE2 = i
		}
	}
	if posSE1 < 0 || posSE2 < 0 {
		t.Fatalf("side-effect nodes missing after layout: se1=%d se2=%d", posSE1, posSE2)
	}
	if posSE1 > posSE2 {
		t.Fatalf("side-effect relative order changed: se1 at %d after se2 at %d", posSE1, posSE2)
	}
}

func TestCSECanonicalizesReluChain(t *testing.T) {
	g := NewGraph("cse-relu-chain")
	in, _ := g.AddValue(dtype.Float32, []int64{2})
	r1, err := g.AddNode(OpRelu, in)
	if err != nil {
		t.Fatalf("AddNode r1: %v", err)
	}
	r2, err := g.AddNode(OpRelu, r1.Outputs[0])
	if err != nil {
		t.Fatalf("AddNode r2: %v", err)
	}
	out, err := g.AddNode(OpOutput, r2.Outputs[0])
	if err != nil {
		t.Fatalf("AddNode output: %v", err)
	}
	if err := AssignInferredOutputs(g); err != nil {
		t.Fatalf("AssignInferredOutputs: %v", err)
	}

	diag, err := RunCommonSubexpressionElimination(g)
	if err != nil {
		t.Fatalf("RunCommonSubexpressionElimination: %v", err)
	}
	if !diag.Changed {
		t.Fatal("relu chain canonicalization should report a change")
	}
	if got := countNodesByOp(g, OpRelu); got != 1 {
		t.Fatalf("relu nodes after canonicalization = %d, want 1", got)
	}
	outNode, ok := g.Node(out.ID)
	if !ok {
		t.Fatal("output node missing after canonicalization")
	}
	var reluNode *Node
	for _, n := range g.Nodes() {
		if n.Op == OpRelu {
			reluNode = n
		}
	}
	if reluNode == nil || len(outNode.Inputs) != 1 || outNode.Inputs[0].ID != reluNode.Outputs[0].ID {
		t.Fatal("output does not consume the single canonical relu")
	}
}

func TestCSECanonicalizationSkipsSideEffectRelu(t *testing.T) {
	g := NewGraph("cse-relu-side-effect")
	in, _ := g.AddValue(dtype.Float32, []int64{2})
	r1, _ := g.AddNode(OpRelu, in)
	r1.Attrs[AttrSideEffect] = true
	r2, _ := g.AddNode(OpRelu, r1.Outputs[0])
	if _, err := g.AddNode(OpOutput, r2.Outputs[0]); err != nil {
		t.Fatalf("AddNode output: %v", err)
	}
	for _, n := range g.Nodes() {
		for _, out := range n.Outputs {
			out.DType = dtype.Float32
			out.Shape = []int64{2}
		}
	}

	if _, err := RunCommonSubexpressionElimination(g); err != nil {
		t.Fatalf("RunCommonSubexpressionElimination: %v", err)
	}
	if got := countNodesByOp(g, OpRelu); got != 2 {
		t.Fatalf("side-effect relu chain was canonicalized: %d relu nodes, want 2", got)
	}
}

func buildT53ConstantChain(t *testing.T) *Graph {
	t.Helper()
	g := NewGraph("fold-bound-chain")
	in1, _ := g.AddValue(dtype.Float32, []int64{1})
	in2, _ := g.AddValue(dtype.Float32, []int64{1})
	if err := g.SetConstantValue(in1.ID, []float64{1}); err != nil {
		t.Fatalf("SetConstantValue in1: %v", err)
	}
	if err := g.SetConstantValue(in2.ID, []float64{2}); err != nil {
		t.Fatalf("SetConstantValue in2: %v", err)
	}
	n1, err := g.AddNode(OpAdd, in1, in2)
	if err != nil {
		t.Fatalf("AddNode add: %v", err)
	}
	if _, err := g.AddNode(OpMul, n1.Outputs[0], in2); err != nil {
		t.Fatalf("AddNode mul: %v", err)
	}
	return g
}

func TestConstantFoldFixpointBound(t *testing.T) {
	g := buildT53ConstantChain(t)
	folded, err := constantFoldWithLimit(g, 1)
	if !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("constantFoldWithLimit error = %v, want ErrInvalidState", err)
	}
	if folded != 1 {
		t.Fatalf("folded before bound = %d, want 1", folded)
	}

	g2 := buildT53ConstantChain(t)
	folded, err = constantFold(g2)
	if err != nil {
		t.Fatalf("constantFold default bound: %v", err)
	}
	if folded != 2 {
		t.Fatalf("folded with default bound = %d, want 2", folded)
	}
	if _, err := constantFoldWithLimit(g2, 0); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("zero limit error = %v, want ErrInvalidArgument", err)
	}
}

func buildT53TwoPairGraph(t *testing.T) *Graph {
	t.Helper()
	g := NewGraph("fusion-bound-pairs")
	a, _ := g.AddValue(dtype.Float32, []int64{2})
	b, _ := g.AddValue(dtype.Float32, []int64{2})
	c, _ := g.AddValue(dtype.Float32, []int64{2})
	d, _ := g.AddValue(dtype.Float32, []int64{2})
	add1, err := g.AddNode(OpAdd, a, b)
	if err != nil {
		t.Fatalf("AddNode add1: %v", err)
	}
	relu1, err := g.AddNode(OpRelu, add1.Outputs[0])
	if err != nil {
		t.Fatalf("AddNode relu1: %v", err)
	}
	add2, err := g.AddNode(OpAdd, c, d)
	if err != nil {
		t.Fatalf("AddNode add2: %v", err)
	}
	relu2, err := g.AddNode(OpRelu, add2.Outputs[0])
	if err != nil {
		t.Fatalf("AddNode relu2: %v", err)
	}
	mul, err := g.AddNode(OpMul, relu1.Outputs[0], relu2.Outputs[0])
	if err != nil {
		t.Fatalf("AddNode mul: %v", err)
	}
	if _, err := g.AddNode(OpOutput, mul.Outputs[0]); err != nil {
		t.Fatalf("AddNode output: %v", err)
	}
	if err := AssignInferredOutputs(g); err != nil {
		t.Fatalf("AssignInferredOutputs: %v", err)
	}
	return g
}

func TestFusionFixpointBound(t *testing.T) {
	g := buildT53TwoPairGraph(t)
	fused, err := fuseGraphWithLimit(g, 2)
	if !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("fuseGraphWithLimit error = %v, want ErrInvalidState", err)
	}
	if fused != 2 {
		t.Fatalf("fused before bound = %d, want 2", fused)
	}

	g2 := buildT53TwoPairGraph(t)
	fused, err = FuseGraph(g2)
	if err != nil {
		t.Fatalf("FuseGraph default bound: %v", err)
	}
	if fused != 2 {
		t.Fatalf("fused with default bound = %d, want 2", fused)
	}
	if err := g2.ValidateWithArity(); err != nil {
		t.Fatalf("graph invalid after bounded fusion: %v", err)
	}
}

func TestCSEValidationBoundaryRejectsArityBrokenGraph(t *testing.T) {
	g := NewGraph("cse-arity-boundary")
	in1, _ := g.AddValue(dtype.Float32, []int64{2})
	in2, _ := g.AddValue(dtype.Float32, []int64{2})
	n, _ := g.AddNode(OpRelu, in1)
	n.Inputs = append(n.Inputs, in2)
	n.Outputs[0].DType = dtype.Float32
	n.Outputs[0].Shape = []int64{2}
	if _, err := RunCommonSubexpressionElimination(g); err == nil {
		t.Fatal("CSE should reject an arity-broken graph at its validation boundary")
	}
}

func TestLayoutValidationBoundaryRejectsSingleNodeInvalidGraph(t *testing.T) {
	g := NewGraph("layout-boundary")
	in1, _ := g.AddValue(dtype.Float32, []int64{2})
	in2, _ := g.AddValue(dtype.Float32, []int64{2})
	n, _ := g.AddNode(OpRelu, in1)
	n.Inputs = append(n.Inputs, in2)
	n.Outputs[0].DType = dtype.Float32
	n.Outputs[0].Shape = []int64{2}
	diag, err := RunLayoutPropagation(g)
	if err == nil {
		t.Fatal("layout propagation should reject an arity-broken graph at its validation boundary")
	}
	if !diag.Fallback {
		t.Fatalf("diag = %+v, want fallback diagnostic", diag)
	}
}
