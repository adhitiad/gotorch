package compiler

import (
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
)

func TestCanFuse(t *testing.T) {
	if !CanFuse(OpAdd, OpRelu) {
		t.Fatal("Add + Relu should be fusible")
	}
	if !CanFuse(OpAdd, OpAdd) {
		t.Fatal("Add + Add should be fusible")
	}
	if !CanFuse(OpMul, OpAdd) {
		t.Fatal("Mul + Add should be fusible")
	}
	if !CanFuse(OpMul, OpMul) {
		t.Fatal("Mul + Mul should be fusible")
	}
	if CanFuse(OpRelu, OpAdd) {
		t.Fatal("Relu + Add should not be fusible")
	}
	if CanFuse(OpPlaceholder, OpAdd) {
		t.Fatal("Placeholder + Add should not be fusible")
	}
	if CanFuse(OpConstant, OpAdd) {
		t.Fatal("Constant + Add should not be fusible")
	}
	if CanFuse(OpOutput, OpAdd) {
		t.Fatal("Output + Add should not be fusible")
	}
}

func TestFusedOpType(t *testing.T) {
	if fusedOpType(OpAdd, OpRelu) != string(FusedAddRelu) {
		t.Fatalf("Add + Relu = %v, want %s", fusedOpType(OpAdd, OpRelu), FusedAddRelu)
	}
	if fusedOpType(OpAdd, OpAdd) != string(FusedAddAdd) {
		t.Fatalf("Add + Add = %v, want %s", fusedOpType(OpAdd, OpAdd), FusedAddAdd)
	}
	if fusedOpType(OpMul, OpAdd) != string(FusedMulAdd) {
		t.Fatalf("Mul + Add = %v, want %s", fusedOpType(OpMul, OpAdd), FusedMulAdd)
	}
	if fusedOpType(OpMul, OpMul) != string(FusedMulMul) {
		t.Fatalf("Mul + Mul = %v, want %s", fusedOpType(OpMul, OpMul), FusedMulMul)
	}
	if fusedOpType(OpRelu, OpAdd) != "" {
		t.Fatalf("Relu + Add = %v, want empty", fusedOpType(OpRelu, OpAdd))
	}
	if fusedOpType(OpPlaceholder, OpAdd) != "" {
		t.Fatalf("Placeholder + Add = %v, want empty", fusedOpType(OpPlaceholder, OpAdd))
	}
}

func TestCanFuseNode(t *testing.T) {
	g := NewGraph("fuse-test")

	v1, _ := g.AddValue(dtype.Float32, []int64{2})
	v2, _ := g.AddValue(dtype.Float32, []int64{2})
	n1, _ := g.AddNode(OpAdd, v1, v2)
	n2, _ := g.AddNode(OpRelu, n1.Outputs[0])

	if !CanFuseNode(g, n1, n2) {
		t.Fatal("Add + Relu should be fusible")
	}

	m1, _ := g.AddValue(dtype.Float32, []int64{2})
	m2, _ := g.AddValue(dtype.Float32, []int64{2})
	nMul, _ := g.AddNode(OpMul, m1, m2)
	nMulAdd, _ := g.AddNode(OpAdd, nMul.Outputs[0], v2)
	if !CanFuseNode(g, nMul, nMulAdd) {
		t.Fatal("Mul + Add should be fusible")
	}

	c1, _ := g.AddValue(dtype.Float32, []int64{2})
	c2, _ := g.AddValue(dtype.Float32, []int64{2})
	nAdd1, _ := g.AddNode(OpAdd, c1, c2)
	nAdd2, _ := g.AddNode(OpAdd, nAdd1.Outputs[0], c2)
	nAdd3, _ := g.AddNode(OpAdd, nAdd1.Outputs[0], c2)
	if CanFuseNode(g, nAdd1, nAdd2) {
		t.Fatal("Add + Add with shared output should not be fusible")
	}
	if CanFuseNode(g, nAdd1, nAdd3) {
		t.Fatal("Add + Add with shared output should not be fusible")
	}

	if CanFuseNode(g, nil, n1) {
		t.Fatal("nil node should not be fusible")
	}
	if CanFuseNode(g, n1, nil) {
		t.Fatal("nil node should not be fusible")
	}
}

func TestFuseNodes(t *testing.T) {
	g := NewGraph("fuse-test")
	in1, _ := g.AddValue(dtype.Float32, []int64{2})
	in2, _ := g.AddValue(dtype.Float32, []int64{2})
	n1, _ := g.AddNode(OpAdd, in1, in2)
	n2, _ := g.AddNode(OpRelu, n1.Outputs[0])

	if err := g.Validate(); err != nil {
		t.Fatalf("Validate before fuse: %v", err)
	}

	fused, err := g.FuseNodes(n1, n2)
	if err != nil {
		t.Fatalf("FuseNodes: %v", err)
	}
	if FusedOpType(fused.Op) != FusedAddRelu {
		t.Fatalf("fused op = %v, want %s", fused.Op, FusedAddRelu)
	}
	if len(fused.Inputs) != 2 {
		t.Fatalf("fused inputs = %d, want 2", len(fused.Inputs))
	}
	if len(fused.Outputs) != 1 {
		t.Fatalf("fused outputs = %d, want 1", len(fused.Outputs))
	}
	if fused.Outputs[0].From != fused {
		t.Fatal("fused output From should point to fused node")
	}

	if _, ok := g.Node(n1.ID); ok {
		t.Fatal("n1 should be removed after fusion")
	}
	if _, ok := g.Node(n2.ID); ok {
		t.Fatal("n2 should be removed after fusion")
	}
	if _, ok := g.Value(n1.Outputs[0].ID); ok {
		t.Fatal("old output value should be removed")
	}

	if g.Len() != 1 {
		t.Fatalf("graph Len = %d, want 1", g.Len())
	}
}

func TestFuseNodesInvalid(t *testing.T) {
	g := NewGraph("fuse-test")
	in1, _ := g.AddValue(dtype.Float32, []int64{2})
	in2, _ := g.AddValue(dtype.Float32, []int64{2})
	n1, _ := g.AddNode(OpAdd, in1, in2)

	nRelu, _ := g.AddNode(OpRelu, in1)
	if _, err := g.FuseNodes(nRelu, n1); err == nil {
		t.Fatal("Relu + Add fusion should be rejected")
	}

	if _, err := g.FuseNodes(nil, n1); err == nil {
		t.Fatal("nil node fusion should be rejected")
	}
	if _, err := g.FuseNodes(n1, nil); err == nil {
		t.Fatal("nil node fusion should be rejected")
	}
}

func TestFuseGraph(t *testing.T) {
	g := NewGraph("fuse-graph")
	in1, _ := g.AddValue(dtype.Float32, []int64{2})
	in2, _ := g.AddValue(dtype.Float32, []int64{2})
	in3, _ := g.AddValue(dtype.Float32, []int64{2})
	n1, _ := g.AddNode(OpAdd, in1, in2)
	n2, _ := g.AddNode(OpAdd, n1.Outputs[0], in3)
	_, _ = g.AddNode(OpRelu, n2.Outputs[0])

	count, err := FuseGraph(g)
	if err != nil {
		t.Fatalf("FuseGraph: %v", err)
	}
	if count < 1 {
		t.Fatal("expected at least 1 fusion")
	}

	if err := g.ValidateWithArity(); err != nil {
		t.Fatalf("Validate after fuse: %v", err)
	}

	if g.Len() > 2 {
		t.Fatalf("node count = %d, want <= 2", g.Len())
	}
}

func TestConstantFoldThenFuse(t *testing.T) {
	g := NewGraph("fold-then-fuse")
	in1, _ := g.AddValue(dtype.Float32, []int64{1})
	in2, _ := g.AddValue(dtype.Float32, []int64{1})
	if err := g.SetConstantValue(in1.ID, []float64{1}); err != nil {
		t.Fatalf("SetConstantValue: %v", err)
	}
	if err := g.SetConstantValue(in2.ID, []float64{2}); err != nil {
		t.Fatalf("SetConstantValue: %v", err)
	}
	nAdd, _ := g.AddNode(OpAdd, in1, in2)
	nOut, _ := g.AddNode(OpOutput, nAdd.Outputs[0])

	if err := ConstantFold(g); err != nil {
		t.Fatalf("ConstantFold: %v", err)
	}
	if _, err := FuseGraph(g); err != nil {
		t.Fatalf("FuseGraph: %v", err)
	}

	if _, ok := g.Node(nOut.ID); !ok {
		t.Fatal("output node should remain")
	}
}

func TestFusionBoundaries(t *testing.T) {
	// Reduction, transpose, and unknown ops should not be fusible.
	boundaryOps := []OpType{
		OpType("sum"), OpType("mean"), OpType("sum_axis"),
		OpType("transpose"), OpType("reshape"),
	}
	for _, op := range boundaryOps {
		if CanFuse(OpAdd, op) {
			t.Fatalf("Add + %v should not be fusible (fusion boundary)", op)
		}
		if CanFuse(op, OpRelu) {
			t.Fatalf("%v + Relu should not be fusible (fusion boundary)", op)
		}
		if FusionKindOf(op) == FusionKindElementwise || FusionKindOf(op) == FusionKindActivation {
			t.Fatalf("%v should not be elementwise/activation fusion kind", op)
		}
	}
	// Elementwise and activation are not boundaries.
	if IsFusionBoundary(OpAdd) {
		t.Fatal("Add should not be a fusion boundary")
	}
	if IsFusionBoundary(OpMul) {
		t.Fatal("Mul should not be a fusion boundary")
	}
	if IsFusionBoundary(OpRelu) {
		t.Fatal("Relu should not be a fusion boundary")
	}
	if IsFusionBoundary(OpMatMul) {
		t.Fatal("MatMul should not be a fusion boundary")
	}
}

func TestMatMulReluFusion(t *testing.T) {
	if !CanFuse(OpMatMul, OpRelu) {
		t.Fatal("MatMul + Relu should be fusible")
	}
	if fusedOpType(OpMatMul, OpRelu) != string(FusedMatMulRelu) {
		t.Fatalf("MatMul + Relu = %v, want %s", fusedOpType(OpMatMul, OpRelu), FusedMatMulRelu)
	}
}

func TestFusionElementwiseChain(t *testing.T) {
	// Add + Mul should be fusible (elementwise chain).
	if !CanFuse(OpAdd, OpMul) {
		t.Fatal("Add + Mul should be fusible (elementwise chain)")
	}
	if fusedOpType(OpAdd, OpMul) == "" {
		t.Fatal("Add + Mul should have a fused op type")
	}
}

func TestFusionPreservesSideEffect(t *testing.T) {
	g := NewGraph("fuse-side-effect")
	in1, _ := g.AddValue(dtype.Float32, []int64{2})
	in2, _ := g.AddValue(dtype.Float32, []int64{2})
	n1, _ := g.AddNode(OpAdd, in1, in2)
	n2, _ := g.AddNode(OpRelu, n1.Outputs[0])
	n1.Attrs[AttrSideEffect] = true

	if CanFuseNode(g, n1, n2) {
		t.Fatal("side-effect node should not be fusible")
	}
}
