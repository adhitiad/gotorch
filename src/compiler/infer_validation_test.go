package compiler

import (
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
)

// TestInferGraphDoesNotMutateGraph memastikan InferGraph adalah operasi murni:
// hasil inferensi baru diterapkan oleh AssignInferredOutputs.
func TestInferGraphDoesNotMutateGraph(t *testing.T) {
	g := NewGraph("pure-inference")
	a, err := g.AddValue(dtype.Float32, []int64{2, 2})
	if err != nil {
		t.Fatalf("AddValue a: %v", err)
	}
	b, err := g.AddValue(dtype.Float32, []int64{2, 2})
	if err != nil {
		t.Fatalf("AddValue b: %v", err)
	}
	n, err := g.AddNode(OpAdd, a, b)
	if err != nil {
		t.Fatalf("AddNode: %v", err)
	}

	results, err := InferGraph(g)
	if err != nil {
		t.Fatalf("InferGraph: %v", err)
	}
	if results[n.Outputs[0].ID] == nil {
		t.Fatal("InferGraph did not return a result for the node output")
	}
	if n.Outputs[0].DType != dtype.Invalid || n.Outputs[0].Shape != nil {
		t.Fatalf("InferGraph mutated output metadata: dtype=%v shape=%v", n.Outputs[0].DType, n.Outputs[0].Shape)
	}

	if err := AssignInferredOutputs(g); err != nil {
		t.Fatalf("AssignInferredOutputs: %v", err)
	}
	if n.Outputs[0].DType != dtype.Float32 {
		t.Fatalf("committed dtype = %v, want Float32", n.Outputs[0].DType)
	}
	if len(n.Outputs[0].Shape) != 2 || n.Outputs[0].Shape[0] != 2 || n.Outputs[0].Shape[1] != 2 {
		t.Fatalf("committed shape = %v, want [2 2]", n.Outputs[0].Shape)
	}
}

// TestAssignInferredOutputsAtomicOnFailure memastikan kegagalan inferensi pada
// node kedua tidak meninggalkan metadata parsial dari node pertama.
func TestAssignInferredOutputsAtomicOnFailure(t *testing.T) {
	g := NewGraph("atomic-inference")
	a, err := g.AddValue(dtype.Float32, []int64{2})
	if err != nil {
		t.Fatalf("AddValue a: %v", err)
	}
	b, err := g.AddValue(dtype.Float32, []int64{2})
	if err != nil {
		t.Fatalf("AddValue b: %v", err)
	}
	good, err := g.AddNode(OpAdd, a, b)
	if err != nil {
		t.Fatalf("AddNode good: %v", err)
	}
	// Nil shape passes arity validation but fails shape inference, so the
	// failure happens after the first node has already been inferred.
	unknown := g.addValueUnchecked(dtype.Float32, nil)
	bad, err := g.AddNode(OpRelu, unknown)
	if err != nil {
		t.Fatalf("AddNode bad: %v", err)
	}

	if err := AssignInferredOutputs(g); err == nil {
		t.Fatal("expected inference failure for unknown input shape")
	}
	for _, n := range []*Node{good, bad} {
		if n.Outputs[0].DType != dtype.Invalid || n.Outputs[0].Shape != nil {
			t.Fatalf("node %d output mutated after failed inference: dtype=%v shape=%v", n.ID, n.Outputs[0].DType, n.Outputs[0].Shape)
		}
	}
}

func TestInferNodeOutputRejectsUnknownShape(t *testing.T) {
	g := NewGraph("unknown-shape")
	in := g.addValueUnchecked(dtype.Float32, nil)
	n, err := g.AddNode(OpRelu, in)
	if err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	if _, err := InferNodeOutput(n); err == nil {
		t.Fatal("relu with unknown input shape should be rejected")
	}
}

func TestInferMatMulBatched(t *testing.T) {
	g := NewGraph("matmul-rank")
	a, err := g.AddValue(dtype.Float32, []int64{2, 2, 2})
	if err != nil {
		t.Fatalf("AddValue a: %v", err)
	}
	b, err := g.AddValue(dtype.Float32, []int64{2, 2, 2})
	if err != nil {
		t.Fatalf("AddValue b: %v", err)
	}
	n, err := g.AddNode(OpMatMul, a, b)
	if err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	res, err := InferNodeOutput(n)
	if err != nil {
		t.Fatalf("InferNodeOutput batched: %v", err)
	}
	if !equalInt64s(res.Shape, []int64{2, 2, 2}) {
		t.Fatalf("batched matmul shape = %v, want [2 2 2]", res.Shape)
	}
	// Rank-1 inputs remain rejected.
	r1, _ := g.AddValue(dtype.Float32, []int64{2})
	n1, err := g.AddNode(OpMatMul, r1, b)
	if err != nil {
		t.Fatalf("AddNode rank1: %v", err)
	}
	if _, err := InferNodeOutput(n1); err == nil {
		t.Fatal("rank-1 matmul should be rejected")
	}
}

func TestValidateMatMulBatched(t *testing.T) {
	g := NewGraph("matmul-rank-validate")
	a, err := g.AddValue(dtype.Float32, []int64{2, 2, 2})
	if err != nil {
		t.Fatalf("AddValue a: %v", err)
	}
	b, err := g.AddValue(dtype.Float32, []int64{2, 2, 2})
	if err != nil {
		t.Fatalf("AddValue b: %v", err)
	}
	n, err := g.AddNode(OpMatMul, a, b)
	if err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	n.Outputs[0].DType = dtype.Float32
	n.Outputs[0].Shape = []int64{2, 2}
	if err := g.ValidateWithArity(); err == nil {
		t.Fatal("rank-2 output for batched matmul should be rejected by validation")
	}
	n.Outputs[0].Shape = []int64{2, 2, 2}
	if err := g.ValidateWithArity(); err != nil {
		t.Fatalf("batched matmul with correct output should validate: %v", err)
	}
}

func TestFusedMatMulReluUsesMatMulInference(t *testing.T) {
	g := NewGraph("fused-matmul-relu")
	a, err := g.AddValue(dtype.Float32, []int64{2, 3})
	if err != nil {
		t.Fatalf("AddValue a: %v", err)
	}
	b, err := g.AddValue(dtype.Float32, []int64{3, 4})
	if err != nil {
		t.Fatalf("AddValue b: %v", err)
	}
	n, err := g.AddNode(OpType(FusedMatMulRelu), a, b)
	if err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	res, err := InferNodeOutput(n)
	if err != nil {
		t.Fatalf("InferNodeOutput: %v", err)
	}
	if res.DType != dtype.Float32 {
		t.Fatalf("dtype = %v, want Float32", res.DType)
	}
	if len(res.Shape) != 2 || res.Shape[0] != 2 || res.Shape[1] != 4 {
		t.Fatalf("shape = %v, want [2 4]", res.Shape)
	}
}

func TestFusedMatMulReluRejectsInnerDimensionMismatch(t *testing.T) {
	g := NewGraph("fused-matmul-bad")
	a, err := g.AddValue(dtype.Float32, []int64{2, 3})
	if err != nil {
		t.Fatalf("AddValue a: %v", err)
	}
	b, err := g.AddValue(dtype.Float32, []int64{4, 5})
	if err != nil {
		t.Fatalf("AddValue b: %v", err)
	}
	n, err := g.AddNode(OpType(FusedMatMulRelu), a, b)
	if err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	if _, err := InferNodeOutput(n); err == nil {
		t.Fatal("fused matmul+relu inner dimension mismatch should be rejected")
	}
}

func TestFusedElementwiseChainRejectsShapeMismatch(t *testing.T) {
	g := NewGraph("fused-chain-shape")
	a, err := g.AddValue(dtype.Float32, []int64{2})
	if err != nil {
		t.Fatalf("AddValue a: %v", err)
	}
	b, err := g.AddValue(dtype.Float32, []int64{2})
	if err != nil {
		t.Fatalf("AddValue b: %v", err)
	}
	c, err := g.AddValue(dtype.Float32, []int64{3})
	if err != nil {
		t.Fatalf("AddValue c: %v", err)
	}
	n, err := g.AddNode(OpType(FusedAddAdd), a, b, c)
	if err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	if _, err := InferNodeOutput(n); err == nil {
		t.Fatal("fused add+add shape mismatch should be rejected")
	}
}

func TestFusedElementwiseChainRejectsDTypeMismatch(t *testing.T) {
	g := NewGraph("fused-chain-dtype")
	a, err := g.AddValue(dtype.Float32, []int64{2})
	if err != nil {
		t.Fatalf("AddValue a: %v", err)
	}
	b, err := g.AddValue(dtype.Float32, []int64{2})
	if err != nil {
		t.Fatalf("AddValue b: %v", err)
	}
	c, err := g.AddValue(dtype.Float64, []int64{2})
	if err != nil {
		t.Fatalf("AddValue c: %v", err)
	}
	n, err := g.AddNode(OpType(FusedAddAdd), a, b, c)
	if err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	if _, err := InferNodeOutput(n); err == nil {
		t.Fatal("fused add+add dtype mismatch should be rejected")
	}
}

func TestValidateWithArityRejectsFusedChainShapeMismatch(t *testing.T) {
	g := NewGraph("fused-chain-validate")
	a, err := g.AddValue(dtype.Float32, []int64{2})
	if err != nil {
		t.Fatalf("AddValue a: %v", err)
	}
	b, err := g.AddValue(dtype.Float32, []int64{2})
	if err != nil {
		t.Fatalf("AddValue b: %v", err)
	}
	c, err := g.AddValue(dtype.Float32, []int64{3})
	if err != nil {
		t.Fatalf("AddValue c: %v", err)
	}
	n, err := g.AddNode(OpType(FusedAddAdd), a, b, c)
	if err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	n.Outputs[0].DType = dtype.Float32
	n.Outputs[0].Shape = []int64{2}
	if err := g.ValidateWithArity(); err == nil {
		t.Fatal("fused add+add shape mismatch should fail arity/contract validation")
	}
}

func TestValidateSemanticsRejectsIncompleteMetadata(t *testing.T) {
	g := NewGraph("incomplete")
	a, err := g.AddValue(dtype.Float32, []int64{2})
	if err != nil {
		t.Fatalf("AddValue a: %v", err)
	}
	b, err := g.AddValue(dtype.Float32, []int64{2})
	if err != nil {
		t.Fatalf("AddValue b: %v", err)
	}
	if _, err := g.AddNode(OpAdd, a, b); err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	if err := g.ValidateSemantics(); err == nil {
		t.Fatal("semantic validation should reject unknown output metadata")
	}
}
