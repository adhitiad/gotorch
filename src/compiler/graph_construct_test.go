package compiler

import (
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
)

func TestGraphAddNodeWithAttrs(t *testing.T) {
	g := NewGraph("g")
	in1, err := g.AddValue(dtype.Float32, []int64{2, 3})
	if err != nil {
		t.Fatalf("AddValue: %v", err)
	}
	n, err := g.AddNodeWithAttrs(OpAdd, NodeAttrs{"name": "add1"}, in1, in1)
	if err != nil {
		t.Fatalf("AddNodeWithAttrs: %v", err)
	}
	if n.Op != OpAdd {
		t.Fatalf("op = %v, want Add", n.Op)
	}
	if n.Attrs["name"] != "add1" {
		t.Fatalf("Attrs[name] = %v, want add1", n.Attrs["name"])
	}
	// Original attrs map should not be affected.
	attrs := NodeAttrs{"name": "add1"}
	attrs["extra"] = "x"
	if _, ok := n.Attrs["extra"]; ok {
		t.Fatal("attrs map should be copied defensively")
	}
}

func TestSubGraph(t *testing.T) {
	g := NewGraph("g")
	sg := g.NewSubGraph("sg1")
	if sg.name != "sg1" {
		t.Fatalf("name = %q, want sg1", sg.name)
	}
	v1, _ := g.AddValue(dtype.Float32, []int64{2})
	v2, _ := g.AddValue(dtype.Float32, []int64{2})
	n1, _ := g.AddNode(OpAdd, v1, v2)
	n2, _ := g.AddNode(OpMul, v1, v2)
	sg.AddNode(n1)
	sg.AddNode(n2)
	ids := sg.Nodes()
	if len(ids) != 2 {
		t.Fatalf("Nodes len = %d, want 2", len(ids))
	}
	if ids[0] != n1.ID || ids[1] != n2.ID {
		t.Fatalf("Nodes order = %v, want [%d %d]", ids, n1.ID, n2.ID)
	}
}

func TestValidateWithArity(t *testing.T) {
	g := NewGraph("g")
	v1, _ := g.AddValue(dtype.Float32, []int64{2})
	v2, _ := g.AddValue(dtype.Float32, []int64{2})
	// Add node with wrong arity: Add with 3 inputs.
	_, err := g.AddNode(OpAdd, v1, v2, v1)
	if err == nil {
		t.Fatal("AddNode with 3 inputs should be rejected")
	}
	// Valid add.
	n, err := g.AddNode(OpAdd, v1, v2)
	if err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	if err := g.ValidateWithArity(); err != nil {
		t.Fatalf("ValidateWithArity: %v", err)
	}
	_ = n
}

func TestValidateWithArityRelu(t *testing.T) {
	g := NewGraph("g")
	v1, _ := g.AddValue(dtype.Float32, []int64{2})
	// Relu with 2 inputs should fail.
	if _, err := g.AddNode(OpRelu, v1, v1); err == nil {
		t.Fatal("Relu with 2 inputs should be rejected")
	}
	n, err := g.AddNode(OpRelu, v1)
	if err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	if err := g.ValidateWithArity(); err != nil {
		t.Fatalf("ValidateWithArity: %v", err)
	}
	_ = n
}

func TestValidateWithArityUnknownOp(t *testing.T) {
	g := NewGraph("g")
	v1, _ := g.AddValue(dtype.Float32, []int64{2})
	// Unknown op with any arity should be allowed.
	if _, err := g.AddNode(OpType("custom"), v1, v1, v1); err != nil {
		t.Fatalf("unknown op with 3 inputs should be allowed: %v", err)
	}
	if err := g.ValidateWithArity(); err != nil {
		t.Fatalf("ValidateWithArity: %v", err)
	}
}

func TestInferNodeOutput(t *testing.T) {
	g := NewGraph("g")
	in1, _ := g.AddValue(dtype.Float32, []int64{2, 3})
	in2, _ := g.AddValue(dtype.Float32, []int64{2, 3})
	n, err := g.AddNode(OpAdd, in1, in2)
	if err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	res, err := InferNodeOutput(n)
	if err != nil {
		t.Fatalf("InferNodeOutput: %v", err)
	}
	if res.DType != dtype.Float32 {
		t.Fatalf("DType = %v, want Float32", res.DType)
	}
	if len(res.Shape) != 2 || res.Shape[0] != 2 || res.Shape[1] != 3 {
		t.Fatalf("Shape = %v, want [2 3]", res.Shape)
	}
}

func TestInferNodeOutputMul(t *testing.T) {
	g := NewGraph("g")
	in1, _ := g.AddValue(dtype.Float64, []int64{4})
	in2, _ := g.AddValue(dtype.Float64, []int64{4})
	n, err := g.AddNode(OpMul, in1, in2)
	if err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	res, err := InferNodeOutput(n)
	if err != nil {
		t.Fatalf("InferNodeOutput: %v", err)
	}
	if res.DType != dtype.Float64 {
		t.Fatalf("DType = %v, want Float64", res.DType)
	}
	if len(res.Shape) != 1 || res.Shape[0] != 4 {
		t.Fatalf("Shape = %v, want [4]", res.Shape)
	}
}

func TestInferNodeOutputMatMul(t *testing.T) {
	g := NewGraph("g")
	in1, _ := g.AddValue(dtype.Float32, []int64{2, 3})
	in2, _ := g.AddValue(dtype.Float32, []int64{3, 4})
	n, err := g.AddNode(OpMatMul, in1, in2)
	if err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	res, err := InferNodeOutput(n)
	if err != nil {
		t.Fatalf("InferNodeOutput: %v", err)
	}
	if res.DType != dtype.Float32 {
		t.Fatalf("DType = %v, want Float32", res.DType)
	}
	if len(res.Shape) != 2 || res.Shape[0] != 2 || res.Shape[1] != 4 {
		t.Fatalf("Shape = %v, want [2 4]", res.Shape)
	}
}

func TestInferNodeOutputRelu(t *testing.T) {
	g := NewGraph("g")
	in1, _ := g.AddValue(dtype.Float32, []int64{5})
	n, err := g.AddNode(OpRelu, in1)
	if err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	res, err := InferNodeOutput(n)
	if err != nil {
		t.Fatalf("InferNodeOutput: %v", err)
	}
	if res.DType != dtype.Float32 {
		t.Fatalf("DType = %v, want Float32", res.DType)
	}
	if len(res.Shape) != 1 || res.Shape[0] != 5 {
		t.Fatalf("Shape = %v, want [5]", res.Shape)
	}
}

func TestInferNodeOutputErrors(t *testing.T) {
	g := NewGraph("g")
	// dtype mismatch.
	in1, _ := g.AddValue(dtype.Float32, []int64{2})
	in2, _ := g.AddValue(dtype.Int64, []int64{2})
	n, err := g.AddNode(OpAdd, in1, in2)
	if err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	if _, err := InferNodeOutput(n); err == nil {
		t.Fatal("dtype mismatch should be rejected")
	}
	// shape mismatch.
	in3, _ := g.AddValue(dtype.Float32, []int64{2, 3})
	in4, _ := g.AddValue(dtype.Float32, []int64{2, 4})
	n2, err := g.AddNode(OpAdd, in3, in4)
	if err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	if _, err := InferNodeOutput(n2); err == nil {
		t.Fatal("shape mismatch should be rejected")
	}
	// matmul inner dim mismatch.
	in5, _ := g.AddValue(dtype.Float32, []int64{2, 3})
	in6, _ := g.AddValue(dtype.Float32, []int64{4, 5})
	n3, err := g.AddNode(OpMatMul, in5, in6)
	if err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	if _, err := InferNodeOutput(n3); err == nil {
		t.Fatal("matmul inner dim mismatch should be rejected")
	}
	// unknown output dtype (placeholder without dtype set).
	n4, err := g.AddNode(OpPlaceholder)
	if err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	if _, err := InferNodeOutput(n4); err == nil {
		t.Fatal("placeholder with invalid dtype should be rejected")
	}
}

func TestInferGraph(t *testing.T) {
	g := NewGraph("g")
	in1, _ := g.AddValue(dtype.Float32, []int64{2, 3})
	in2, _ := g.AddValue(dtype.Float32, []int64{2, 3})
	n1, _ := g.AddNode(OpAdd, in1, in2)
	n2, _ := g.AddNode(OpRelu, n1.Outputs[0])
	results, err := InferGraph(g)
	if err != nil {
		t.Fatalf("InferGraph: %v", err)
	}
	if len(results) != 2 {
		t.Fatalf("results len = %d, want 2", len(results))
	}
	res1 := results[n1.Outputs[0].ID]
	if res1.DType != dtype.Float32 {
		t.Fatalf("n1 DType = %v, want Float32", res1.DType)
	}
	res2 := results[n2.Outputs[0].ID]
	if res2.DType != dtype.Float32 {
		t.Fatalf("n2 DType = %v, want Float32", res2.DType)
	}
}

func TestInferGraphNilGraph(t *testing.T) {
	var g *Graph
	if _, err := InferGraph(g); err == nil {
		t.Fatal("nil graph should be rejected")
	}
}

func TestAssignInferredOutputs(t *testing.T) {
	g := NewGraph("g")
	in1, _ := g.AddValue(dtype.Float32, []int64{2, 3})
	in2, _ := g.AddValue(dtype.Float32, []int64{2, 3})
	n, _ := g.AddNode(OpAdd, in1, in2)
	out := n.Outputs[0]
	if out.DType != dtype.Invalid {
		t.Fatalf("output DType = %v, want Invalid before inference", out.DType)
	}
	if err := AssignInferredOutputs(g); err != nil {
		t.Fatalf("AssignInferredOutputs: %v", err)
	}
	if out.DType != dtype.Float32 {
		t.Fatalf("output DType = %v, want Float32 after inference", out.DType)
	}
	if len(out.Shape) != 2 || out.Shape[0] != 2 || out.Shape[1] != 3 {
		t.Fatalf("output Shape = %v, want [2 3]", out.Shape)
	}
}

func TestAssignInferredOutputsNilGraph(t *testing.T) {
	var g *Graph
	if err := AssignInferredOutputs(g); err == nil {
		t.Fatal("nil graph should be rejected")
	}
}

func TestInferGraphErrors(t *testing.T) {
	g := NewGraph("g")
	in1, _ := g.AddValue(dtype.Float32, []int64{2})
	in2, _ := g.AddValue(dtype.Int64, []int64{2})
	if _, err := g.AddNode(OpAdd, in1, in2); err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	if _, err := InferGraph(g); err == nil {
		t.Fatal("dtype mismatch in graph should be rejected")
	}
}
