package compiler

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

func TestGraphNewAndName(t *testing.T) {
	g := NewGraph("test-graph")
	if g.Name() != "test-graph" {
		t.Fatalf("Name = %q, want test-graph", g.Name())
	}
	if g.Len() != 0 {
		t.Fatalf("Len = %d, want 0", g.Len())
	}
	if g.ValueLen() != 0 {
		t.Fatalf("ValueLen = %d, want 0", g.ValueLen())
	}
}

func TestGraphAddValue(t *testing.T) {
	g := NewGraph("g")
	v, err := g.AddValue(dtype.Float32, []int64{2, 3})
	if err != nil {
		t.Fatalf("AddValue: %v", err)
	}
	if v.ID != 1 {
		t.Fatalf("ID = %d, want 1", v.ID)
	}
	if v.DType != dtype.Float32 {
		t.Fatalf("DType = %v, want Float32", v.DType)
	}
	if len(v.Shape) != 2 || v.Shape[0] != 2 || v.Shape[1] != 3 {
		t.Fatalf("Shape = %v, want [2 3]", v.Shape)
	}
	if v.From != nil {
		t.Fatal("From should be nil for unproduced value")
	}
	if g.ValueLen() != 1 {
		t.Fatalf("ValueLen = %d, want 1", g.ValueLen())
	}

	// Second value gets ID 2.
	v2, err := g.AddValue(dtype.Int64, []int64{5})
	if err != nil {
		t.Fatalf("AddValue: %v", err)
	}
	if v2.ID != 2 {
		t.Fatalf("ID = %d, want 2", v2.ID)
	}
}

func TestGraphAddValueInvalid(t *testing.T) {
	g := NewGraph("g")
	if _, err := g.AddValue(dtype.Invalid, []int64{2}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("invalid dtype accepted: %v", err)
	}
	if _, err := g.AddValue(dtype.Float32, nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil shape accepted: %v", err)
	}
	if _, err := g.AddValue(dtype.Float32, []int64{-1}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("negative dimension accepted: %v", err)
	}
}

func TestGraphAddNode(t *testing.T) {
	g := NewGraph("g")
	in1, err := g.AddValue(dtype.Float32, []int64{2})
	if err != nil {
		t.Fatalf("AddValue: %v", err)
	}
	in2, err := g.AddValue(dtype.Float32, []int64{2})
	if err != nil {
		t.Fatalf("AddValue: %v", err)
	}
	n, err := g.AddNode(OpAdd, in1, in2)
	if err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	if n.ID != 1 {
		t.Fatalf("node ID = %d, want 1", n.ID)
	}
	if n.Op != OpAdd {
		t.Fatalf("op = %v, want Add", n.Op)
	}
	if len(n.Inputs) != 2 || n.Inputs[0] != in1 || n.Inputs[1] != in2 {
		t.Fatal("inputs not stored correctly")
	}
	if len(n.Outputs) != 1 {
		t.Fatalf("outputs = %d, want 1", len(n.Outputs))
	}
	if n.Outputs[0].From != n {
		t.Fatal("output From should point to node")
	}
	if g.Len() != 1 {
		t.Fatalf("Len = %d, want 1", g.Len())
	}
	if g.ValueLen() != 3 {
		t.Fatalf("ValueLen = %d, want 3 (2 inputs + 1 output)", g.ValueLen())
	}
}

func TestGraphAddNodeValidation(t *testing.T) {
	g := NewGraph("g")
	if _, err := g.AddNode(""); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("empty op accepted: %v", err)
	}
	if _, err := g.AddNode(OpAdd, nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil input accepted: %v", err)
	}

	in1, _ := g.AddValue(dtype.Float32, []int64{2})
	if _, err := g.AddNode(OpAdd, in1, in1); err != nil {
		t.Fatalf("duplicate input should be allowed: %v", err)
	}
}

func TestGraphNodeAndValueLookup(t *testing.T) {
	g := NewGraph("g")
	in1, _ := g.AddValue(dtype.Float32, []int64{2})
	in2, _ := g.AddValue(dtype.Float32, []int64{2})
	n, err := g.AddNode(OpAdd, in1, in2)
	if err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	out := n.Outputs[0]

	found, ok := g.Node(n.ID)
	if !ok || found.ID != n.ID {
		t.Fatal("Node lookup failed")
	}
	found, ok = g.Node(NodeID(999))
	if ok || found != nil {
		t.Fatal("nonexistent node lookup should return false")
	}

	foundVal, ok := g.Value(out.ID)
	if !ok || foundVal.ID != out.ID {
		t.Fatal("Value lookup failed")
	}
	foundVal, ok = g.Value(ValueID(999))
	if ok || foundVal != nil {
		t.Fatal("nonexistent value lookup should return false")
	}
}

func TestGraphNodesAndValuesOrder(t *testing.T) {
	g := NewGraph("g")
	v1, _ := g.AddValue(dtype.Float32, []int64{1})
	n1, _ := g.AddNode(OpAdd, v1, v1)
	v2, _ := g.AddValue(dtype.Int64, []int64{1})
	n2, _ := g.AddNode(OpMul, v2, v2)

	nodes := g.Nodes()
	if len(nodes) != 2 || nodes[0].ID != n1.ID || nodes[1].ID != n2.ID {
		t.Fatalf("Nodes order wrong: %v", nodes)
	}
	values := g.Values()
	if len(values) != 4 {
		t.Fatalf("Values len = %d, want 4", len(values))
	}
	if values[0].ID != v1.ID || values[1].ID != n1.Outputs[0].ID || values[2].ID != v2.ID || values[3].ID != n2.Outputs[0].ID {
		t.Fatalf("Values order wrong: %v", values)
	}
}

func TestGraphValidateValid(t *testing.T) {
	g := NewGraph("g")
	_, _ = g.AddValue(dtype.Float32, []int64{2})
	_, _ = g.AddValue(dtype.Float32, []int64{2})
	_, _ = g.AddNode(OpAdd)
	if err := g.Validate(); err != nil {
		t.Fatalf("Validate: %v", err)
	}
}

func TestGraphValidateCycle(t *testing.T) {
	g := NewGraph("g")
	v1, _ := g.AddValue(dtype.Float32, []int64{2})
	n1, _ := g.AddNode(OpAdd, v1, v1)
	// Manually create a cycle: make v1's From point to n1 (which consumes v1).
	v1.From = n1
	if err := g.Validate(); !errors.Is(err, errs.ErrGraphCycle) {
		t.Fatalf("cycle not detected: %v", err)
	}
}

func TestGraphValidateNilGraph(t *testing.T) {
	var g *Graph
	if err := g.Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil graph accepted: %v", err)
	}
}

func TestGraphSortedIDs(t *testing.T) {
	g := NewGraph("g")
	_, _ = g.AddValue(dtype.Float32, []int64{1})
	_, _ = g.AddValue(dtype.Float32, []int64{1})
	_, _ = g.AddValue(dtype.Float32, []int64{1})

	ids := g.SortedValueIDs()
	if len(ids) != 3 || ids[0] != 1 || ids[1] != 2 || ids[2] != 3 {
		t.Fatalf("SortedValueIDs = %v, want [1 2 3]", ids)
	}

	nodeIDs := g.SortedNodeIDs()
	if len(nodeIDs) != 0 {
		t.Fatalf("SortedNodeIDs = %v, want empty", nodeIDs)
	}
}

func TestGraphDuplicateNodeID(t *testing.T) {
	g := NewGraph("g")
	v1, _ := g.AddValue(dtype.Float32, []int64{2})
	n1, err := g.AddNode(OpAdd, v1, v1)
	if err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	// Manually insert a duplicate ID node.
	n2 := &Node{ID: n1.ID, Op: OpMul}
	g.nodes[n2.ID] = n2
	g.nodeOrder = append(g.nodeOrder, n2.ID)
	if err := g.Validate(); err != errs.ErrDuplicateNodeID {
		t.Fatalf("duplicate node ID not detected: got %v, want %v", err, errs.ErrDuplicateNodeID)
	}
}
