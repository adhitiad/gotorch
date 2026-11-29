package compiler

import (
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
)

func TestGraphFuzzCreateValidGraph(t *testing.T) {
	for iter := 0; iter < 100; iter++ {
		g := NewGraph("fuzz-graph")
		numValues := 5
		values := make([]*Value, numValues)
		for i := 0; i < numValues; i++ {
			v, err := g.AddValue(dtype.Float32, []int64{2})
			if err != nil {
				t.Fatalf("AddValue: %v", err)
			}
			values[i] = v
		}
		for i := 0; i < numValues; i++ {
			inputs := []*Value{values[i%numValues], values[(i+1)%numValues]}
			if _, err := g.AddNode(OpAdd, inputs...); err != nil {
				t.Fatalf("AddNode: %v", err)
			}
		}
		if err := g.ValidateWithArity(); err != nil {
			t.Fatalf("ValidateWithArity: %v", err)
		}
	}
}

func TestGraphFuzzInvalidGraphs(t *testing.T) {
	var nilGraph *Graph
	if err := nilGraph.Validate(); err == nil {
		t.Fatal("nil graph should be rejected")
	}

	g := NewGraph("dup-test")
	if _, err := g.AddValue(dtype.Float32, []int64{-1}); err == nil {
		t.Fatal("negative dimension should be rejected")
	}

	if _, err := g.AddValue(dtype.Float32, []int64{}); err == nil {
		t.Fatal("empty shape should be rejected")
	}

	if _, err := g.AddValue(dtype.Invalid, []int64{2}); err == nil {
		t.Fatal("invalid dtype should be rejected")
	}
}

func TestGraphFuzzDeterminism(t *testing.T) {
	g1 := NewGraph("deterministic-test")
	v1a, _ := g1.AddValue(dtype.Float32, []int64{2})
	v1b, _ := g1.AddValue(dtype.Float32, []int64{3})
	v1c, _ := g1.AddValue(dtype.Float32, []int64{4})
	v1d, _ := g1.AddValue(dtype.Float32, []int64{5})
	_, _ = g1.AddNode(OpAdd, v1a, v1b)
	_, _ = g1.AddNode(OpAdd, v1c, v1d)

	g2 := NewGraph("deterministic-test")
	g2v1, _ := g2.AddValue(dtype.Float32, []int64{2})
	g2v2, _ := g2.AddValue(dtype.Float32, []int64{3})
	g2v3, _ := g2.AddValue(dtype.Float32, []int64{4})
	g2v4, _ := g2.AddValue(dtype.Float32, []int64{5})
	_, _ = g2.AddNode(OpAdd, g2v1, g2v2)
	_, _ = g2.AddNode(OpAdd, g2v3, g2v4)

	g1Nodes := g1.Nodes()
	g2Nodes := g2.Nodes()
	if len(g1Nodes) != len(g2Nodes) {
		t.Fatalf("node count mismatch: %d vs %d", len(g1Nodes), len(g2Nodes))
	}
	for i := range g1Nodes {
		if g1Nodes[i].Op != g2Nodes[i].Op {
			t.Fatalf("node %d op mismatch: %v vs %v", i, g1Nodes[i].Op, g2Nodes[i].Op)
		}
		if len(g1Nodes[i].Inputs) != len(g2Nodes[i].Inputs) {
			t.Fatalf("node %d input count mismatch: %d vs %d", i, len(g1Nodes[i].Inputs), len(g2Nodes[i].Inputs))
		}
	}
}

func TestGraphFuzzConcurrentAccess(t *testing.T) {
	g := NewGraph("concurrent-test")
	in1, _ := g.AddValue(dtype.Float32, []int64{2})
	in2, _ := g.AddValue(dtype.Float32, []int64{2})
	n, _ := g.AddNode(OpAdd, in1, in2)

	done := make(chan bool)
	for i := 0; i < 4; i++ {
		go func() {
			for j := 0; j < 100; j++ {
				g.Node(n.ID)
				g.Value(in1.ID)
				g.Len()
				g.ValueLen()
				g.Nodes()
				g.Values()
			}
			done <- true
		}()
	}
	for i := 0; i < 4; i++ {
		<-done
	}
}

func TestGraphFuzzNodeLookup(t *testing.T) {
	g := NewGraph("lookup-test")
	v1, _ := g.AddValue(dtype.Float32, []int64{2})
	v2, _ := g.AddValue(dtype.Float32, []int64{2})
	n1, _ := g.AddNode(OpAdd, v1, v2)

	if _, ok := g.Node(n1.ID); !ok {
		t.Fatal("Node lookup failed for existing node")
	}
	if _, ok := g.Node(NodeID(99999)); ok {
		t.Fatal("Node lookup should return false for non-existent ID")
	}
}

func TestGraphFuzzValueLookup(t *testing.T) {
	g := NewGraph("value-lookup-test")
	v1, _ := g.AddValue(dtype.Float32, []int64{2})

	if _, ok := g.Value(v1.ID); !ok {
		t.Fatal("Value lookup failed for existing value")
	}
	if _, ok := g.Value(ValueID(99999)); ok {
		t.Fatal("Value lookup should return false for non-existent ID")
	}
}

func TestGraphFuzzMultipleGraphs(t *testing.T) {
	g1 := NewGraph("graph-1")
	g2 := NewGraph("graph-2")

	v1a, _ := g1.AddValue(dtype.Float32, []int64{2})
	v1b, _ := g1.AddValue(dtype.Float32, []int64{3})
	_, _ = g1.AddNode(OpAdd, v1a, v1b)

	v2a, _ := g2.AddValue(dtype.Float32, []int64{4})
	v2b, _ := g2.AddValue(dtype.Float32, []int64{5})
	n2a, _ := g2.AddNode(OpMul, v2a, v2b)
	_ = n2a

	if g1.ValueLen() != 3 {
		t.Fatalf("g1 ValueLen = %d, want 3", g1.ValueLen())
	}
	if g1.Len() != 1 {
		t.Fatalf("g1 Len = %d, want 1", g1.Len())
	}

	if g2.ValueLen() != 3 {
		t.Fatalf("g2 ValueLen = %d, want 3", g2.ValueLen())
	}
	if g2.Len() != 1 {
		t.Fatalf("g2 Len = %d, want 1", g2.Len())
	}
}

func TestGraphFuzzInvalidGraphsExtended(t *testing.T) {
	g := NewGraph("nil-input-test")
	v1, _ := g.AddValue(dtype.Float32, []int64{2})
	var nilValue *Value
	if _, err := g.AddNode(OpAdd, v1, nilValue); err == nil {
		t.Fatal("nil input should be rejected")
	}

	v3, _ := g.AddValue(dtype.Float32, []int64{2})
	fakeID := ValueID(99999)
	if _, err := g.AddNode(OpAdd, v3, &Value{ID: fakeID}); err == nil {
		t.Fatal("unknown value reference should be rejected")
	}
}

func TestGraphFuzzRepeatedAddNode(t *testing.T) {
	g := NewGraph("repeated-add")
	values := make([]*Value, 10)
	for i := 0; i < 10; i++ {
		v, err := g.AddValue(dtype.Float32, []int64{1})
		if err != nil {
			t.Fatalf("AddValue: %v", err)
		}
		values[i] = v
	}

	for i := 0; i < 9; i++ {
		if _, err := g.AddNode(OpAdd, values[i], values[i+1]); err != nil {
			t.Fatalf("AddNode(%d): %v", i, err)
		}
	}

	if g.Len() != 9 {
		t.Fatalf("Len = %d, want 9", g.Len())
	}
	if g.ValueLen() != 19 {
		t.Fatalf("ValueLen = %d, want 19", g.ValueLen())
	}

	if err := g.Validate(); err != nil {
		t.Fatalf("Validate: %v", err)
	}
}

func TestGraphFuzzLargeGraph(t *testing.T) {
	g := NewGraph("large-graph")
	numValues := 50
	values := make([]*Value, numValues)
	for i := 0; i < numValues; i++ {
		v, err := g.AddValue(dtype.Float32, []int64{1})
		if err != nil {
			t.Fatalf("AddValue: %v", err)
		}
		values[i] = v
	}

	for i := 0; i < numValues-1; i++ {
		if _, err := g.AddNode(OpAdd, values[i], values[i+1]); err != nil {
			t.Fatalf("AddNode(%d): %v", i, err)
		}
	}

	if g.Len() != numValues-1 {
		t.Fatalf("Len = %d, want %d", g.Len(), numValues-1)
	}
	if g.ValueLen() != numValues*2-1 {
		t.Fatalf("ValueLen = %d, want %d", g.ValueLen(), numValues*2-1)
	}

	if err := g.Validate(); err != nil {
		t.Fatalf("Validate: %v", err)
	}
}

func TestGraphFuzzNegativeTests(t *testing.T) {
	g := NewGraph("negative-tests")

	v1, _ := g.AddValue(dtype.Float32, []int64{1})
	if _, err := g.AddNode("", v1); err == nil {
		t.Fatal("empty op name should be rejected")
	}

	if _, err := g.AddNode(OpAdd, nil); err == nil {
		t.Fatal("nil input should be rejected")
	}

	v2, _ := g.AddValue(dtype.Float32, []int64{2})
	fakeID := ValueID(99999)
	if _, err := g.AddNode(OpAdd, v2, &Value{ID: fakeID}); err == nil {
		t.Fatal("unknown value reference should be rejected")
	}
}

func TestGraphFuzzSortNodeIDs(t *testing.T) {
	g := NewGraph("sort-test")
	for i := 0; i < 10; i++ {
		v, _ := g.AddValue(dtype.Float32, []int64{1})
		_, _ = g.AddNode(OpAdd, v, v)
		_ = v
	}

	ids := g.SortedNodeIDs()
	for i := 1; i < len(ids); i++ {
		if ids[i-1] > ids[i] {
			t.Fatalf("node IDs not sorted: %v", ids)
		}
	}
}

func TestGraphFuzzSortedValueIDs(t *testing.T) {
	g := NewGraph("sorted-value-ids")
	for i := 0; i < 10; i++ {
		g.AddValue(dtype.Float32, []int64{1})
	}

	ids := g.SortedValueIDs()
	for i := 1; i < len(ids); i++ {
		if ids[i-1] > ids[i] {
			t.Fatalf("value IDs not sorted: %v", ids)
		}
	}
}
