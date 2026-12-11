package compiler

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

func newSecurityGraph(t *testing.T) (*Graph, *Value, *Node) {
	t.Helper()
	g := NewGraph("security")
	in, err := g.AddValue(dtype.Float32, []int64{2})
	if err != nil {
		t.Fatalf("AddValue: %v", err)
	}
	n, err := g.AddNode(OpRelu, in)
	if err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	return g, in, n
}

func TestGraphValidateRejectsMalformedIR(t *testing.T) {
	cases := []struct {
		name   string
		want   error
		mutate func(g *Graph, in *Value, n *Node)
	}{
		{
			name: "nil input",
			want: errs.ErrInvalidGraph,
			mutate: func(_ *Graph, _ *Value, n *Node) {
				n.Inputs[0] = nil
			},
		},
		{
			name: "unregistered value",
			want: errs.ErrInvalidArgument,
			mutate: func(_ *Graph, _ *Value, n *Node) {
				n.Inputs[0] = &Value{ID: 999, DType: dtype.Float32, Shape: []int64{2}}
			},
		},
		{
			name: "unknown producer",
			want: errs.ErrInvalidGraph,
			mutate: func(_ *Graph, in *Value, _ *Node) {
				in.From = &Node{ID: 999}
			},
		},
		{
			name: "forged registered producer",
			want: errs.ErrInvalidGraph,
			mutate: func(g *Graph, in *Value, _ *Node) {
				other, err := g.AddValue(dtype.Float32, []int64{2})
				if err != nil {
					t.Fatalf("AddValue: %v", err)
				}
				otherNode, err := g.AddNode(OpRelu, other)
				if err != nil {
					t.Fatalf("AddNode: %v", err)
				}
				in.From = otherNode
			},
		},
		{
			name: "nil node",
			want: errs.ErrInvalidGraph,
			mutate: func(g *Graph, _ *Value, _ *Node) {
				g.nodes[999] = nil
				g.nodeOrder = append(g.nodeOrder, 999)
			},
		},
		{
			name: "unregistered output",
			want: errs.ErrInvalidGraph,
			mutate: func(_ *Graph, _ *Value, n *Node) {
				n.Outputs[0] = &Value{ID: 999, DType: dtype.Float32, Shape: []int64{2}}
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			g, in, n := newSecurityGraph(t)
			tc.mutate(g, in, n)
			if err := g.Validate(); !errors.Is(err, tc.want) {
				t.Fatalf("Validate() = %v, want %v", err, tc.want)
			}
			if err := g.ValidateWithArity(); !errors.Is(err, tc.want) {
				t.Fatalf("ValidateWithArity() = %v, want %v", err, tc.want)
			}
		})
	}
}

func TestGraphIDIsStableAndUnique(t *testing.T) {
	first := NewGraph("first")
	second := NewGraph("second")
	if first.GraphID() == 0 || second.GraphID() == 0 {
		t.Fatalf("GraphID must be non-zero, got %d and %d", first.GraphID(), second.GraphID())
	}
	if first.GraphID() == second.GraphID() {
		t.Fatalf("two graphs received the same ID %d", first.GraphID())
	}
	firstID := first.GraphID()
	if firstID != first.GraphID() {
		t.Fatal("GraphID changed between calls")
	}
	var nilGraph *Graph
	if nilGraph.GraphID() != 0 {
		t.Fatalf("nil graph ID = %d, want 0", nilGraph.GraphID())
	}
}
