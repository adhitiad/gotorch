// Package compiler defines the typed graph intermediate representation (IR)
// for P7. A Graph is a directed acyclic graph of computation nodes and typed
// values. Every node and value has a stable, immutable identity assigned at
// creation time and never reused.
package compiler

import (
	"fmt"
	"sort"

	"github.com/adhitiad/gotorch/src/errs"
)

// OpAttr is a named attribute carried by a node.
type OpAttr struct {
	Name  string
	Value any
}

// NodeAttrs is a shorthand for building node attributes.
type NodeAttrs map[string]any

// AddNodeWithAttrs creates a node like AddNode but also stores the given
// attributes. Attributes are copied defensively.
func (g *Graph) AddNodeWithAttrs(op OpType, attrs NodeAttrs, inputs ...*Value) (*Node, error) {
	n, err := g.AddNode(op, inputs...)
	if err != nil {
		return nil, err
	}
	if len(attrs) > 0 {
		copied := make(map[string]any, len(attrs))
		for k, v := range attrs {
			copied[k] = v
		}
		n.Attrs = copied
	}
	return n, nil
}

// SubGraph is a named sub-graph that groups a set of nodes. It does not own
// the nodes; it only records their identities for logical grouping.
type SubGraph struct {
	id    GraphID
	name  string
	nodes map[NodeID]bool
}

// NewSubGraph creates a named sub-graph.
func (g *Graph) NewSubGraph(name string) *SubGraph {
	id := GraphID(g.nextValueID)
	g.nextValueID++
	return &SubGraph{
		id:    id,
		name:  name,
		nodes: make(map[NodeID]bool),
	}
}

// AddNode adds a node to the sub-graph.
func (sg *SubGraph) AddNode(n *Node) {
	sg.nodes[n.ID] = true
}

// Nodes returns the node IDs in the sub-graph in sorted order.
func (sg *SubGraph) Nodes() []NodeID {
	out := make([]NodeID, 0, len(sg.nodes))
	for id := range sg.nodes {
		out = append(out, id)
	}
	sortNodeIDs(out)
	return out
}

// validateNodeArity checks that the number of inputs matches the expected
// arity for the given op. Some ops (placeholder, constant) take no inputs;
// add/mul/matmul take exactly two; relu takes one; output takes one.
func validateNodeArity(op OpType, inputs []*Value) error {
	switch op {
	case OpPlaceholder, OpConstant:
		if len(inputs) != 0 {
			return fmt.Errorf("%w: op %q takes no inputs, got %d", errs.ErrInvalidArgument, op, len(inputs))
		}
	case OpAdd, OpMul, OpMatMul:
		if len(inputs) != 2 {
			return fmt.Errorf("%w: op %q takes exactly 2 inputs, got %d", errs.ErrInvalidArgument, op, len(inputs))
		}
	case OpRelu, OpOutput:
		if len(inputs) != 1 {
			return fmt.Errorf("%w: op %q takes exactly 1 input, got %d", errs.ErrInvalidArgument, op, len(inputs))
		}
	default:
		// Unknown ops are allowed with any arity.
	}
	return nil
}

// ValidateWithArity is like Validate but also checks that every node respects
// the expected input arity for its op type.
func (g *Graph) ValidateWithArity() error {
	if err := g.Validate(); err != nil {
		return err
	}
	for _, n := range g.Nodes() {
		if err := validateNodeArity(n.Op, n.Inputs); err != nil {
			return fmt.Errorf("%w: node %d: %w", errs.ErrInvalidArgument, n.ID, err)
		}
	}
	return nil
}

// sortNodeIDs sorts a slice of NodeIDs in place.
func sortNodeIDs(ids []NodeID) {
	sort.Slice(ids, func(i, j int) bool { return ids[i] < ids[j] })
}
