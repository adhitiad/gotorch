package compiler

import (
	"fmt"
	"sort"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Node returns the node with the given ID, or false if not found.
func (g *Graph) Node(id NodeID) (*Node, bool) {
	n, ok := g.nodes[id]
	return n, ok
}

// Value returns the value with the given ID, or false if not found.
func (g *Graph) Value(id ValueID) (*Value, bool) {
	v, ok := g.values[id]
	return v, ok
}

// Len returns the number of nodes in the graph.
func (g *Graph) Len() int {
	return len(g.nodes)
}

// ValueLen returns the number of values in the graph.
func (g *Graph) ValueLen() int {
	return len(g.values)
}

// Nodes returns all nodes in insertion order.
func (g *Graph) Nodes() []*Node {
	out := make([]*Node, 0, len(g.nodeOrder))
	for _, id := range g.nodeOrder {
		out = append(out, g.nodes[id])
	}
	return out
}

// Values returns all values in insertion order.
func (g *Graph) Values() []*Value {
	out := make([]*Value, 0, len(g.valueOrder))
	for _, id := range g.valueOrder {
		out = append(out, g.values[id])
	}
	return out
}

func nodeProducesValue(n *Node, value *Value) bool {
	for _, out := range n.Outputs {
		if out == value {
			return true
		}
	}
	return false
}

// Validate checks graph consistency: all node inputs reference existing
// values, all values are produced by at most one node, value shapes/dtypes are
// safe (no negative dims, no numel overflow), the graph is a DAG (no cycles),
// and node insertion order is topological (producers appear before consumers),
// which the serial planner relies on.
// Errors include node/operator IDs and never include tensor data.
func (g *Graph) Validate() error {
	if g == nil {
		return fmt.Errorf("%w: nil graph", errs.ErrInvalidArgument)
	}
	if len(g.nodeOrder) != len(g.nodes) {
		return errs.ErrDuplicateNodeID
	}
	if len(g.valueOrder) != len(g.values) {
		return errs.ErrDuplicateValueID
	}
	for _, v := range g.Values() {
		if err := validateValueShape(v); err != nil {
			return err
		}
	}
	for _, n := range g.Nodes() {
		if n == nil {
			return fmt.Errorf("%w: graph contains a nil node", errs.ErrInvalidGraph)
		}
		if n.Op == "" {
			return fmt.Errorf("%w: node %d has empty op type", errs.ErrInvalidArgument, n.ID)
		}
		for _, in := range n.Inputs {
			if in == nil {
				return fmt.Errorf("%w: node %d (%s) has nil input", errs.ErrInvalidGraph, n.ID, n.Op)
			}
			registered, ok := g.values[in.ID]
			if !ok || registered != in {
				return fmt.Errorf("%w: node %d (%s) input %d references unknown value", errs.ErrInvalidArgument, n.ID, n.Op, in.ID)
			}
		}
		if len(n.Outputs) == 0 {
			return fmt.Errorf("%w: node %d (%s) has no outputs", errs.ErrInvalidGraph, n.ID, n.Op)
		}
		for _, out := range n.Outputs {
			if out == nil {
				return fmt.Errorf("%w: node %d (%s) has nil output", errs.ErrInvalidGraph, n.ID, n.Op)
			}
			if registered, ok := g.values[out.ID]; !ok || registered != out {
				return fmt.Errorf("%w: node %d (%s) output %d is not registered", errs.ErrInvalidGraph, n.ID, n.Op, out.ID)
			}
		}
	}
	produced := make(map[ValueID]NodeID)
	for _, n := range g.Nodes() {
		for _, out := range n.Outputs {
			if prev, ok := produced[out.ID]; ok {
				return fmt.Errorf("%w: value %d produced by both node %d and node %d", errs.ErrInvalidGraph, out.ID, prev, n.ID)
			}
			produced[out.ID] = n.ID
		}
	}
	state := make(map[NodeID]int, len(g.nodes))
	var visit func(n *Node) error
	visit = func(n *Node) error {
		state[n.ID] = 1
		for _, in := range n.Inputs {
			if in.From == nil {
				continue
			}
			producer, ok := g.nodes[in.From.ID]
			if !ok || producer != in.From {
				return fmt.Errorf("%w: node %d (%s) input %d references unknown producer %d", errs.ErrInvalidGraph, n.ID, n.Op, in.ID, in.From.ID)
			}
			switch state[in.From.ID] {
			case 1:
				return fmt.Errorf("%w: cycle detected through node %d (%s)", errs.ErrGraphCycle, in.From.ID, in.From.Op)
			case 0:
				if err := visit(in.From); err != nil {
					return err
				}
			}
			if !nodeProducesValue(producer, in) {
				return fmt.Errorf("%w: node %d (%s) input %d references unknown producer %d", errs.ErrInvalidGraph, n.ID, n.Op, in.ID, in.From.ID)
			}
		}
		state[n.ID] = 2
		return nil
	}
	for _, n := range g.Nodes() {
		if state[n.ID] == 0 {
			if err := visit(n); err != nil {
				return err
			}
		}
	}
	// Urutan insertion harus topologis (bug-hunt D5): planner serial
	// dan RunEager mengasumsikan producer muncul sebelum consumer;
	// graph hasil deserialisasi dapat menyusun ulang urutan tanpa
	// membentuk siklus (deteksi siklus di atas tetap prioritas agar
	// self-loop dilaporkan sebagai ErrGraphCycle seperti semula).
	emitted := make(map[NodeID]bool, len(g.nodes))
	for _, n := range g.Nodes() {
		for _, in := range n.Inputs {
			if in.From == nil {
				continue
			}
			if !emitted[in.From.ID] {
				return fmt.Errorf("%w: node %d (%s) consumes value %d from node %d before it appears in node order", errs.ErrInvalidGraph, n.ID, n.Op, in.ID, in.From.ID)
			}
		}
		emitted[n.ID] = true
	}
	return g.validateGraphInvariants()
}

// SortedNodeIDs returns node IDs in insertion order (deterministic).
func (g *Graph) SortedNodeIDs() []NodeID {
	out := make([]NodeID, 0, len(g.nodeOrder))
	out = append(out, g.nodeOrder...)
	sort.Slice(out, func(i, j int) bool { return out[i] < out[j] })
	return out
}

// SortedValueIDs returns value IDs in insertion order (deterministic).
func (g *Graph) SortedValueIDs() []ValueID {
	out := make([]ValueID, 0, len(g.valueOrder))
	out = append(out, g.valueOrder...)
	sort.Slice(out, func(i, j int) bool { return out[i] < out[j] })
	return out
}

// valueNumel returns the number of elements for a shape, checking overflow.
func valueNumel(shape []int64) (int64, error) {
	n := int64(1)
	for _, d := range shape {
		if d < 0 {
			return 0, fmt.Errorf("%w: negative dimension %d", errs.ErrInvalidShape, d)
		}
		if d == 0 {
			n = 0
			continue
		}
		if n > 0 && d > (1<<63-1)/n {
			return 0, fmt.Errorf("%w: shape %v overflows int64 element count", errs.ErrShapeOverflow, shape)
		}
		n *= d
	}
	return n, nil
}

// validateValueShape checks dtype/shape basics and overflow for a value.
func validateValueShape(v *Value) error {
	if v == nil {
		return fmt.Errorf("%w: nil value", errs.ErrInvalidGraph)
	}
	if v.DType != dtype.Invalid {
		if _, err := v.DType.Size(); err != nil {
			return fmt.Errorf("%w: value %d has invalid dtype %v", errs.ErrInvalidArgument, v.ID, v.DType)
		}
	}
	if v.Layout != tensor.LayoutInvalid {
		if !v.Layout.Valid() {
			return fmt.Errorf("%w: value %d has invalid layout %v", errs.ErrInvalidLayout, v.ID, v.Layout)
		}
		if v.Layout != tensor.LayoutContiguous {
			return fmt.Errorf("%w: value %d layout %v is not supported by compiler IR; materialize to contiguous layout before entering the graph", errs.ErrInvalidLayout, v.ID, v.Layout)
		}
	}
	for _, d := range v.Shape {
		if d < 0 {
			return fmt.Errorf("%w: value %d has negative dimension %d", errs.ErrInvalidShape, v.ID, d)
		}
	}
	if len(v.Shape) > 0 {
		if _, err := valueNumel(v.Shape); err != nil {
			return fmt.Errorf("%w: value %d: %v", errs.ErrInvalidShape, v.ID, err)
		}
	}
	return nil
}
