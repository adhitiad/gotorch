package compiler

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
)

// EliminateDeadCode removes nodes that do not contribute to any output node.
// A node is live if it is an OpOutput or if its output is an input to a live
// node. All other nodes and their outputs are removed from the graph.
func EliminateDeadCode(g *Graph) error {
	if g == nil {
		return fmt.Errorf("%w: nil graph", errs.ErrInvalidArgument)
	}
	if err := g.Validate(); err != nil {
		return err
	}
	backup := snapshotGraph(g)

	// Find all live nodes: start from OpOutput nodes and side-effect nodes,
	// then traverse backwards through inputs.
	live := make(map[NodeID]bool)
	var stack []*Node
	for _, n := range g.Nodes() {
		if n.Op == OpOutput || nodeHasSideEffect(n) {
			live[n.ID] = true
			stack = append(stack, n)
		}
	}
	for len(stack) > 0 {
		n := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		for _, in := range n.Inputs {
			if in.From != nil && !live[in.From.ID] {
				live[in.From.ID] = true
				stack = append(stack, in.From)
			}
		}
	}

	// Remove dead nodes and their outputs.
	for _, n := range g.Nodes() {
		if live[n.ID] {
			continue
		}
		// Remove output values from the graph.
		for _, out := range n.Outputs {
			delete(g.values, out.ID)
			// Remove from valueOrder.
			for i, id := range g.valueOrder {
				if id == out.ID {
					g.valueOrder = append(g.valueOrder[:i], g.valueOrder[i+1:]...)
					break
				}
			}
			// Remove constant value and value marks if present.
			if g.constantValues != nil {
				delete(g.constantValues, out.ID)
			}
			delete(g.parameterValues, out.ID)
			delete(g.mutableValues, out.ID)
		}
		delete(g.nodes, n.ID)
		// Remove from nodeOrder.
		for i, id := range g.nodeOrder {
			if id == n.ID {
				g.nodeOrder = append(g.nodeOrder[:i], g.nodeOrder[i+1:]...)
				break
			}
		}
	}

	// Rewire inputs of live nodes: any input whose producing node was removed
	// should have been caught above (dead nodes' outputs are not inputs to
	// live nodes by construction). Verify consistency.
	for _, n := range g.Nodes() {
		for _, in := range n.Inputs {
			if in.From != nil && !live[in.From.ID] {
				_ = restoreGraph(g, backup)
				return fmt.Errorf("%w: node %d has input from dead node %d", errs.ErrInvalidGraph, n.ID, in.From.ID)
			}
		}
	}

	if err := g.ValidateWithArity(); err != nil {
		_ = restoreGraph(g, backup)
		return fmt.Errorf("%w: dead code elimination left an invalid graph: %w", errs.ErrInvalidGraph, err)
	}
	return nil
}
