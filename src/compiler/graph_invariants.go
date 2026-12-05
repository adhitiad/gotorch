package compiler

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
)

// validateGraphInvariants checks producer/consumer, multi-output, graph-output,
// and mutation invariants that are not covered by the structural DAG checks.
func (g *Graph) validateGraphInvariants() error {
	for _, n := range g.Nodes() {
		if n == nil {
			return fmt.Errorf("%w: graph contains a nil node", errs.ErrInvalidGraph)
		}
		seen := make(map[ValueID]bool, len(n.Outputs))
		for _, out := range n.Outputs {
			if out == nil {
				return fmt.Errorf("%w: node %d (%s) has nil output", errs.ErrInvalidGraph, n.ID, n.Op)
			}
			if seen[out.ID] {
				return fmt.Errorf("%w: node %d (%s) lists output value %d more than once", errs.ErrInvalidGraph, n.ID, n.Op, out.ID)
			}
			seen[out.ID] = true
		}
	}

	marked := make(map[ValueID]NodeID)
	for _, n := range g.Nodes() {
		if n.Op != OpOutput {
			continue
		}
		if len(n.Inputs) != 1 || len(n.Outputs) != 1 {
			return fmt.Errorf("%w: output node %d must have exactly one input and one output", errs.ErrInvalidGraph, n.ID)
		}
		in := n.Inputs[0]
		if prev, ok := marked[in.ID]; ok {
			return fmt.Errorf("%w: value %d is marked as output by both node %d and node %d", errs.ErrInvalidGraph, in.ID, prev, n.ID)
		}
		marked[in.ID] = n.ID
		out := n.Outputs[0]
		for _, consumer := range g.Nodes() {
			if consumer == nil {
				continue
			}
			for _, consumerIn := range consumer.Inputs {
				if consumerIn != nil && consumerIn.ID == out.ID {
					return fmt.Errorf("%w: output node %d result %d is consumed by node %d", errs.ErrInvalidGraph, n.ID, out.ID, consumer.ID)
				}
			}
		}
	}
	return g.validateValueMarks()
}
