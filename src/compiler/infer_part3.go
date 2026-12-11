package compiler

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
)

// AssignInferredOutputs runs InferGraph and commits the inferred dtype/shape
// onto each node's output values. The commit is atomic: inference and semantic
// validation complete before any output metadata is written, so a failed call
// leaves the graph unchanged.
func AssignInferredOutputs(g *Graph) error {
	if g == nil {
		return fmt.Errorf("%w: nil graph", errs.ErrInvalidArgument)
	}
	results, err := InferGraph(g)
	if err != nil {
		return err
	}
	// Verify coverage before mutating anything; this cannot fail for a graph
	// that passed inference, but keeps the commit all-or-nothing.
	for _, n := range g.Nodes() {
		for _, out := range n.Outputs {
			if _, ok := results[out.ID]; !ok {
				return fmt.Errorf("%w: node %d output %d has no inference result", errs.ErrInvalidArgument, n.ID, out.ID)
			}
		}
	}
	for _, n := range g.Nodes() {
		for _, out := range n.Outputs {
			res := results[out.ID]
			out.DType = res.DType
			out.Shape = copyShapePreservingNil(res.Shape)
		}
	}
	return nil
}
