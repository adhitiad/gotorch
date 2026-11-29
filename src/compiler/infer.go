// Package compiler defines the typed graph intermediate representation (IR)
// for P7. This file implements dtype/shape inference and error diagnostics.
package compiler

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

// InferenceResult holds the inferred dtype and shape for a node output.
type InferenceResult struct {
	DType dtype.DType
	Shape []int64
}

// InferNodeOutput infers the output dtype/shape for a node based on its op
// type and input values. It returns an error if the inputs are incompatible
// or the op is unknown. This is a pure function: it does not mutate the graph.
func InferNodeOutput(n *Node) (*InferenceResult, error) {
	if n == nil {
		return nil, fmt.Errorf("%w: nil node", errs.ErrInvalidArgument)
	}
	switch n.Op {
	case OpAdd, OpMul:
		return inferElementwise(n)
	case OpMatMul:
		return inferMatMul(n)
	case OpRelu:
		return inferPassThrough(n)
	case OpPlaceholder, OpConstant:
		// Placeholder/constant output dtype/shape must be set externally.
		if n.Outputs[0].DType == dtype.Invalid {
			return nil, fmt.Errorf("%w: node %d output dtype/shape not set", errs.ErrInvalidArgument, n.ID)
		}
		return &InferenceResult{
			DType: n.Outputs[0].DType,
			Shape: append([]int64(nil), n.Outputs[0].Shape...),
		}, nil
	case OpOutput:
		if len(n.Inputs) != 1 {
			return nil, fmt.Errorf("%w: node %d output op expects 1 input, got %d", errs.ErrInvalidArgument, n.ID, len(n.Inputs))
		}
		in := n.Inputs[0]
		if in.DType == dtype.Invalid {
			return nil, fmt.Errorf("%w: node %d input %d has unknown dtype", errs.ErrInvalidArgument, n.ID, in.ID)
		}
		return &InferenceResult{
			DType: in.DType,
			Shape: append([]int64(nil), in.Shape...),
		}, nil
	default:
		return nil, fmt.Errorf("%w: node %d has unknown op %q", errs.ErrInvalidArgument, n.ID, n.Op)
	}
}

// inferElementwise infers output for add/mul: inputs must have identical
// dtype and shape; output matches them.
func inferElementwise(n *Node) (*InferenceResult, error) {
	if len(n.Inputs) != 2 {
		return nil, fmt.Errorf("%w: node %d op %q expects 2 inputs, got %d", errs.ErrInvalidArgument, n.ID, n.Op, len(n.Inputs))
	}
	a, b := n.Inputs[0], n.Inputs[1]
	if a.DType == dtype.Invalid || b.DType == dtype.Invalid {
		return nil, fmt.Errorf("%w: node %d input %d/%d has unknown dtype", errs.ErrInvalidArgument, n.ID, a.ID, b.ID)
	}
	if a.DType != b.DType {
		return nil, fmt.Errorf("%w: node %d op %q input dtype mismatch: %v vs %v", errs.ErrInvalidArgument, n.ID, n.Op, a.DType, b.DType)
	}
	if len(a.Shape) != len(b.Shape) {
		return nil, fmt.Errorf("%w: node %d op %q input rank mismatch: %d vs %d", errs.ErrInvalidArgument, n.ID, n.Op, len(a.Shape), len(b.Shape))
	}
	for i := 0; i < len(a.Shape); i++ {
		if a.Shape[i] != b.Shape[i] {
			return nil, fmt.Errorf("%w: node %d op %q input shape mismatch at dim %d: %d vs %d", errs.ErrInvalidArgument, n.ID, n.Op, i, a.Shape[i], b.Shape[i])
		}
	}
	return &InferenceResult{
		DType: a.DType,
		Shape: append([]int64(nil), a.Shape...),
	}, nil
}

// inferMatMul infers output for matmul: input A (..., M, K), input B (..., K, N),
// output (..., M, N). Requires at least rank 2 for both.
func inferMatMul(n *Node) (*InferenceResult, error) {
	if len(n.Inputs) != 2 {
		return nil, fmt.Errorf("%w: node %d op %q expects 2 inputs, got %d", errs.ErrInvalidArgument, n.ID, n.Op, len(n.Inputs))
	}
	a, b := n.Inputs[0], n.Inputs[1]
	if a.DType == dtype.Invalid || b.DType == dtype.Invalid {
		return nil, fmt.Errorf("%w: node %d input %d/%d has unknown dtype", errs.ErrInvalidArgument, n.ID, a.ID, b.ID)
	}
	if a.DType != b.DType {
		return nil, fmt.Errorf("%w: node %d op %q input dtype mismatch: %v vs %v", errs.ErrInvalidArgument, n.ID, n.Op, a.DType, b.DType)
	}
	if len(a.Shape) < 2 || len(b.Shape) < 2 {
		return nil, fmt.Errorf("%w: node %d op %q inputs must have rank >= 2, got %d and %d", errs.ErrInvalidArgument, n.ID, n.Op, len(a.Shape), len(b.Shape))
	}
	kA := a.Shape[len(a.Shape)-1]
	kB := b.Shape[len(b.Shape)-2]
	if kA != kB {
		return nil, fmt.Errorf("%w: node %d op %q inner dimension mismatch: %d vs %d", errs.ErrInvalidArgument, n.ID, n.Op, kA, kB)
	}
	outShape := make([]int64, len(a.Shape))
	copy(outShape, a.Shape)
	outShape[len(outShape)-1] = b.Shape[len(b.Shape)-1]
	return &InferenceResult{
		DType: a.DType,
		Shape: outShape,
	}, nil
}

// inferPassThrough infers output for relu: output matches input dtype/shape.
func inferPassThrough(n *Node) (*InferenceResult, error) {
	if len(n.Inputs) != 1 {
		return nil, fmt.Errorf("%w: node %d op %q expects 1 input, got %d", errs.ErrInvalidArgument, n.ID, n.Op, len(n.Inputs))
	}
	in := n.Inputs[0]
	if in.DType == dtype.Invalid {
		return nil, fmt.Errorf("%w: node %d input %d has unknown dtype", errs.ErrInvalidArgument, n.ID, in.ID)
	}
	return &InferenceResult{
		DType: in.DType,
		Shape: append([]int64(nil), in.Shape...),
	}, nil
}

// InferGraph walks the graph in topological order and infers the dtype/shape
// of every node output. It returns a map from ValueID to InferenceResult for
// all node outputs. If any node fails inference, it returns the first error
// encountered with the node ID included.
func InferGraph(g *Graph) (map[ValueID]*InferenceResult, error) {
	if g == nil {
		return nil, fmt.Errorf("%w: nil graph", errs.ErrInvalidArgument)
	}
	if err := g.ValidateWithArity(); err != nil {
		return nil, err
	}
	results := make(map[ValueID]*InferenceResult)
	for _, n := range g.Nodes() {
		res, err := InferNodeOutput(n)
		if err != nil {
			return nil, fmt.Errorf("%w: node %d (%s): %w", errs.ErrInvalidArgument, n.ID, n.Op, err)
		}
		for _, out := range n.Outputs {
			out.DType = res.DType
			out.Shape = append([]int64(nil), res.Shape...)
			results[out.ID] = res
		}
	}
	return results, nil
}

// AssignInferredOutputs runs InferGraph and writes the inferred dtype/shape
// back onto each node's output values. It returns an error if any inference
// fails; no partial writes are made on failure.
func AssignInferredOutputs(g *Graph) error {
	if g == nil {
		return fmt.Errorf("%w: nil graph", errs.ErrInvalidArgument)
	}
	results, err := InferGraph(g)
	if err != nil {
		return err
	}
	for _, n := range g.Nodes() {
		for _, out := range n.Outputs {
			res := results[out.ID]
			out.DType = res.DType
			out.Shape = append([]int64(nil), res.Shape...)
		}
	}
	return nil
}
