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
	schema, ok := LookupOpSchema(n.Op)
	if !ok || schema.Infer == nil {
		return nil, fmt.Errorf("%w: node %d has unknown op %q", errs.ErrInvalidArgument, n.ID, n.Op)
	}
	return schema.Infer(n)
}

// inferElementwise infers output for elementwise ops: all inputs must have
// identical dtype; output matches the first input's shape. For fused ops
// (e.g. fused_matmul_relu, fused_elementwise_chain) shape match is not
// enforced because they combine operations with different internal shapes.
func inferElementwise(n *Node) (*InferenceResult, error) {
	if len(n.Inputs) < 2 {
		return nil, fmt.Errorf("%w: node %d op %q expects at least 2 inputs, got %d", errs.ErrInvalidArgument, n.ID, n.Op, len(n.Inputs))
	}
	a := n.Inputs[0]
	if a.DType == dtype.Invalid {
		return nil, fmt.Errorf("%w: node %d input %d has unknown dtype", errs.ErrInvalidArgument, n.ID, a.ID)
	}
	for i := 1; i < len(n.Inputs); i++ {
		b := n.Inputs[i]
		if b.DType == dtype.Invalid {
			return nil, fmt.Errorf("%w: node %d input %d has unknown dtype", errs.ErrInvalidArgument, n.ID, b.ID)
		}
		if a.DType != b.DType {
			return nil, fmt.Errorf("%w: node %d op %q input dtype mismatch: %v vs %v", errs.ErrInvalidArgument, n.ID, n.Op, a.DType, b.DType)
		}
		if !isFusedOp(n.Op) {
			if len(a.Shape) != len(b.Shape) {
				return nil, fmt.Errorf("%w: node %d op %q input rank mismatch: %d vs %d", errs.ErrInvalidArgument, n.ID, n.Op, len(a.Shape), len(b.Shape))
			}
			for j := 0; j < len(a.Shape); j++ {
				if a.Shape[j] != b.Shape[j] {
					return nil, fmt.Errorf("%w: node %d op %q input shape mismatch at dim %d: %d vs %d", errs.ErrInvalidArgument, n.ID, n.Op, j, a.Shape[j], b.Shape[j])
				}
			}
		}
	}
	// For fused_matmul_relu, output shape follows matmul semantics:
	// input[0] (..., M, K) @ input[1] (..., K, N) -> (..., M, N).
	if isFusedOp(n.Op) && string(n.Op) == string(FusedMatMulRelu) {
		if len(a.Shape) < 2 || len(n.Inputs[1].Shape) < 2 {
			return nil, fmt.Errorf("%w: node %d op %q inputs must have rank >= 2", errs.ErrInvalidArgument, n.ID, n.Op)
		}
		outShape := make([]int64, len(a.Shape))
		copy(outShape, a.Shape)
		outShape[len(outShape)-1] = n.Inputs[1].Shape[len(n.Inputs[1].Shape)-1]
		return &InferenceResult{DType: a.DType, Shape: outShape}, nil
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
	if err := g.ValidateSemantics(); err != nil {
		return nil, err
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
