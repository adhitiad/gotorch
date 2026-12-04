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

// inferElementwise infers output for elementwise ops: every input must have
// the same dtype and shape; the output matches the first input. This rule also
// applies to fused elementwise chains such as fused_add_relu and
// fused_add_add: their inputs are the original elementwise operands.
func inferElementwise(n *Node) (*InferenceResult, error) {
	if len(n.Inputs) < 2 {
		return nil, fmt.Errorf("%w: node %d op %q expects at least 2 inputs, got %d", errs.ErrInvalidArgument, n.ID, n.Op, len(n.Inputs))
	}
	a := n.Inputs[0]
	if a.DType == dtype.Invalid {
		return nil, fmt.Errorf("%w: node %d input %d has unknown dtype", errs.ErrInvalidArgument, n.ID, a.ID)
	}
	if a.Shape == nil {
		return nil, fmt.Errorf("%w: node %d input %d has unknown shape", errs.ErrInvalidArgument, n.ID, a.ID)
	}
	for i := 1; i < len(n.Inputs); i++ {
		b := n.Inputs[i]
		if b.DType == dtype.Invalid {
			return nil, fmt.Errorf("%w: node %d input %d has unknown dtype", errs.ErrInvalidArgument, n.ID, b.ID)
		}
		if b.Shape == nil {
			return nil, fmt.Errorf("%w: node %d input %d has unknown shape", errs.ErrInvalidArgument, n.ID, b.ID)
		}
		if a.DType != b.DType {
			return nil, fmt.Errorf("%w: node %d op %q input dtype mismatch: %v vs %v", errs.ErrInvalidArgument, n.ID, n.Op, a.DType, b.DType)
		}
		if len(a.Shape) != len(b.Shape) {
			return nil, fmt.Errorf("%w: node %d op %q input rank mismatch: %d vs %d", errs.ErrInvalidArgument, n.ID, n.Op, len(a.Shape), len(b.Shape))
		}
		for j := 0; j < len(a.Shape); j++ {
			if a.Shape[j] != b.Shape[j] {
				return nil, fmt.Errorf("%w: node %d op %q input shape mismatch at dim %d: %d vs %d", errs.ErrInvalidArgument, n.ID, n.Op, j, a.Shape[j], b.Shape[j])
			}
		}
	}
	return &InferenceResult{
		DType: a.DType,
		Shape: append([]int64(nil), a.Shape...),
	}, nil
}

// inferMatMul infers output for matmul: input A (M, K), input B (K, N),
// output (M, N). Rank-2 is the current execution contract; batched matmul is
// not implemented and is rejected explicitly rather than planned optimistically.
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
	if len(a.Shape) != 2 || len(b.Shape) != 2 {
		return nil, fmt.Errorf("%w: node %d op %q requires rank-2 inputs, got %d and %d", errs.ErrInvalidArgument, n.ID, n.Op, len(a.Shape), len(b.Shape))
	}
	kA := a.Shape[1]
	kB := b.Shape[0]
	if kA != kB {
		return nil, fmt.Errorf("%w: node %d op %q inner dimension mismatch: %d vs %d", errs.ErrInvalidArgument, n.ID, n.Op, kA, kB)
	}
	return &InferenceResult{
		DType: a.DType,
		Shape: []int64{a.Shape[0], b.Shape[1]},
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
	if in.Shape == nil {
		return nil, fmt.Errorf("%w: node %d input %d has unknown shape", errs.ErrInvalidArgument, n.ID, in.ID)
	}
	return &InferenceResult{
		DType: in.DType,
		Shape: append([]int64(nil), in.Shape...),
	}, nil
}

// InferGraph infers the dtype/shape of every node output without mutating g.
// It validates structural/arity contracts, runs inference against a private
// clone, then validates the fully inferred clone with ValidateSemantics. The
// returned map is keyed by the original value IDs. On any error the caller's
// graph is left untouched; use AssignInferredOutputs to commit the result.
func InferGraph(g *Graph) (map[ValueID]*InferenceResult, error) {
	if g == nil {
		return nil, fmt.Errorf("%w: nil graph", errs.ErrInvalidArgument)
	}
	if err := g.ValidateWithArity(); err != nil {
		return nil, err
	}
	work, err := g.Clone()
	if err != nil {
		return nil, fmt.Errorf("%w: clone graph for inference: %w", errs.ErrInvalidArgument, err)
	}
	results, err := inferGraphInPlace(work)
	if err != nil {
		return nil, err
	}
	if err := work.ValidateSemantics(); err != nil {
		return nil, err
	}
	return results, nil
}

// inferGraphInPlace walks a private graph clone in insertion order and writes
// inferred metadata onto its outputs. Insertion order is topological because
// AddNode only accepts already-registered input values.
func inferGraphInPlace(g *Graph) (map[ValueID]*InferenceResult, error) {
	results := make(map[ValueID]*InferenceResult, g.ValueLen())
	for _, n := range g.Nodes() {
		res, err := InferNodeOutput(n)
		if err != nil {
			return nil, fmt.Errorf("%w: node %d (%s): %w", errs.ErrInvalidArgument, n.ID, n.Op, err)
		}
		for _, out := range n.Outputs {
			out.DType = res.DType
			out.Shape = append([]int64(nil), res.Shape...)
			results[out.ID] = &InferenceResult{
				DType: res.DType,
				Shape: append([]int64(nil), res.Shape...),
			}
		}
	}
	return results, nil
}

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
			out.Shape = append([]int64(nil), res.Shape...)
		}
	}
	return nil
}
