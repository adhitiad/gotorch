package compiler

import (
	"fmt"
	"sort"

	"github.com/adhitiad/gotorch/src/errs"
)

func validateReshapeOp(n *Node) error {
	if len(n.Inputs) != 1 || len(n.Outputs) != 1 {
		return fmt.Errorf("%w: node %d (%s) expects 1 input and 1 output", errs.ErrInvalidArgument, n.ID, n.Op)
	}
	in, out := n.Inputs[0], n.Outputs[0]
	targetInts, present, err := nodeAttrIntSlice(n, AttrShape)
	if err != nil {
		return fmt.Errorf("%w: node %d (%s): %v", errs.ErrInvalidArgument, n.ID, n.Op, err)
	}
	if !present {
		return fmt.Errorf("%w: node %d (%s) requires attr %q", errs.ErrInvalidArgument, n.ID, n.Op, AttrShape)
	}
	target := make([]int64, len(targetInts))
	for i, d := range targetInts {
		if d < 0 {
			return fmt.Errorf("%w: node %d (%s) reshape target must not contain negative dimensions (got %d at %d)", errs.ErrInvalidArgument, n.ID, n.Op, d, i)
		}
		target[i] = int64(d)
	}
	if knownDType(in.DType) && knownDType(out.DType) && in.DType != out.DType {
		return fmt.Errorf("%w: node %d (%s) output dtype mismatch: got %v want %v", errs.ErrInvalidArgument, n.ID, n.Op, out.DType, in.DType)
	}
	if knownShape(in.Shape) {
		want, err := valueNumel(in.Shape)
		if err != nil {
			return fmt.Errorf("%w: node %d (%s): %v", errs.ErrInvalidArgument, n.ID, n.Op, err)
		}
		got, err := valueNumel(target)
		if err != nil {
			return fmt.Errorf("%w: node %d (%s): %v", errs.ErrInvalidArgument, n.ID, n.Op, err)
		}
		if got != want {
			return fmt.Errorf("%w: node %d (%s) reshape %v (%d elements) does not match input %v (%d elements)", errs.ErrInvalidArgument, n.ID, n.Op, target, got, in.Shape, want)
		}
	}
	if knownShape(out.Shape) {
		if len(out.Shape) != len(target) {
			return fmt.Errorf("%w: node %d (%s) output rank mismatch: got %d want %d", errs.ErrInvalidArgument, n.ID, n.Op, len(out.Shape), len(target))
		}
		for i := range target {
			if out.Shape[i] != target[i] {
				return fmt.Errorf("%w: node %d (%s) output shape mismatch at dim %d: got %d want %d", errs.ErrInvalidArgument, n.ID, n.Op, i, out.Shape[i], target[i])
			}
		}
	}
	return nil
}

func validateConv2DOp(n *Node) error {
	if len(n.Inputs) != 2 || len(n.Outputs) != 1 {
		return fmt.Errorf("%w: node %d (%s) expects 2 inputs and 1 output", errs.ErrInvalidArgument, n.ID, n.Op)
	}
	x, w, out := n.Inputs[0], n.Inputs[1], n.Outputs[0]
	if knownDType(x.DType) && knownDType(w.DType) && x.DType != w.DType {
		return fmt.Errorf("%w: node %d (%s) input dtype mismatch: %v vs %v", errs.ErrInvalidArgument, n.ID, n.Op, x.DType, w.DType)
	}
	if knownDType(out.DType) && knownDType(x.DType) && out.DType != x.DType {
		return fmt.Errorf("%w: node %d (%s) output dtype mismatch: got %v want %v", errs.ErrInvalidArgument, n.ID, n.Op, out.DType, x.DType)
	}
	if knownShape(x.Shape) && len(x.Shape) != 4 {
		return fmt.Errorf("%w: node %d (%s) input 0 rank must be 4, got %d", errs.ErrInvalidArgument, n.ID, n.Op, len(x.Shape))
	}
	if knownShape(w.Shape) && len(w.Shape) != 4 {
		return fmt.Errorf("%w: node %d (%s) input 1 rank must be 4, got %d", errs.ErrInvalidArgument, n.ID, n.Op, len(w.Shape))
	}
	if !knownShape(x.Shape) || !knownShape(w.Shape) {
		return nil
	}
	params, err := convParamsFromNode(n)
	if err != nil {
		return fmt.Errorf("%w: node %d (%s): %v", errs.ErrInvalidArgument, n.ID, n.Op, err)
	}
	want, err := convOutputShape(x.Shape, w.Shape, params)
	if err != nil {
		return fmt.Errorf("%w: node %d (%s): %v", errs.ErrInvalidArgument, n.ID, n.Op, err)
	}
	if knownShape(out.Shape) {
		if len(out.Shape) != len(want) {
			return fmt.Errorf("%w: node %d (%s) output rank mismatch: got %d want %d", errs.ErrInvalidArgument, n.ID, n.Op, len(out.Shape), len(want))
		}
		for i := range want {
			if out.Shape[i] != want[i] {
				return fmt.Errorf("%w: node %d (%s) output shape mismatch at dim %d: got %d want %d", errs.ErrInvalidArgument, n.ID, n.Op, i, out.Shape[i], want[i])
			}
		}
	}
	return nil
}

func validateSoftmaxOp(n *Node) error {
	if len(n.Inputs) != 1 || len(n.Outputs) != 1 {
		return fmt.Errorf("%w: node %d (%s) expects 1 input and 1 output", errs.ErrInvalidArgument, n.ID, n.Op)
	}
	in, out := n.Inputs[0], n.Outputs[0]
	if knownDType(in.DType) && knownDType(out.DType) && in.DType != out.DType {
		return fmt.Errorf("%w: node %d (%s) output dtype mismatch: got %v want %v", errs.ErrInvalidArgument, n.ID, n.Op, out.DType, in.DType)
	}
	if knownShape(in.Shape) && knownShape(out.Shape) {
		if len(out.Shape) != len(in.Shape) {
			return fmt.Errorf("%w: node %d (%s) output rank mismatch: got %d want %d", errs.ErrInvalidArgument, n.ID, n.Op, len(out.Shape), len(in.Shape))
		}
		for i := range in.Shape {
			if out.Shape[i] != in.Shape[i] {
				return fmt.Errorf("%w: node %d (%s) output shape mismatch at dim %d: got %d want %d", errs.ErrInvalidArgument, n.ID, n.Op, i, out.Shape[i], in.Shape[i])
			}
		}
		axis, present, err := nodeAttrInt(n, AttrAxis)
		if err != nil {
			return fmt.Errorf("%w: node %d (%s): %v", errs.ErrInvalidArgument, n.ID, n.Op, err)
		}
		if present {
			normalized := axis
			if normalized < 0 {
				normalized += len(in.Shape)
			}
			if normalized < 0 || normalized >= len(in.Shape) {
				return fmt.Errorf("%w: node %d (%s) axis %d out of range for rank %d", errs.ErrInvalidArgument, n.ID, n.Op, axis, len(in.Shape))
			}
		}
	}
	return nil
}

// ValidateWithArity is like Validate but also checks that every node respects
// the expected operator contract for its op type. Contract checks on
// dtype/shape/rank are enforced when metadata is known; use ValidateSemantics
// after inference when full semantic completeness is required.
func (g *Graph) ValidateWithArity() error {
	if err := g.Validate(); err != nil {
		return err
	}
	for _, n := range g.Nodes() {
		if err := validateNodeContract(n); err != nil {
			return err
		}
	}
	return nil
}

// ValidateSemantics validates that every known operator has complete,
// inferable metadata and satisfies its operator contract. It requires known
// input/output dtypes and shapes for known operators.
func (g *Graph) ValidateSemantics() error {
	if err := g.ValidateWithArity(); err != nil {
		return err
	}
	for _, n := range g.Nodes() {
		schema, ok := LookupOpSchema(n.Op)
		if !ok {
			return fmt.Errorf("%w: node %d has unsupported op %q (not in compiler registry)", errs.ErrInvalidArgument, n.ID, n.Op)
		}
		for i, in := range n.Inputs {
			if !knownDType(in.DType) {
				return fmt.Errorf("%w: node %d (%s) input %d has unknown dtype", errs.ErrInvalidArgument, n.ID, n.Op, i)
			}
			if !knownShape(in.Shape) {
				return fmt.Errorf("%w: node %d (%s) input %d has unknown shape", errs.ErrInvalidArgument, n.ID, n.Op, i)
			}
		}
		for i, out := range n.Outputs {
			if !knownDType(out.DType) {
				return fmt.Errorf("%w: node %d (%s) output %d has unknown dtype", errs.ErrInvalidArgument, n.ID, n.Op, i)
			}
			if !knownShape(out.Shape) {
				return fmt.Errorf("%w: node %d (%s) output %d has unknown shape", errs.ErrInvalidArgument, n.ID, n.Op, i)
			}
		}
		if schema.Validate != nil {
			if err := schema.Validate(n); err != nil {
				return err
			}
		}
	}
	return nil
}

// sortNodeIDs sorts a slice of NodeIDs in place.
func sortNodeIDs(ids []NodeID) {
	sort.Slice(ids, func(i, j int) bool { return ids[i] < ids[j] })
}
