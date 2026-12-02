// Package compiler defines the typed graph intermediate representation (IR)
// for P7. A Graph is a directed acyclic graph of computation nodes and typed
// values. Every node and value has a stable, immutable identity assigned at
// creation time and never reused.
package compiler

import (
	"fmt"
	"sort"

	"github.com/adhitiad/gotorch/src/dtype"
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
// arity for the given op. Unknown ops are allowed with any arity for backward
// compatibility; known operators are validated strictly.
func validateNodeArity(op OpType, inputs []*Value) error {
	schema, ok := LookupOpSchema(op)
	if !ok {
		return nil
	}
	if schema.MinInputs == schema.MaxInputs && len(inputs) != schema.MinInputs {
		return fmt.Errorf("%w: op %q takes exactly %d input(s), got %d", errs.ErrInvalidArgument, op, schema.MinInputs, len(inputs))
	}
	if len(inputs) < schema.MinInputs || len(inputs) > schema.MaxInputs {
		return fmt.Errorf("%w: op %q takes %d..%d input(s), got %d", errs.ErrInvalidArgument, op, schema.MinInputs, schema.MaxInputs, len(inputs))
	}
	return nil
}

func validateNodeContract(n *Node) error {
	if n == nil {
		return fmt.Errorf("%w: nil node", errs.ErrInvalidGraph)
	}
	if err := validateNodeArity(n.Op, n.Inputs); err != nil {
		return fmt.Errorf("%w: node %d (%s): %v", errs.ErrInvalidArgument, n.ID, n.Op, err)
	}
	if err := validateKnownAttrs(n); err != nil {
		return err
	}
	schema, ok := LookupOpSchema(n.Op)
	if !ok {
		if len(n.Outputs) < 1 {
			return fmt.Errorf("%w: node %d (%s) has no outputs", errs.ErrInvalidGraph, n.ID, n.Op)
		}
		return nil
	}
	if len(n.Outputs) < schema.MinOutputs || len(n.Outputs) > schema.MaxOutputs {
		return fmt.Errorf("%w: node %d (%s) expects %d..%d outputs, got %d", errs.ErrInvalidArgument, n.ID, n.Op, schema.MinOutputs, schema.MaxOutputs, len(n.Outputs))
	}
	if schema.Validate != nil {
		if err := schema.Validate(n); err != nil {
			return err
		}
	}
	return nil
}

func validateKnownAttrs(n *Node) error {
	for k, v := range n.Attrs {
		if k == AttrSideEffect {
			if _, ok := v.(bool); !ok {
				return fmt.Errorf("%w: node %d (%s) attr %q must be bool", errs.ErrInvalidArgument, n.ID, n.Op, k)
			}
		}
	}
	return nil
}

func knownDType(dt dtype.DType) bool { return dt != dtype.Invalid }

func knownShape(shape []int64) bool { return shape != nil }

func validatePlaceholderConstant(n *Node) error {
	if len(n.Outputs) != 1 {
		return fmt.Errorf("%w: node %d (%s) expects 1 output", errs.ErrInvalidArgument, n.ID, n.Op)
	}
	out := n.Outputs[0]
	if !knownDType(out.DType) || !knownShape(out.Shape) {
		// Allowed before explicit setup/inference; execution/inference will reject if still unknown.
		return nil
	}
	if _, err := valueNumel(out.Shape); err != nil {
		return fmt.Errorf("%w: node %d (%s) output shape invalid: %v", errs.ErrInvalidShape, n.ID, n.Op, err)
	}
	return nil
}

func isFusedOp(op OpType) bool {
	return len(op) >= 6 && op[:6] == "fused_"
}

func validateElementwiseOp(n *Node) error {
	if len(n.Inputs) < 2 || len(n.Outputs) != 1 {
		return fmt.Errorf("%w: node %d (%s) expects at least 2 inputs and 1 output", errs.ErrInvalidArgument, n.ID, n.Op)
	}
	a, b, out := n.Inputs[0], n.Inputs[1], n.Outputs[0]
	if knownDType(a.DType) && knownDType(b.DType) && a.DType != b.DType {
		return fmt.Errorf("%w: node %d (%s) input dtype mismatch: %v vs %v", errs.ErrInvalidArgument, n.ID, n.Op, a.DType, b.DType)
	}
	// Fused ops combine multiple operations with potentially different shapes
	// (e.g. matmul+relu fuses A(2,3) and B(3,2)), so shape match is only
	// enforced for non-fused elementwise ops.
	if !isFusedOp(n.Op) {
		if knownShape(a.Shape) && knownShape(b.Shape) {
			if len(a.Shape) != len(b.Shape) {
				return fmt.Errorf("%w: node %d (%s) rank mismatch: %d vs %d", errs.ErrInvalidArgument, n.ID, n.Op, len(a.Shape), len(b.Shape))
			}
			for i := range a.Shape {
				if a.Shape[i] != b.Shape[i] {
					return fmt.Errorf("%w: node %d (%s) shape mismatch at dim %d: %d vs %d", errs.ErrInvalidArgument, n.ID, n.Op, i, a.Shape[i], b.Shape[i])
				}
			}
		}
	}
	if knownDType(out.DType) {
		if knownDType(a.DType) && out.DType != a.DType {
			return fmt.Errorf("%w: node %d (%s) output dtype mismatch: got %v want %v", errs.ErrInvalidArgument, n.ID, n.Op, out.DType, a.DType)
		}
		if knownDType(b.DType) && out.DType != b.DType {
			return fmt.Errorf("%w: node %d (%s) output dtype mismatch: got %v want %v", errs.ErrInvalidArgument, n.ID, n.Op, out.DType, b.DType)
		}
	}
	if !isFusedOp(n.Op) {
		if knownShape(out.Shape) && knownShape(a.Shape) && len(out.Shape) == len(a.Shape) {
			for i := range a.Shape {
				if out.Shape[i] != a.Shape[i] {
					return fmt.Errorf("%w: node %d (%s) output shape mismatch at dim %d: got %d want %d", errs.ErrInvalidArgument, n.ID, n.Op, i, out.Shape[i], a.Shape[i])
				}
			}
		}
	}
	return nil
}

func validateMatMulOp(n *Node) error {
	if len(n.Inputs) != 2 || len(n.Outputs) != 1 {
		return fmt.Errorf("%w: node %d (%s) expects 2 inputs and 1 output", errs.ErrInvalidArgument, n.ID, n.Op)
	}
	a, b, out := n.Inputs[0], n.Inputs[1], n.Outputs[0]
	if knownDType(a.DType) && knownDType(b.DType) && a.DType != b.DType {
		return fmt.Errorf("%w: node %d (%s) input dtype mismatch: %v vs %v", errs.ErrInvalidArgument, n.ID, n.Op, a.DType, b.DType)
	}
	if knownShape(a.Shape) && len(a.Shape) < 2 {
		return fmt.Errorf("%w: node %d (%s) input 0 rank must be >=2, got %d", errs.ErrInvalidArgument, n.ID, n.Op, len(a.Shape))
	}
	if knownShape(b.Shape) && len(b.Shape) < 2 {
		return fmt.Errorf("%w: node %d (%s) input 1 rank must be >=2, got %d", errs.ErrInvalidArgument, n.ID, n.Op, len(b.Shape))
	}
	if knownShape(a.Shape) && knownShape(b.Shape) && len(a.Shape) >= 2 && len(b.Shape) >= 2 {
		kA, kB := a.Shape[len(a.Shape)-1], b.Shape[len(b.Shape)-2]
		if kA != kB {
			return fmt.Errorf("%w: node %d (%s) inner dimension mismatch: %d vs %d", errs.ErrInvalidArgument, n.ID, n.Op, kA, kB)
		}
		if knownShape(out.Shape) {
			want := append([]int64(nil), a.Shape...)
			want[len(want)-1] = b.Shape[len(b.Shape)-1]
			if len(out.Shape) != len(want) {
				return fmt.Errorf("%w: node %d (%s) output rank mismatch: got %d want %d", errs.ErrInvalidArgument, n.ID, n.Op, len(out.Shape), len(want))
			}
			for i := range want {
				if out.Shape[i] != want[i] {
					return fmt.Errorf("%w: node %d (%s) output shape mismatch at dim %d: got %d want %d", errs.ErrInvalidArgument, n.ID, n.Op, i, out.Shape[i], want[i])
				}
			}
		}
	}
	if knownDType(out.DType) && knownDType(a.DType) && out.DType != a.DType {
		return fmt.Errorf("%w: node %d (%s) output dtype mismatch: got %v want %v", errs.ErrInvalidArgument, n.ID, n.Op, out.DType, a.DType)
	}
	return nil
}

func validateUnaryPassthroughOp(n *Node) error {
	if len(n.Inputs) != 1 || len(n.Outputs) != 1 {
		return fmt.Errorf("%w: node %d (%s) expects 1 input and 1 output", errs.ErrInvalidArgument, n.ID, n.Op)
	}
	in, out := n.Inputs[0], n.Outputs[0]
	if knownDType(in.DType) && knownDType(out.DType) && in.DType != out.DType {
		return fmt.Errorf("%w: node %d (%s) output dtype mismatch: got %v want %v", errs.ErrInvalidArgument, n.ID, n.Op, out.DType, in.DType)
	}
	if knownShape(in.Shape) && knownShape(out.Shape) {
		if len(in.Shape) != len(out.Shape) {
			return fmt.Errorf("%w: node %d (%s) output rank mismatch: got %d want %d", errs.ErrInvalidArgument, n.ID, n.Op, len(out.Shape), len(in.Shape))
		}
		for i := range in.Shape {
			if in.Shape[i] != out.Shape[i] {
				return fmt.Errorf("%w: node %d (%s) output shape mismatch at dim %d: got %d want %d", errs.ErrInvalidArgument, n.ID, n.Op, i, out.Shape[i], in.Shape[i])
			}
		}
	}
	return nil
}

func validateOutputOp(n *Node) error {
	if len(n.Inputs) != 1 || len(n.Outputs) != 1 {
		return fmt.Errorf("%w: node %d (%s) expects 1 input and 1 output", errs.ErrInvalidArgument, n.ID, n.Op)
	}
	in, out := n.Inputs[0], n.Outputs[0]
	if knownDType(in.DType) && knownDType(out.DType) && in.DType != out.DType {
		return fmt.Errorf("%w: node %d (%s) output dtype mismatch: got %v want %v", errs.ErrInvalidArgument, n.ID, n.Op, out.DType, in.DType)
	}
	if knownShape(in.Shape) && knownShape(out.Shape) {
		if len(in.Shape) != len(out.Shape) {
			return fmt.Errorf("%w: node %d (%s) output rank mismatch: got %d want %d", errs.ErrInvalidArgument, n.ID, n.Op, len(out.Shape), len(in.Shape))
		}
		for i := range in.Shape {
			if in.Shape[i] != out.Shape[i] {
				return fmt.Errorf("%w: node %d (%s) output shape mismatch at dim %d: got %d want %d", errs.ErrInvalidArgument, n.ID, n.Op, i, out.Shape[i], in.Shape[i])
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
