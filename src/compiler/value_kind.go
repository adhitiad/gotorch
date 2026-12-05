package compiler

import (
	"fmt"
	"sort"

	"github.com/adhitiad/gotorch/src/errs"
)

// ValueKind classifies how one graph value participates in a computation.
// Kinds are derived from graph structure plus explicit Parameter/MutableState
// marks; they are not stored on Value, so they cannot drift after a transform.
type ValueKind uint8

const (
	// ValueKindInvalid is the zero value and is never returned for a valid value.
	ValueKindInvalid ValueKind = iota
	// ValueKindInput is an external value supplied at execution time.
	ValueKindInput
	// ValueKindConstant is a value with embedded constant data or a constant producer.
	ValueKindConstant
	// ValueKindParameter is an external value explicitly marked as a model parameter.
	ValueKindParameter
	// ValueKindTemporary is an intermediate value produced and consumed inside the graph.
	ValueKindTemporary
	// ValueKindOutput is a value exposed through an output marker or left unconsumed.
	ValueKindOutput
	// ValueKindMutableState is a value whose storage may be mutated across executions.
	ValueKindMutableState
)

// String renders the canonical value kind name.
func (k ValueKind) String() string {
	switch k {
	case ValueKindInput:
		return "input"
	case ValueKindConstant:
		return "constant"
	case ValueKindParameter:
		return "parameter"
	case ValueKindTemporary:
		return "temporary"
	case ValueKindOutput:
		return "output"
	case ValueKindMutableState:
		return "mutable-state"
	default:
		return "invalid"
	}
}

// MarkParameter marks or unmarks an external value as a model parameter.
// Parameters must be external inputs (From == nil); produced values are rejected
// because a parameter identity belongs to the caller, not to a graph node.
func (g *Graph) MarkParameter(id ValueID, parameter bool) error {
	if g == nil {
		return fmt.Errorf("%w: nil graph", errs.ErrInvalidArgument)
	}
	v, ok := g.values[id]
	if !ok || v == nil {
		return fmt.Errorf("%w: value %d", errs.ErrValueNotFound, id)
	}
	if !parameter {
		delete(g.parameterValues, id)
		return nil
	}
	if v.From != nil {
		return fmt.Errorf("%w: value %d is produced by node %d; parameter must be an external input", errs.ErrInvalidArgument, id, v.From.ID)
	}
	if g.parameterValues == nil {
		g.parameterValues = make(map[ValueID]bool)
	}
	g.parameterValues[id] = true
	return nil
}

// IsParameter reports whether the value is explicitly marked as a parameter.
func (g *Graph) IsParameter(id ValueID) bool {
	if g == nil {
		return false
	}
	return g.parameterValues[id]
}

// MarkMutableState marks or unmarks a value as mutable state. Mutable state may
// be external (for example optimizer state) or produced by a node.
func (g *Graph) MarkMutableState(id ValueID, mutable bool) error {
	if g == nil {
		return fmt.Errorf("%w: nil graph", errs.ErrInvalidArgument)
	}
	if _, ok := g.values[id]; !ok {
		return fmt.Errorf("%w: value %d", errs.ErrValueNotFound, id)
	}
	if !mutable {
		delete(g.mutableValues, id)
		return nil
	}
	if g.mutableValues == nil {
		g.mutableValues = make(map[ValueID]bool)
	}
	g.mutableValues[id] = true
	return nil
}

// IsMutableState reports whether the value is explicitly marked as mutable state.
func (g *Graph) IsMutableState(id ValueID) bool {
	if g == nil {
		return false
	}
	return g.mutableValues[id]
}

// ValueKind derives the kind of one value. The priority is deterministic:
// parameter, mutable state (explicit mark or side-effect producer), constant,
// output, input, then temporary.
func (g *Graph) ValueKind(id ValueID) (ValueKind, error) {
	if g == nil {
		return ValueKindInvalid, fmt.Errorf("%w: nil graph", errs.ErrInvalidArgument)
	}
	v, ok := g.values[id]
	if !ok || v == nil {
		return ValueKindInvalid, fmt.Errorf("%w: value %d", errs.ErrValueNotFound, id)
	}
	if g.parameterValues[id] {
		return ValueKindParameter, nil
	}
	if g.mutableValues[id] || (v.From != nil && nodeHasSideEffect(v.From)) {
		return ValueKindMutableState, nil
	}
	if g.isConstantValue(id) {
		return ValueKindConstant, nil
	}
	if g.isGraphOutputValue(id) {
		return ValueKindOutput, nil
	}
	if v.From == nil {
		return ValueKindInput, nil
	}
	if !g.valueHasConsumers(id) {
		return ValueKindOutput, nil
	}
	return ValueKindTemporary, nil
}

// OutputValueIDs returns the values exposed through OpOutput markers, in node
// order. Duplicate markers are rejected by Validate.
func (g *Graph) OutputValueIDs() []ValueID {
	if g == nil {
		return nil
	}
	var out []ValueID
	for _, n := range g.Nodes() {
		if n == nil || n.Op != OpOutput || len(n.Inputs) == 0 || n.Inputs[0] == nil {
			continue
		}
		out = append(out, n.Inputs[0].ID)
	}
	return out
}

func (g *Graph) isConstantValue(id ValueID) bool {
	v := g.values[id]
	if v == nil {
		return false
	}
	if v.From != nil && v.From.Op == OpConstant {
		return true
	}
	_, ok := g.constantValues[id]
	return ok
}

func (g *Graph) isGraphOutputValue(id ValueID) bool {
	v := g.values[id]
	if v == nil {
		return false
	}
	if v.From != nil && v.From.Op == OpOutput {
		return true
	}
	for _, n := range g.nodes {
		if n == nil || n.Op != OpOutput {
			continue
		}
		for _, in := range n.Inputs {
			if in != nil && in.ID == id {
				return true
			}
		}
	}
	return false
}

func (g *Graph) valueHasConsumers(id ValueID) bool {
	for _, n := range g.nodes {
		if n == nil {
			continue
		}
		for _, in := range n.Inputs {
			if in != nil && in.ID == id {
				return true
			}
		}
	}
	return false
}

// validateValueMarks verifies explicit marks reference live values and that
// parameter marks remain on external inputs.
func (g *Graph) validateValueMarks() error {
	for _, id := range sortedValueMarkIDs(g.parameterValues) {
		v, ok := g.values[id]
		if !ok || v == nil {
			return fmt.Errorf("%w: parameter mark references unknown value %d", errs.ErrInvalidGraph, id)
		}
		if v.From != nil {
			return fmt.Errorf("%w: parameter value %d must be an external input", errs.ErrInvalidGraph, id)
		}
	}
	for _, id := range sortedValueMarkIDs(g.mutableValues) {
		if _, ok := g.values[id]; !ok {
			return fmt.Errorf("%w: mutable-state mark references unknown value %d", errs.ErrInvalidGraph, id)
		}
	}
	return nil
}

func sortedValueMarkIDs(marks map[ValueID]bool) []ValueID {
	if len(marks) == 0 {
		return nil
	}
	ids := make([]ValueID, 0, len(marks))
	for id := range marks {
		ids = append(ids, id)
	}
	sort.Slice(ids, func(i, j int) bool { return ids[i] < ids[j] })
	return ids
}
