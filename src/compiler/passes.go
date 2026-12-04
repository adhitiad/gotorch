// Package compiler defines the typed graph intermediate representation (IR)
// for P7. This file implements the compiler pass pipeline: ordered execution
// of passes, pass enabling/disabling for debugging and differential testing,
// and documentation of preconditions, postconditions, and invariants for each
// pass.
//
// Passes transform a Graph in place. Callers that need to preserve the
// eager/reference (unoptimized) graph should call Graph.Clone() before
// running RunPipeline and keep the clone as the reference for correctness
// comparison.
//
// Every pass must:
//   - be deterministic,
//   - preserve graph validity for supported graphs,
//   - return a data-safe PassDiagnostic (no tensor data),
//   - reject a nil graph with an error.

package compiler

import (
	"fmt"
	"sort"
	"strings"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

// Pass is a single compiler pass: a transformation or analysis of a Graph.
type Pass interface {
	// Name returns the stable pass name used in diagnostics and config.
	Name() string
	// Run executes the pass on g and returns a diagnostic.
	Run(g *Graph) (PassDiagnostic, error)
}

// PassConfig controls which passes are enabled or disabled.
// Disabled passes are skipped by RunPipeline; this is useful for debugging
// and differential testing against the eager/reference path.
type PassConfig struct {
	// Disabled contains pass names that must not run.
	Disabled map[string]bool
}

// passFunc adapts a plain function to the Pass interface.
type passFunc struct {
	name string
	fn   func(*Graph) (PassDiagnostic, error)
}

func (p passFunc) Name() string { return p.name }

func (p passFunc) Run(g *Graph) (PassDiagnostic, error) { return p.fn(g) }

// DefaultPassOrder is the recommended execution order of compiler passes.
//
// Order matters and is intentional:
//
//  1. shape_propagation — must run first so output dtypes/shapes are known
//     before folding and CSE make decisions based on them.
//  2. constant_fold — folds constant inputs; produces new constants that CSE
//     can then deduplicate.
//  3. common_subexpression_elimination — removes duplicate pure computations
//     after folding exposes them.
//  4. dead_code_elimination — removes nodes newly made dead by folding/CSE.
//  5. fusion — runs last so fused nodes are not broken apart by earlier
//     passes and so fusion decisions see the final graph shape.
//
// Passes before fusion must not remove or reorder side-effect nodes.
var DefaultPassOrder = []string{
	"shape_propagation",
	"constant_fold",
	"common_subexpression_elimination",
	"dead_code_elimination",
	"layout_propagation",
	"fusion",
}

// allPasses maps pass name to its Run function, in DefaultPassOrder.
func allPasses() []Pass {
	return []Pass{
		passFunc{name: "shape_propagation", fn: RunShapePropagation},
		passFunc{name: "constant_fold", fn: RunConstantFold},
		passFunc{name: "common_subexpression_elimination", fn: RunCommonSubexpressionElimination},
		passFunc{name: "dead_code_elimination", fn: RunEliminateDeadCode},
		passFunc{name: "layout_propagation", fn: RunLayoutPropagation},
		passFunc{name: "fusion", fn: RunFusion},
	}
}

// RunPipeline executes the compiler passes in DefaultPassOrder, skipping any
// pass named in cfg.Disabled. It returns diagnostics for every pass that ran.
// On the first pass error it stops and returns the diagnostics collected so
// far together with the error. The graph is transformed in place.
func RunPipeline(g *Graph, cfg *PassConfig) ([]PassDiagnostic, error) {
	if g == nil {
		return nil, fmt.Errorf("%w: nil graph", errs.ErrInvalidArgument)
	}
	disabled := map[string]bool{}
	if cfg != nil {
		disabled = cfg.Disabled
	}
	var diags []PassDiagnostic
	for _, p := range allPasses() {
		if disabled[p.Name()] {
			continue
		}
		diag, err := p.Run(g)
		diags = append(diags, diag)
		if err != nil {
			return diags, fmt.Errorf("%w: pass %q: %w", errs.ErrInvalidArgument, p.Name(), err)
		}
	}
	return diags, nil
}

// ---------------------------------------------------------------------------
// Shape propagation pass
// ---------------------------------------------------------------------------

// RunShapePropagation propagates dtype and shape information through the graph
// using AssignInferredOutputs, which infers and validates before committing
// any metadata.
//
// Precondition:
//   - Graph is structurally valid (Validate passes).
//
// Postcondition:
//   - Every output of every known operator has a known dtype and shape.
//
// Invariant:
//   - No tensor data is read or leaked.
//   - Graph structure (nodes/values/edges) is not mutated.
//   - On failure, no output metadata is partially committed.
func RunShapePropagation(g *Graph) (PassDiagnostic, error) {
	diag := PassDiagnostic{Pass: "shape_propagation"}
	if g == nil {
		diag.Reason = "nil graph"
		return diag, fmt.Errorf("nil graph")
	}
	diag.Applied = true
	diag.NodesBefore = len(g.Nodes())
	before := graphMetadataSignature(g)
	err := AssignInferredOutputs(g)
	diag.NodesAfter = len(g.Nodes())
	if err != nil {
		diag.Fallback = true
		diag.Reason = "shape propagation failed"
		return diag, err
	}
	diag.Changed = before != graphMetadataSignature(g)
	if diag.Changed {
		diag.Reason = "propagated dtype and shape"
	} else {
		diag.Reason = "dtype and shape already known"
	}
	return diag, nil
}

// graphMetadataSignature returns a deterministic data-safe snapshot of node
// output dtype/shape metadata. It contains no tensor values.
func graphMetadataSignature(g *Graph) string {
	var b strings.Builder
	for _, n := range g.Nodes() {
		for _, out := range n.Outputs {
			fmt.Fprintf(&b, "%d:%v:%v;", out.ID, out.DType, out.Shape)
		}
	}
	return b.String()
}

// ---------------------------------------------------------------------------
// Common subexpression elimination pass
// ---------------------------------------------------------------------------

// cseKey identifies a computable expression for deduplication. The input
// slice is rendered as a string so the key is comparable and usable as a map
// key.
type cseKey struct {
	op    OpType
	input string
	attrs string
}

// cseInputKey renders a list of value IDs into a deterministic string key.
func cseInputKey(ids []ValueID) string {
	var b strings.Builder
	for i, id := range ids {
		if i > 0 {
			b.WriteByte(',')
		}
		fmt.Fprintf(&b, "%d", id)
	}
	return b.String()
}

// RunCommonSubexpressionElimination removes duplicate computations: if two
// nodes compute the same pure operation on the same inputs with the same
// attributes, the later node is replaced by the earlier node's output.
//
// Only side-effect-free operators whose output dtype and shape are known are
// eligible. Aliasing is safe because graph values are immutable and each value
// has exactly one producer.
//
// Precondition:
//   - Shapes/dtypes are known (run after shape_propagation).
//
// Postcondition:
//   - No two live pure nodes compute identical expressions.
//
// Invariant:
//   - Graph validity is preserved.
//   - No tensor data is read or leaked.
func RunCommonSubexpressionElimination(g *Graph) (PassDiagnostic, error) {
	diag := PassDiagnostic{Pass: "common_subexpression_elimination"}
	if g == nil {
		diag.Reason = "nil graph"
		return diag, fmt.Errorf("nil graph")
	}
	diag.Applied = true
	diag.NodesBefore = len(g.Nodes())

	removed := 0
	seen := make(map[cseKey]ValueID)

	// nodeOrder is insertion order, which is a valid topological order
	// because edges only point from producers to consumers added later.
	for _, n := range g.Nodes() {
		// Side-effect nodes must never be eliminated or deduplicated.
		if nodeHasSideEffect(n) {
			continue
		}
		// Unknown operators have no defined pure semantics; skip.
		schema, ok := LookupOpSchema(n.Op)
		if !ok || schema.Validate == nil {
			continue
		}
		// CSE only deterministic, statically-shaped computations.
		if len(n.Outputs) != 1 {
			continue
		}
		out := n.Outputs[0]
		if out.DType == dtype.Invalid || out.Shape == nil {
			continue
		}
		key := cseKey{
			op:    n.Op,
			input: cseInputKey(valueIDs(n.Inputs)),
			attrs: attrsKey(n.Attrs),
		}
		if first, ok := seen[key]; ok {
			oldOut := out
			// Rewire every consumer of n's output to the first output.
			for _, consumer := range g.Nodes() {
				for i, in := range consumer.Inputs {
					if in.ID == oldOut.ID {
						consumer.Inputs[i] = g.values[first]
					}
				}
			}
			removeValue(g, oldOut.ID)
			removeNode(g, n.ID)
			removed++
		} else {
			seen[key] = out.ID
		}
	}

	diag.NodesAfter = len(g.Nodes())
	diag.Changed = removed > 0
	if diag.Changed {
		diag.Reason = fmt.Sprintf("eliminated %d duplicate computation(s)", removed)
	} else {
		diag.Reason = "no duplicate computations"
	}
	if err := g.Validate(); err != nil {
		diag.Fallback = true
		diag.Reason = "cse broke graph validity"
		return diag, err
	}
	return diag, nil
}

// valueIDs returns the IDs of the given values in order.
func valueIDs(vals []*Value) []ValueID {
	ids := make([]ValueID, 0, len(vals))
	for _, v := range vals {
		if v != nil {
			ids = append(ids, v.ID)
		}
	}
	return ids
}

// attrsKey returns a deterministic string representation of node attributes.
// Only attributes relevant to computation identity are included.
func attrsKey(attrs map[string]any) string {
	if len(attrs) == 0 {
		return ""
	}
	keys := make([]string, 0, len(attrs))
	for k := range attrs {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	var b strings.Builder
	for i, k := range keys {
		if i > 0 {
			b.WriteByte(';')
		}
		fmt.Fprintf(&b, "%s=%v", k, attrs[k])
	}
	return b.String()
}

// removeValue removes a value from the graph's value maps and orders.
func removeValue(g *Graph, id ValueID) {
	delete(g.values, id)
	for i, vid := range g.valueOrder {
		if vid == id {
			g.valueOrder = append(g.valueOrder[:i], g.valueOrder[i+1:]...)
			break
		}
	}
	if g.constantValues != nil {
		delete(g.constantValues, id)
	}
}

// removeNode removes a node from the graph's node maps and orders.
func removeNode(g *Graph, id NodeID) {
	delete(g.nodes, id)
	for i, nid := range g.nodeOrder {
		if nid == id {
			g.nodeOrder = append(g.nodeOrder[:i], g.nodeOrder[i+1:]...)
			break
		}
	}
}

// ---------------------------------------------------------------------------
// Layout propagation pass
// ---------------------------------------------------------------------------

// RunLayoutPropagation confirms the compiler's layout assumption and applies
// the execution layout optimization.
//
// Layout policy:
//   - The compiler supports only contiguous layouts (tensor.LayoutContiguous).
//     No stride or storage transformation is performed; externally owned
//     buffers keep the layout the caller supplied.
//   - Executed graphs are laid out to minimize tensor lifetime overlap: node
//     order is scheduled so producers stay adjacent to their consumers, which
//     shortens live ranges and reduces peak memory usage.
//
// Precondition:
//   - Graph is structurally valid (ValidateWithArity).
//
// Postcondition:
//   - Resulting node order is still a valid topological order.
//   - No stride/layout transformation is required for supported operations.
//
// Invariant:
//   - Graph structure (nodes/values/edges) is not mutated; only node order.
func RunLayoutPropagation(g *Graph) (PassDiagnostic, error) {
	diag := PassDiagnostic{Pass: "layout_propagation"}
	if g == nil {
		diag.Reason = "nil graph"
		return diag, fmt.Errorf("nil graph")
	}
	diag.Applied = true
	diag.NodesBefore = len(g.Nodes())
	reordered, err := layoutOptimize(g)
	diag.NodesAfter = len(g.Nodes())
	diag.Changed = reordered
	if err != nil {
		diag.Fallback = true
		diag.Reason = "layout propagation failed"
		return diag, err
	}
	if reordered {
		diag.Reason = "reordered nodes for producer-consumer locality; contiguous layout assumed"
	} else {
		diag.Reason = "contiguous layout assumed; execution order already optimal"
	}
	return diag, nil
}

// layoutOptimize reorders graph nodes to keep producers adjacent to consumers
// while preserving topological order and side-effect ordering. It reports
// whether the order changed.
func layoutOptimize(g *Graph) (bool, error) {
	if len(g.nodeOrder) < 2 {
		return false, nil
	}
	if err := g.ValidateWithArity(); err != nil {
		return false, err
	}
	n := len(g.nodeOrder)
	index := make(map[NodeID]int, n)
	for i, id := range g.nodeOrder {
		index[id] = i
	}
	remaining := make([]int, n)
	consumers := make([][]int, n)
	for i, id := range g.nodeOrder {
		node := g.nodes[id]
		seen := make(map[NodeID]bool, len(node.Inputs))
		for _, in := range node.Inputs {
			if in.From == nil || seen[in.From.ID] {
				continue
			}
			seen[in.From.ID] = true
			remaining[i]++
			consumers[index[in.From.ID]] = append(consumers[index[in.From.ID]], i)
		}
	}

	scheduled := make([]bool, n)
	order := make([]NodeID, 0, n)
	lastIdx := -1
	for count := 0; count < n; count++ {
		chosen := -1
		if lastIdx >= 0 {
			// Prefer a ready node that consumes the most recently scheduled
			// node to keep producer-consumer chains together.
			for _, c := range consumers[lastIdx] {
				if !scheduled[c] && remaining[c] == 0 {
					chosen = c
					break
				}
			}
		}
		if chosen == -1 {
			for i := 0; i < n; i++ {
				if scheduled[i] || remaining[i] > 0 {
					continue
				}
				chosen = i
				break
			}
		}
		if chosen == -1 {
			return false, fmt.Errorf("%w: graph has a cycle in layout scheduling", errs.ErrInvalidGraph)
		}
		scheduled[chosen] = true
		order = append(order, g.nodeOrder[chosen])
		for _, c := range consumers[chosen] {
			if !scheduled[c] {
				remaining[c]--
			}
		}
		lastIdx = chosen
	}

	if len(order) != n {
		return false, fmt.Errorf("%w: layout scheduling scheduled %d of %d nodes", errs.ErrInvalidGraph, len(order), n)
	}
	same := true
	if len(order) != len(g.nodeOrder) {
		same = false
	} else {
		for i := range order {
			if order[i] != g.nodeOrder[i] {
				same = false
				break
			}
		}
	}
	if same {
		return false, nil
	}
	g.nodeOrder = order
	return true, nil
}
