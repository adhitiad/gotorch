// Package compiler defines the typed graph intermediate representation (IR)
// for P7. A Graph is a directed acyclic graph of computation nodes and typed
// values. Every node and value has a stable, immutable identity assigned at
// creation time and never reused.
package compiler

import (
	"fmt"
	"sort"
	"sync/atomic"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

const maxGraphID = int64(^uint64(0) >> 1)

// IRVersion is the current compiler graph IR schema version. It must be bumped
// when serialized/compatible IR semantics change.
const IRVersion = 1

// AttrSideEffect marks a node as having side effects. Such nodes must not be
// removed or reordered by optimization passes.
const AttrSideEffect = "side_effect"

var nextGraphID atomic.Int64

func newGraphID() GraphID {
	for {
		current := nextGraphID.Load()
		if current >= maxGraphID {
			return GraphID(maxGraphID)
		}
		next := current + 1
		if nextGraphID.CompareAndSwap(current, next) {
			return GraphID(next)
		}
	}
}

// NodeID is a stable, immutable identity for a graph node.
type NodeID int64

// ValueID is a stable, immutable identity for a graph value.
type ValueID int64

// GraphID is a stable, immutable identity for a graph.
type GraphID int64

// OpType classifies the kind of operation a node performs.
type OpType string

// Supported operation types. Additional operations can be added by later
// phases without changing the IR identity model.
const (
	OpPlaceholder OpType = "placeholder" // graph input, value supplied at execution
	OpConstant    OpType = "constant"    // constant value embedded in the graph
	OpAdd         OpType = "add"         // element-wise addition
	OpMul         OpType = "mul"         // element-wise multiplication
	OpMatMul      OpType = "matmul"      // matrix multiplication
	OpRelu        OpType = "relu"        // rectified linear unit
	OpOutput      OpType = "output"      // graph output marker
)

// Value is a typed, shaped tensor value flowing between graph nodes.
type Value struct {
	ID     ValueID
	DType  dtype.DType
	Shape  []int64
	From   *Node              // node that produces this value; nil for placeholder inputs
	Device accelerator.Device // explicit device placement for execution
	// AliasConstraint marks values that must not be reused or overwritten by
	// compiler-owned storage while live (views, shared tensors, externally
	// owned memory). Values with a producer that set this flag keep the
	// constraint; placeholder inputs (From == nil) are always externally owned
	// and therefore never reusable by the compiler allocator.
	AliasConstraint bool
}

// Node is a computation node in the graph.
type Node struct {
	ID      NodeID
	Op      OpType
	Inputs  []*Value
	Outputs []*Value
	Attrs   map[string]any
}

// Graph is a directed acyclic graph of computation nodes and typed values.
// Nodes and values are assigned stable identities at creation and never
// removed or reused. The graph is safe for concurrent read after construction.
type Graph struct {
	graphID        GraphID
	irVersion      int
	name           string
	nodes          map[NodeID]*Node
	values         map[ValueID]*Value
	nodeOrder      []NodeID
	valueOrder     []ValueID
	constantValues map[ValueID][]float64
	nextNodeID     NodeID
	nextValueID    ValueID
}

func (g *Graph) GraphID() GraphID {
	if g == nil {
		return 0
	}
	return g.graphID
}

// IRVersion returns the graph IR schema version this graph conforms to.
// Graphs created in memory always use the current package IRVersion; the
// accessor makes the contract explicit for diagnostics, cache keys, and any
// future deserialization path. A nil graph reports 0.
func (g *Graph) IRVersion() int {
	if g == nil {
		return 0
	}
	return g.irVersion
}

// Clone returns a deep copy of g. The clone shares no mutable state with g:
// values, nodes, orders, attributes, and constant values are all copied. Node
// and value IDs are preserved so references remain valid within the clone.
//
// Clone is used to preserve the eager/reference (unoptimized) graph before
// running an optimization pipeline, enabling correctness comparison between
// the reference and compiled execution paths.
func (g *Graph) Clone() (*Graph, error) {
	if g == nil {
		return nil, fmt.Errorf("%w: nil graph", errs.ErrInvalidArgument)
	}
	clone := &Graph{
		graphID:     g.graphID,
		irVersion:   g.irVersion,
		name:        g.name,
		nodes:       make(map[NodeID]*Node, len(g.nodes)),
		values:      make(map[ValueID]*Value, len(g.values)),
		nodeOrder:   append([]NodeID(nil), g.nodeOrder...),
		valueOrder:  append([]ValueID(nil), g.valueOrder...),
		nextNodeID:  g.nextNodeID,
		nextValueID: g.nextValueID,
	}
	if g.constantValues != nil {
		clone.constantValues = make(map[ValueID][]float64, len(g.constantValues))
		for id, data := range g.constantValues {
			clone.constantValues[id] = append([]float64(nil), data...)
		}
	}
	for _, v := range g.values {
		cv := &Value{
			ID:     v.ID,
			DType:  v.DType,
			Shape:  append([]int64(nil), v.Shape...),
			Device: v.Device,
			From:   nil,
		}
		cv.AliasConstraint = v.AliasConstraint
		clone.values[v.ID] = cv
	}
	for _, n := range g.nodes {
		cn := &Node{
			ID:      n.ID,
			Op:      n.Op,
			Inputs:  nil,
			Outputs: nil,
			Attrs:   make(map[string]any, len(n.Attrs)),
		}
		for k, val := range n.Attrs {
			cn.Attrs[k] = val
		}
		clone.nodes[n.ID] = cn
	}
	for _, n := range g.nodes {
		cn := clone.nodes[n.ID]
		cn.Inputs = make([]*Value, 0, len(n.Inputs))
		for _, in := range n.Inputs {
			cn.Inputs = append(cn.Inputs, clone.values[in.ID])
		}
		cn.Outputs = make([]*Value, 0, len(n.Outputs))
		for _, out := range n.Outputs {
			cv := clone.values[out.ID]
			cn.Outputs = append(cn.Outputs, cv)
			cv.From = cn
		}
	}
	return clone, nil
}

// NewGraph creates an empty graph with the given name. Graph IDs are assigned
// per process; zero is reserved for a nil graph.
func NewGraph(name string) *Graph {
	return &Graph{
		graphID:     newGraphID(),
		irVersion:   IRVersion,
		name:        name,
		nodes:       make(map[NodeID]*Node),
		values:      make(map[ValueID]*Value),
		nodeOrder:   nil,
		valueOrder:  nil,
		nextNodeID:  1,
		nextValueID: 1,
	}
}

// Name returns the graph name.
func (g *Graph) Name() string {
	return g.name
}

// AddValue creates and registers a new typed value in the graph. The value is
// not produced by any node until From is set by AddNode.
func (g *Graph) AddValue(dType dtype.DType, shape []int64) (*Value, error) {
	if dType == dtype.Invalid {
		return nil, fmt.Errorf("%w: value %d has invalid dtype", errs.ErrInvalidArgument, g.nextValueID)
	}
	if len(shape) == 0 {
		return nil, fmt.Errorf("%w: value %d must have non-empty shape", errs.ErrInvalidArgument, g.nextValueID)
	}
	for _, dim := range shape {
		if dim < 0 {
			return nil, fmt.Errorf("%w: value %d has dynamic/negative dimension %d; dynamic shape not supported", errs.ErrInvalidArgument, g.nextValueID, dim)
		}
	}
	if _, err := valueNumel(shape); err != nil {
		return nil, fmt.Errorf("%w: value %d: %v", errs.ErrInvalidArgument, g.nextValueID, err)
	}
	return g.addValueUnchecked(dType, shape), nil
}

// addValueUnchecked registers a value without validating dtype/shape. Used for
// node outputs whose type/shape is inferred later (P07-003).
func (g *Graph) addValueUnchecked(dType dtype.DType, shape []int64) *Value {
	v := &Value{
		ID:     g.nextValueID,
		DType:  dType,
		Shape:  append([]int64(nil), shape...),
		Device: accelerator.Device{Kind: accelerator.DeviceKindCPU, ID: "cpu:0"},
	}
	g.values[v.ID] = v
	g.valueOrder = append(g.valueOrder, v.ID)
	g.nextValueID++
	return v
}

// SetAliasConstraint marks a value as alias-constrained: its storage must not
// be reused or overwritten by compiler-owned buffers while the value is live
// (views, shared tensors, externally owned memory). Placeholder inputs
// (From == nil) are always externally owned and effectively alias-constrained.
func (g *Graph) SetAliasConstraint(id ValueID, constrained bool) error {
	v, ok := g.values[id]
	if !ok {
		return fmt.Errorf("%w: value %d not found", errs.ErrValueNotFound, id)
	}
	v.AliasConstraint = constrained
	return nil
}

// AddNode creates and registers a new computation node with the given op and
// inputs. Output values are created automatically, one per declared output.
func (g *Graph) AddNode(op OpType, inputs ...*Value) (*Node, error) {
	if op == "" {
		return nil, fmt.Errorf("%w: node %d has empty op type", errs.ErrInvalidArgument, g.nextNodeID)
	}
	for _, in := range inputs {
		if in == nil {
			return nil, fmt.Errorf("%w: node %d has nil input", errs.ErrInvalidArgument, g.nextNodeID)
		}
		registered, ok := g.values[in.ID]
		if !ok || registered != in {
			return nil, fmt.Errorf("%w: node %d references unknown value %d", errs.ErrValueNotFound, g.nextNodeID, in.ID)
		}
		if in.From != nil && in.From.ID == g.nextNodeID {
			return nil, fmt.Errorf("%w: node %d would form a self-cycle via value %d", errs.ErrGraphCycle, g.nextNodeID, in.ID)
		}
	}
	if err := validateNodeArity(op, inputs); err != nil {
		return nil, err
	}
	n := &Node{
		ID:      g.nextNodeID,
		Op:      op,
		Inputs:  append([]*Value(nil), inputs...),
		Outputs: nil,
		Attrs:   make(map[string]any),
	}
	// Create one output value per node. The output shape/dtype is unknown at
	// graph construction time; inference fills it in later (P07-003).
	out := g.addValueUnchecked(dtype.Invalid, nil)
	n.Outputs = []*Value{out}
	out.From = n
	g.nodes[n.ID] = n
	g.nodeOrder = append(g.nodeOrder, n.ID)
	g.nextNodeID++
	return n, nil
}

// Node returns the node with the given ID, or false if not found.
func (g *Graph) Node(id NodeID) (*Node, bool) {
	n, ok := g.nodes[id]
	return n, ok
}

// Value returns the value with the given ID, or false if not found.
func (g *Graph) Value(id ValueID) (*Value, bool) {
	v, ok := g.values[id]
	return v, ok
}

// Len returns the number of nodes in the graph.
func (g *Graph) Len() int {
	return len(g.nodes)
}

// ValueLen returns the number of values in the graph.
func (g *Graph) ValueLen() int {
	return len(g.values)
}

// Nodes returns all nodes in insertion order.
func (g *Graph) Nodes() []*Node {
	out := make([]*Node, 0, len(g.nodeOrder))
	for _, id := range g.nodeOrder {
		out = append(out, g.nodes[id])
	}
	return out
}

// Values returns all values in insertion order.
func (g *Graph) Values() []*Value {
	out := make([]*Value, 0, len(g.valueOrder))
	for _, id := range g.valueOrder {
		out = append(out, g.values[id])
	}
	return out
}

func nodeProducesValue(n *Node, value *Value) bool {
	for _, out := range n.Outputs {
		if out == value {
			return true
		}
	}
	return false
}

// Validate checks graph consistency: all node inputs reference existing
// values, all values are produced by at most one node, value shapes/dtypes are
// safe (no negative dims, no numel overflow), and the graph is a DAG (no cycles).
// Errors include node/operator IDs and never include tensor data.
func (g *Graph) Validate() error {
	if g == nil {
		return fmt.Errorf("%w: nil graph", errs.ErrInvalidArgument)
	}
	if len(g.nodeOrder) != len(g.nodes) {
		return errs.ErrDuplicateNodeID
	}
	if len(g.valueOrder) != len(g.values) {
		return errs.ErrDuplicateValueID
	}
	for _, v := range g.Values() {
		if err := validateValueShape(v); err != nil {
			return err
		}
	}
	for _, n := range g.Nodes() {
		if n == nil {
			return fmt.Errorf("%w: graph contains a nil node", errs.ErrInvalidGraph)
		}
		if n.Op == "" {
			return fmt.Errorf("%w: node %d has empty op type", errs.ErrInvalidArgument, n.ID)
		}
		for _, in := range n.Inputs {
			if in == nil {
				return fmt.Errorf("%w: node %d (%s) has nil input", errs.ErrInvalidGraph, n.ID, n.Op)
			}
			registered, ok := g.values[in.ID]
			if !ok || registered != in {
				return fmt.Errorf("%w: node %d (%s) input %d references unknown value", errs.ErrInvalidArgument, n.ID, n.Op, in.ID)
			}
		}
		if len(n.Outputs) == 0 {
			return fmt.Errorf("%w: node %d (%s) has no outputs", errs.ErrInvalidGraph, n.ID, n.Op)
		}
		for _, out := range n.Outputs {
			if out == nil {
				return fmt.Errorf("%w: node %d (%s) has nil output", errs.ErrInvalidGraph, n.ID, n.Op)
			}
			if registered, ok := g.values[out.ID]; !ok || registered != out {
				return fmt.Errorf("%w: node %d (%s) output %d is not registered", errs.ErrInvalidGraph, n.ID, n.Op, out.ID)
			}
		}
	}
	produced := make(map[ValueID]NodeID)
	for _, n := range g.Nodes() {
		for _, out := range n.Outputs {
			if prev, ok := produced[out.ID]; ok {
				return fmt.Errorf("%w: value %d produced by both node %d and node %d", errs.ErrInvalidGraph, out.ID, prev, n.ID)
			}
			produced[out.ID] = n.ID
		}
	}
	state := make(map[NodeID]int, len(g.nodes))
	var visit func(n *Node) error
	visit = func(n *Node) error {
		state[n.ID] = 1
		for _, in := range n.Inputs {
			if in.From == nil {
				continue
			}
			producer, ok := g.nodes[in.From.ID]
			if !ok || producer != in.From {
				return fmt.Errorf("%w: node %d (%s) input %d references unknown producer %d", errs.ErrInvalidGraph, n.ID, n.Op, in.ID, in.From.ID)
			}
			switch state[in.From.ID] {
			case 1:
				return fmt.Errorf("%w: cycle detected through node %d (%s)", errs.ErrGraphCycle, in.From.ID, in.From.Op)
			case 0:
				if err := visit(in.From); err != nil {
					return err
				}
			}
			if !nodeProducesValue(producer, in) {
				return fmt.Errorf("%w: node %d (%s) input %d references unknown producer %d", errs.ErrInvalidGraph, n.ID, n.Op, in.ID, in.From.ID)
			}
		}
		state[n.ID] = 2
		return nil
	}
	for _, n := range g.Nodes() {
		if state[n.ID] == 0 {
			if err := visit(n); err != nil {
				return err
			}
		}
	}
	return nil
}

// SortedNodeIDs returns node IDs in insertion order (deterministic).
func (g *Graph) SortedNodeIDs() []NodeID {
	out := make([]NodeID, 0, len(g.nodeOrder))
	out = append(out, g.nodeOrder...)
	sort.Slice(out, func(i, j int) bool { return out[i] < out[j] })
	return out
}

// SortedValueIDs returns value IDs in insertion order (deterministic).
func (g *Graph) SortedValueIDs() []ValueID {
	out := make([]ValueID, 0, len(g.valueOrder))
	out = append(out, g.valueOrder...)
	sort.Slice(out, func(i, j int) bool { return out[i] < out[j] })
	return out
}

// valueNumel returns the number of elements for a shape, checking overflow.
func valueNumel(shape []int64) (int64, error) {
	n := int64(1)
	for _, d := range shape {
		if d < 0 {
			return 0, fmt.Errorf("%w: negative dimension %d", errs.ErrInvalidShape, d)
		}
		if d == 0 {
			n = 0
			continue
		}
		if n > 0 && d > (1<<63-1)/n {
			return 0, fmt.Errorf("%w: shape %v overflows int64 element count", errs.ErrShapeOverflow, shape)
		}
		n *= d
	}
	return n, nil
}

// validateValueShape checks dtype/shape basics and overflow for a value.
func validateValueShape(v *Value) error {
	if v == nil {
		return fmt.Errorf("%w: nil value", errs.ErrInvalidGraph)
	}
	if v.DType != dtype.Invalid {
		if _, err := v.DType.Size(); err != nil {
			return fmt.Errorf("%w: value %d has invalid dtype %v", errs.ErrInvalidArgument, v.ID, v.DType)
		}
	}
	for _, d := range v.Shape {
		if d < 0 {
			return fmt.Errorf("%w: value %d has negative dimension %d", errs.ErrInvalidShape, v.ID, d)
		}
	}
	if len(v.Shape) > 0 {
		if _, err := valueNumel(v.Shape); err != nil {
			return fmt.Errorf("%w: value %d: %v", errs.ErrInvalidShape, v.ID, err)
		}
	}
	return nil
}
