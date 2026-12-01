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

// NewGraph creates an empty graph with the given name. Graph IDs are assigned
// per process; zero is reserved for a nil graph.
func NewGraph(name string) *Graph {
	return &Graph{
		graphID:     newGraphID(),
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
			return nil, fmt.Errorf("%w: value %d has negative dimension %d", errs.ErrInvalidArgument, g.nextValueID, dim)
		}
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
// values, all values are produced by at most one node, and the graph is a
// DAG (no cycles).
func (g *Graph) Validate() error {
	if g == nil {
		return fmt.Errorf("%w: nil graph", errs.ErrInvalidArgument)
	}
	// Check for duplicate IDs in insertion order.
	if len(g.nodeOrder) != len(g.nodes) {
		return errs.ErrDuplicateNodeID
	}
	if len(g.valueOrder) != len(g.values) {
		return errs.ErrDuplicateValueID
	}
	// Check inputs reference existing values.
	for _, n := range g.Nodes() {
		if n == nil {
			return fmt.Errorf("%w: graph contains a nil node", errs.ErrInvalidGraph)
		}
		for _, in := range n.Inputs {
			if in == nil {
				return fmt.Errorf("%w: node %d has nil input", errs.ErrInvalidGraph, n.ID)
			}
			registered, ok := g.values[in.ID]
			if !ok || registered != in {
				return fmt.Errorf("%w: node %d input %d references unknown value", errs.ErrInvalidArgument, n.ID, in.ID)
			}
		}
	}
	// Check each value is produced by at most one node.
	produced := make(map[ValueID]NodeID)
	for _, n := range g.Nodes() {
		for _, out := range n.Outputs {
			if out == nil {
				return fmt.Errorf("%w: node %d has nil output", errs.ErrInvalidGraph, n.ID)
			}
			if registered, ok := g.values[out.ID]; !ok || registered != out {
				return fmt.Errorf("%w: node %d output %d is not registered", errs.ErrInvalidGraph, n.ID, out.ID)
			}
			if prev, ok := produced[out.ID]; ok {
				return fmt.Errorf("%w: value %d produced by both node %d and node %d", errs.ErrInvalidGraph, out.ID, prev, n.ID)
			}
			produced[out.ID] = n.ID
		}
	}
	// Detect cycles via DFS.
	// state: 0=unvisited, 1=visiting, 2=visited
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
				return fmt.Errorf("%w: node %d input %d references unknown producer %d", errs.ErrInvalidGraph, n.ID, in.ID, in.From.ID)
			}
			switch state[in.From.ID] {
			case 1:
				return fmt.Errorf("%w: cycle detected through node %d", errs.ErrGraphCycle, in.From.ID)
			case 0:
				if err := visit(in.From); err != nil {
					return err
				}
			}
			if !nodeProducesValue(producer, in) {
				return fmt.Errorf("%w: node %d input %d references unknown producer %d", errs.ErrInvalidGraph, n.ID, in.ID, in.From.ID)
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
