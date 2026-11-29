// Package compiler defines the typed graph intermediate representation (IR)
// for P7. This file implements operation fusion with explicit legality rules.
// Fusion combines adjacent nodes into a single fused node when the fusion is
// legal and beneficial, reducing execution overhead.
package compiler

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
)

// FusedOpType is the type of a fused operation.
type FusedOpType string

// Supported fused operation types.
const (
	// FusedAddRelu fuses Add followed by Relu: relu(a + b)
	FusedAddRelu FusedOpType = "fused_add_relu"
	// FusedMulAdd fuses Mul followed by Add: (a * b) + c
	FusedMulAdd FusedOpType = "fused_mul_add"
	// FusedAddAdd fuses Add followed by Add: (a + b) + c
	FusedAddAdd FusedOpType = "fused_add_add"
	// FusedMulMul fuses Mul followed by Mul: (a * b) * c
	FusedMulMul FusedOpType = "fused_mul_mul"
)

// FusedOp is a fused operation that combines two or more original ops.
type FusedOp struct {
	Type   FusedOpType
	Ops    []OpType // original ops in order
	Inputs []*Value // original input values
}

// CanFuse reports whether op2 can be fused immediately after op1.
// Legal fusion rules:
//   - Add + Relu: relu(a + b) — output of Add is only consumed by Relu
//   - Mul + Add: (a * b) + c — output of Mul is only consumed by Add
//   - Add + Add: (a + b) + c — output of first Add is only consumed by second Add
//   - Mul + Mul: (a * b) * c — output of first Mul is only consumed by second Mul
func CanFuse(op1, op2 OpType) bool {
	switch op1 {
	case OpAdd:
		return op2 == OpRelu || op2 == OpAdd
	case OpMul:
		return op2 == OpAdd || op2 == OpMul
	case OpRelu, OpOutput, OpPlaceholder, OpConstant:
		return false
	default:
		return false
	}
}

// CanFuseNode reports whether node2 can be fused immediately after node1.
// A fusion is legal only if:
//   - CanFuse(op1, op2) returns true
//   - The output of node1 is consumed only by node2
//   - node1 and node2 have compatible dtypes
func CanFuseNode(g *Graph, n1, n2 *Node) bool {
	if n1 == nil || n2 == nil {
		return false
	}
	if !CanFuse(n1.Op, n2.Op) {
		return false
	}

	// Check that n1's output is consumed only by n2
	consumerCount := 0
	for _, consumer := range g.Nodes() {
		for _, in := range consumer.Inputs {
			if in.ID == n1.Outputs[0].ID {
				consumerCount++
				if consumer.ID != n2.ID {
					return false // output is consumed by another node
				}
			}
		}
	}
	if consumerCount != 1 {
		return false // output is not consumed by anyone
	}

	// Check dtype compatibility
	if n1.Outputs[0].DType != n2.Inputs[0].DType {
		return false
	}

	return true
}

// FuseNodes fuses node2 into node1, creating a fused node that replaces both.
// The fused node takes the inputs of node1 and produces the output of node2.
// Both original nodes are removed from the graph.
func (g *Graph) FuseNodes(n1, n2 *Node) (*Node, error) {
	if !CanFuseNode(g, n1, n2) {
		var n1ID, n2ID NodeID
		var n1Op, n2Op OpType
		if n1 != nil {
			n1ID = n1.ID
			n1Op = n1.Op
		}
		if n2 != nil {
			n2ID = n2.ID
			n2Op = n2.Op
		}
		return nil, fmt.Errorf("%w: cannot fuse node %d (%s) into node %d (%s)", errs.ErrInvalidArgument, n1ID, n1Op, n2ID, n2Op)
	}

	fusedOp := fusedOpType(n1.Op, n2.Op)
	if fusedOp == "" {
		return nil, fmt.Errorf("%w: no fused op for %s + %s", errs.ErrInvalidArgument, n1.Op, n2.Op)
	}

	// Create fused node with inputs from n1
	fused := &Node{
		ID:      g.nextNodeID,
		Op:      OpType(fusedOp),
		Inputs:  append([]*Value(nil), n1.Inputs...),
		Outputs: []*Value{n2.Outputs[0]},
		Attrs: map[string]any{
			"fused_ops": []OpType{n1.Op, n2.Op},
		},
	}

	// Replace n2's output with fused node's output
	fused.Outputs[0].From = fused

	// Update consumers of n2's output to point to fused
	for _, consumer := range g.Nodes() {
		for i, in := range consumer.Inputs {
			if in.ID == n2.Outputs[0].ID {
				consumer.Inputs[i] = fused.Outputs[0]
			}
		}
	}

	// Remove n1 and n2 from graph
	delete(g.nodes, n1.ID)
	delete(g.nodes, n2.ID)
	newNodeOrder := make([]NodeID, 0, len(g.nodeOrder)-2)
	for _, id := range g.nodeOrder {
		if id != n1.ID && id != n2.ID {
			newNodeOrder = append(newNodeOrder, id)
		}
	}
	g.nodeOrder = newNodeOrder

	// Remove n1's output value (no longer needed)
	delete(g.values, n1.Outputs[0].ID)
	newValueOrder := make([]ValueID, 0, len(g.valueOrder)-1)
	for _, id := range g.valueOrder {
		if id != n1.Outputs[0].ID {
			newValueOrder = append(newValueOrder, id)
		}
	}
	g.valueOrder = newValueOrder
	if g.constantValues != nil {
		delete(g.constantValues, n1.Outputs[0].ID)
	}

	// Add fused node at n1's original position to maintain topological order.
	// The fused node takes n1's inputs and produces n2's output, so it must
	// execute before any consumer of n2's output (e.g. OpOutput).
	fusedPos := len(g.nodeOrder)
	for i, id := range g.nodeOrder {
		if id > n1.ID {
			fusedPos = i
			break
		}
	}
	newNodeOrder = make([]NodeID, 0, len(g.nodeOrder)+1)
	newNodeOrder = append(newNodeOrder, g.nodeOrder[:fusedPos]...)
	newNodeOrder = append(newNodeOrder, fused.ID)
	newNodeOrder = append(newNodeOrder, g.nodeOrder[fusedPos:]...)
	g.nodeOrder = newNodeOrder

	// Add fused node
	g.nodes[fused.ID] = fused
	g.nextNodeID++

	return fused, nil
}

// fusedOpType returns the fused op type for a pair of ops, or "" if not fusible.
func fusedOpType(op1, op2 OpType) string {
	switch op1 {
	case OpAdd:
		if op2 == OpRelu {
			return string(FusedAddRelu)
		}
		if op2 == OpAdd {
			return string(FusedAddAdd)
		}
	case OpMul:
		if op2 == OpAdd {
			return string(FusedMulAdd)
		}
		if op2 == OpMul {
			return string(FusedMulMul)
		}
	}
	return ""
}

// FuseGraph applies fusion repeatedly until no more fusions are possible.
// It returns the number of fusions performed.
func FuseGraph(g *Graph) (int, error) {
	if g == nil {
		return 0, fmt.Errorf("%w: nil graph", errs.ErrInvalidArgument)
	}
	if err := g.ValidateWithArity(); err != nil {
		return 0, err
	}

	fusedCount := 0
	changed := true
	for changed {
		changed = false
		for _, n1 := range g.Nodes() {
			for _, n2 := range g.Nodes() {
				if n1.ID == n2.ID {
					continue
				}
				if CanFuseNode(g, n1, n2) {
					_, err := g.FuseNodes(n1, n2)
					if err != nil {
						return 0, fmt.Errorf("%w: fuse %d -> %d: %w", errs.ErrInvalidArgument, n1.ID, n2.ID, err)
					}
					fusedCount++
					changed = true
					break // restart scan since graph changed
				}
			}
			if changed {
				break
			}
		}
	}
	return fusedCount, nil
}
