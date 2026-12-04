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
	// FusedMatMulRelu fuses MatMul followed by Relu: relu(a @ b)
	FusedMatMulRelu FusedOpType = "fused_matmul_relu"
	// FusedElementwiseChain fuses a chain of elementwise ops
	FusedElementwiseChain FusedOpType = "fused_elementwise_chain"
)

// FusedOp is a fused operation that combines two or more original ops.
type FusedOp struct {
	Type   FusedOpType
	Ops    []OpType // original ops in order
	Inputs []*Value // original input values
}

// FusionKind classifies an operator for fusion boundary decisions.
type FusionKind uint8

const (
	// FusionKindElementwise is a pure elementwise op that can be freely fused.
	FusionKindElementwise FusionKind = iota
	// FusionKindActivation is an activation op that can follow elementwise/linear.
	FusionKindActivation
	// FusionKindLinear is a linear op (matmul) that can be followed by activation.
	FusionKindLinear
	// FusionKindReduction is a reduction op (sum, mean) that is a fusion boundary.
	FusionKindReduction
	// FusionKindTranspose is a layout-changing op that is a fusion boundary.
	FusionKindTranspose
	// FusionKindSync is a synchronization op that is a fusion boundary.
	FusionKindSync
	// FusionKindUnknown is an op with no defined fusion kind.
	FusionKindUnknown
)

// FusionKindOf returns the fusion classification for an operator.
func FusionKindOf(op OpType) FusionKind {
	switch op {
	case OpAdd, OpMul:
		return FusionKindElementwise
	case OpRelu:
		return FusionKindActivation
	case OpMatMul:
		return FusionKindLinear
	case OpOutput, OpPlaceholder, OpConstant:
		return FusionKindUnknown
	default:
		return FusionKindUnknown
	}
}

// IsFusionBoundary reports whether op is an op that must not be fused across.
// Reduction, transpose, memory alias, and synchronization ops are boundaries:
// their semantics depend on full tensor layout or cross-element communication,
// so fusing them with adjacent ops would change observable behavior.
func IsFusionBoundary(op OpType) bool {
	switch op {
	case OpRelu:
		return false
	case OpMatMul:
		return false
	case OpAdd, OpMul:
		return false
	default:
		return true
	}
}

// CanFuse reports whether op2 can be fused immediately after op1.
// Legal fusion rules:
//   - Add + Relu: relu(a + b) — output of Add is only consumed by Relu
//   - Mul + Add: (a * b) + c — output of Mul is only consumed by Add
//   - Add + Add: (a + b) + c — output of first Add is only consumed by second Add
//   - Mul + Mul: (a * b) * c — output of first Mul is only consumed by second Mul
//   - MatMul + Relu: relu(a @ b) — activation after linear
//
// Fusion never crosses a fusion boundary (reduction, transpose, sync).
func CanFuse(op1, op2 OpType) bool {
	if IsFusionBoundary(op1) || IsFusionBoundary(op2) {
		return false
	}
	switch op1 {
	case OpAdd:
		return op2 == OpRelu || op2 == OpAdd || op2 == OpMul
	case OpMul:
		return op2 == OpAdd || op2 == OpMul
	case OpMatMul:
		return op2 == OpRelu
	case OpRelu, OpOutput, OpPlaceholder, OpConstant:
		return false
	default:
		return false
	}
}

// CanFuseNode reports whether node2 can be fused immediately after node1.
// A fusion is legal only if:
//   - CanFuse(op1, op2) returns true
//   - Neither node has side effects
//   - The output of node1 is consumed only by node2
//   - node1 and node2 have compatible dtypes
func CanFuseNode(g *Graph, n1, n2 *Node) bool {
	if g == nil || n1 == nil || n2 == nil {
		return false
	}
	// Both nodes must belong to this graph and have the single-output shape
	// fusion assumes. Foreign or malformed nodes are rejected, not trusted.
	if g.nodes[n1.ID] != n1 || g.nodes[n2.ID] != n2 {
		return false
	}
	if len(n1.Outputs) != 1 || len(n2.Inputs) == 0 || len(n2.Outputs) != 1 {
		return false
	}
	if !CanFuse(n1.Op, n2.Op) {
		return false
	}
	// Side-effect nodes must not be fused.
	if nodeHasSideEffect(n1) || nodeHasSideEffect(n2) {
		return false
	}

	// Check that n1's output is consumed only by n2.
	n1OutID := n1.Outputs[0].ID
	consumerCount := 0
	for _, consumer := range g.Nodes() {
		for _, in := range consumer.Inputs {
			if in.ID == n1OutID {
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

	// Check dtype compatibility on the input that actually carries n1's output.
	for _, in := range n2.Inputs {
		if in.ID != n1OutID {
			continue
		}
		if in.DType != n1.Outputs[0].DType {
			return false
		}
		return true
	}
	return false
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

	// Build fused inputs: n1's inputs plus n2's inputs that are not n1's output.
	// n1's output is consumed only by n2 (checked by CanFuseNode), so it is an
	// internal intermediate value and not exposed as a fused input.
	fusedInputs := append([]*Value(nil), n1.Inputs...)
	n1OutID := n1.Outputs[0].ID
	for _, in := range n2.Inputs {
		if in.ID != n1OutID {
			fusedInputs = append(fusedInputs, in)
		}
	}
	fusedOut := n2.Outputs[0]

	// Compute the insertion position from real dependencies, not node IDs:
	// the fused node must come after every producer of its inputs and before
	// every consumer of its output. ID-based placement is wrong after earlier
	// fusions, whose new IDs no longer reflect topological position.
	remaining := make([]NodeID, 0, len(g.nodeOrder)-2)
	for _, id := range g.nodeOrder {
		if id != n1.ID && id != n2.ID {
			remaining = append(remaining, id)
		}
	}
	pos := make(map[NodeID]int, len(remaining))
	for i, id := range remaining {
		pos[id] = i
	}
	lastProducer := -1
	for _, in := range fusedInputs {
		if in.From == nil {
			continue
		}
		if in.From.ID == n1.ID || in.From.ID == n2.ID {
			return nil, fmt.Errorf("%w: fused input %d is produced by a fused node", errs.ErrInvalidGraph, in.ID)
		}
		if p, ok := pos[in.From.ID]; ok && p > lastProducer {
			lastProducer = p
		}
	}
	firstConsumer := len(remaining)
	for i, id := range remaining {
		node := g.nodes[id]
		for _, in := range node.Inputs {
			if in.ID == fusedOut.ID {
				firstConsumer = i
				break
			}
		}
		if firstConsumer != len(remaining) {
			break
		}
	}
	if lastProducer >= firstConsumer {
		return nil, fmt.Errorf("%w: cannot place fused node %d after producers and before consumers", errs.ErrInvalidGraph, n1.ID)
	}

	// Create fused node.
	fused := &Node{
		ID:      g.nextNodeID,
		Op:      OpType(fusedOp),
		Inputs:  fusedInputs,
		Outputs: []*Value{fusedOut},
		Attrs: map[string]any{
			"fused_ops": []OpType{n1.Op, n2.Op},
		},
	}
	fusedOut.From = fused

	// Update consumers of n2's output to point to fused.
	for _, consumer := range g.Nodes() {
		for i, in := range consumer.Inputs {
			if in.ID == fusedOut.ID {
				consumer.Inputs[i] = fusedOut
			}
		}
	}

	// Remove n1 and n2 from the graph and insert the fused node at the
	// dependency-derived position.
	delete(g.nodes, n1.ID)
	delete(g.nodes, n2.ID)
	removeValue(g, n1OutID)
	remaining = append(remaining, 0)
	copy(remaining[firstConsumer+1:], remaining[firstConsumer:])
	remaining[firstConsumer] = fused.ID
	g.nodeOrder = remaining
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
		if op2 == OpMul {
			return string(FusedElementwiseChain)
		}
	case OpMul:
		if op2 == OpAdd {
			return string(FusedMulAdd)
		}
		if op2 == OpMul {
			return string(FusedMulMul)
		}
	case OpMatMul:
		if op2 == OpRelu {
			return string(FusedMatMulRelu)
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
						return fusedCount, fmt.Errorf("%w: fuse %d -> %d: %w", errs.ErrInvalidArgument, n1.ID, n2.ID, err)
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
	if err := g.ValidateWithArity(); err != nil {
		return fusedCount, err
	}
	return fusedCount, nil
}
