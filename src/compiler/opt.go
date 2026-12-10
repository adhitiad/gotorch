// Package compiler defines the typed graph intermediate representation (IR)
// for P7. This file implements constant folding and dead-code elimination.
package compiler

import (
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

// constantValueKey is the attribute key for constant node values.
const constantValueKey = "_constant_value"

// SetConstantValue associates a constant float64 slice with a graph value.
func (g *Graph) SetConstantValue(id ValueID, data []float64) error {
	if _, ok := g.values[id]; !ok {
		return fmt.Errorf("%w: value %d not found", errs.ErrValueNotFound, id)
	}
	if g.constantValues == nil {
		g.constantValues = make(map[ValueID][]float64)
	}
	g.constantValues[id] = append([]float64(nil), data...)
	return nil
}

// GetConstantValue returns the constant value for a graph value, if any.
func (g *Graph) GetConstantValue(id ValueID) ([]float64, bool) {
	if g.constantValues == nil {
		return nil, false
	}
	data, ok := g.constantValues[id]
	if !ok {
		return nil, false
	}
	return append([]float64(nil), data...), true
}

// HasConstantValue reports whether a graph value has a known constant value.
func (g *Graph) HasConstantValue(id ValueID) bool {
	_, ok := g.GetConstantValue(id)
	return ok
}

// ConstantFold folds constant operations: if all inputs to a node are constant
// values, the node is replaced with a constant node containing the computed
// result. The fold is repeated until no further changes occur, enabling
// chained folding (folding node A produces a constant that enables folding
// node B).
//
// Precision and overflow rules:
//   - All arithmetic is performed in float64 using IEEE 754 semantics.
//   - Overflow in add/mul produces ±Inf per IEEE 754; there is no silent
//     integer-style wraparound because the IR is floating-point only.
//   - Folding is deterministic for a given graph and input constants.
//   - Side-effect nodes, OpOutput, OpPlaceholder, fused ops, and non-float
//     outputs are never folded.
//   - Constant data length must match the input shape; mismatches are errors.
//   - The replacement constant node takes the folded node's position, keeping
//     node order topological for downstream planning.
//   - Errors include node/operator/value IDs and never include tensor data.
func ConstantFold(g *Graph) error {
	backup := snapshotGraph(g)
	if _, err := constantFold(g); err != nil {
		_ = restoreGraph(g, backup)
		return err
	}
	return nil
}

// constantFold implements ConstantFold and returns the number of folded nodes.
func constantFold(g *Graph) (int, error) {
	return constantFoldWithLimit(g, defaultFixpointBound(g))
}

// constantFoldWithLimit menjalankan constant folding dengan batas scan
// fixpoint deterministik. Setiap scan melipat paling banyak satu node; scan
// yang melebihi limit mengembalikan error eksplisit alih-alih berputar tanpa
// batas pada graph yang tidak konvergen.
func constantFoldWithLimit(g *Graph, limit int) (int, error) {
	if g == nil {
		return 0, fmt.Errorf("%w: nil graph", errs.ErrInvalidArgument)
	}
	if limit < 1 {
		return 0, fmt.Errorf("%w: constant fold scan limit %d must be positive", errs.ErrInvalidArgument, limit)
	}
	if err := g.ValidateWithArity(); err != nil {
		return 0, err
	}

	folded := 0
	scans := 0
	changed := true
	for changed {
		scans++
		if scans > limit {
			return folded, fmt.Errorf("%w: constant fold exceeded deterministic scan bound %d", errs.ErrInvalidState, limit)
		}
		changed = false
		for _, n := range g.Nodes() {
			if !canFoldNode(n) {
				continue
			}
			// Check if all inputs have constant values and float dtypes.
			inputValues := make([][]float64, 0, len(n.Inputs))
			inputShapes := make([][]int64, 0, len(n.Inputs))
			allConstant := true
			for _, in := range n.Inputs {
				if in.DType != dtype.Float32 && in.DType != dtype.Float64 {
					allConstant = false
					break
				}
				data, ok := g.GetConstantValue(in.ID)
				if !ok {
					allConstant = false
					break
				}
				want, err := valueNumel(in.Shape)
				if err != nil {
					return folded, fmt.Errorf("%w: node %d input %d shape: %w", errs.ErrInvalidArgument, n.ID, in.ID, err)
				}
				if int64(len(data)) != want {
					return folded, fmt.Errorf("%w: node %d input %d constant length %d does not match shape %v (%d elements)", errs.ErrInvalidArgument, n.ID, in.ID, len(data), in.Shape, want)
				}
				inputValues = append(inputValues, data)
				inputShapes = append(inputShapes, append([]int64(nil), in.Shape...))
			}
			if !allConstant {
				continue
			}

			// Determine output dtype/shape. If the output value already has a
			// known dtype/shape, use it; otherwise infer from the operation.
			out := n.Outputs[0]
			outDType := out.DType
			outShape := out.Shape
			if outDType == dtype.Invalid || outShape == nil {
				res, err := InferNodeOutput(n)
				if err != nil {
					return folded, fmt.Errorf("%w: node %d (%s): %w", errs.ErrInvalidArgument, n.ID, n.Op, err)
				}
				outDType = res.DType
				outShape = res.Shape
			}
			if outDType != dtype.Float32 && outDType != dtype.Float64 {
				continue
			}
			outNumel, err := valueNumel(outShape)
			if err != nil {
				return folded, fmt.Errorf("%w: node %d output shape: %w", errs.ErrInvalidArgument, n.ID, err)
			}

			// Compute the folded result.
			result, err := foldOperation(n.Op, inputValues, inputShapes, outShape)
			if err != nil {
				return folded, fmt.Errorf("%w: node %d (%s): %w", errs.ErrInvalidArgument, n.ID, n.Op, err)
			}
			if int64(len(result)) != outNumel {
				return folded, fmt.Errorf("%w: node %d (%s) folded %d elements, want %d", errs.ErrInvalidArgument, n.ID, n.Op, len(result), outNumel)
			}

			// Create a new constant value and node.
			newVal := g.addValueUnchecked(outDType, outShape)
			newVal.Device = out.Device
			if err := g.SetConstantValue(newVal.ID, result); err != nil {
				return folded, fmt.Errorf("%w: node %d: %w", errs.ErrInvalidArgument, n.ID, err)
			}

			newNode := &Node{
				ID:      g.nextNodeID,
				Op:      OpConstant,
				Inputs:  nil,
				Outputs: []*Value{newVal},
				Attrs: map[string]any{
					constantValueKey: result,
				},
			}
			newVal.From = newNode
			g.nextNodeID++

			// Replace all uses of the old output with the new constant output.
			oldOut := out
			for _, consumer := range g.Nodes() {
				for i, in := range consumer.Inputs {
					if in.ID == oldOut.ID {
						consumer.Inputs[i] = newVal
					}
				}
			}

			// Replace the folded node in place. Consumers appear after the
			// folded node, so keeping its position preserves topological order.
			pos := nodeOrderIndex(g, n.ID)
			if pos < 0 {
				return folded, fmt.Errorf("%w: node %d missing from node order", errs.ErrInvalidGraph, n.ID)
			}
			g.nodeOrder[pos] = newNode.ID
			g.nodes[newNode.ID] = newNode
			delete(g.nodes, n.ID)
			removeValue(g, oldOut.ID)

			folded++
			changed = true
			break // Restart iteration since the graph changed.
		}
	}
	if err := g.ValidateWithArity(); err != nil {
		return folded, fmt.Errorf("%w: constant fold left an invalid graph: %w", errs.ErrInvalidGraph, err)
	}
	return folded, nil
}

// canFoldNode reports whether n is a pure, foldable computation with at least
// one input and one output. Unsupported ops are skipped rather than treated as
// errors so the pass can run on graphs containing fused or marker nodes.
func canFoldNode(n *Node) bool {
	if n == nil || len(n.Inputs) == 0 || len(n.Outputs) == 0 {
		return false
	}
	if n.Op == OpConstant || n.Op == OpOutput || nodeHasSideEffect(n) {
		return false
	}
	switch n.Op {
	case OpAdd, OpMul, OpMatMul, OpRelu:
		return true
	default:
		return false
	}
}

func nodeOrderIndex(g *Graph, id NodeID) int {
	for i, nid := range g.nodeOrder {
		if nid == id {
			return i
		}
	}
	return -1
}

// foldOperation computes the result of applying op to the given input values.
// It follows IEEE 754 float64 semantics; overflow yields ±Inf rather than
// wraparound. The caller should check finiteness of folded results when
// overflow is a correctness concern.
func foldOperation(op OpType, inputs [][]float64, shapes [][]int64, outShape []int64) ([]float64, error) {
	switch op {
	case OpAdd:
		return foldElementwise(inputs, shapes, outShape, nil, func(a, b float64) float64 { return a + b })
	case OpMul:
		return foldElementwise(inputs, shapes, outShape, nil, func(a, b float64) float64 { return a * b })
	case OpMatMul:
		if len(shapes) != 2 {
			return nil, fmt.Errorf("%w: matmul needs two input shapes, got %d", errs.ErrInvalidArgument, len(shapes))
		}
		return foldMatMul(inputs[0], inputs[1], shapes[0], shapes[1], outShape)
	case OpRelu:
		// Semantik sama dengan kernel runtime (reluFloat64): NaN
		// dipertahankan, bukan dipetakan ke 0.
		return foldElementwise(inputs, shapes, outShape, func(a float64) float64 {
			if math.IsNaN(a) || a > 0 {
				return a
			}
			return 0
		}, nil)
	default:
		return nil, fmt.Errorf("%w: op %q cannot be constant-folded", errs.ErrInvalidArgument, op)
	}
}

// foldMatMul computes (batched) matrix multiplication with broadcast batch
// dimensions: A (..., M, K) @ B (..., K, N) -> (batch..., M, N). Summation
// order per output element matches the rank-2 fold (ascending k).
func foldMatMul(a, b []float64, aShape, bShape, outShape []int64) ([]float64, error) {
	if len(outShape) < 2 || len(aShape) < 2 || len(bShape) < 2 {
		return nil, fmt.Errorf("%w: matmul shapes must have rank >= 2, got %v and %v", errs.ErrInvalidArgument, aShape, bShape)
	}
	m := aShape[len(aShape)-2]
	k := aShape[len(aShape)-1]
	n := bShape[len(bShape)-1]
	if k != bShape[len(bShape)-2] {
		return nil, fmt.Errorf("%w: matmul inner dimension mismatch: %d vs %d", errs.ErrInvalidArgument, k, bShape[len(bShape)-2])
	}
	aNumel, err := valueNumel(aShape)
	if err != nil {
		return nil, err
	}
	bNumel, err := valueNumel(bShape)
	if err != nil {
		return nil, err
	}
	outNumel, err := valueNumel(outShape)
	if err != nil {
		return nil, err
	}
	if int64(len(a)) != aNumel || int64(len(b)) != bNumel {
		return nil, fmt.Errorf("%w: matmul input size mismatch: a=%d (%v) b=%d (%v)", errs.ErrInvalidArgument, len(a), aShape, len(b), bShape)
	}
	result := make([]float64, outNumel)
	if outNumel == 0 {
		return result, nil
	}
	batchDims := outShape[:len(outShape)-2]
	batchCount, err := valueNumel(batchDims)
	if err != nil {
		return nil, err
	}
	aBatchDims := aShape[:len(aShape)-2]
	bBatchDims := bShape[:len(bShape)-2]
	aMat := m * k
	bMat := k * n
	outMat := m * n
	coords := make([]int64, len(batchDims))
	for batchIdx := int64(0); batchIdx < batchCount; batchIdx++ {
		rem := batchIdx
		for d := len(batchDims) - 1; d >= 0; d-- {
			coords[d] = rem % batchDims[d]
			rem /= batchDims[d]
		}
		aBase := broadcastBatchFlat(coords, batchDims, aBatchDims) * aMat
		bBase := broadcastBatchFlat(coords, batchDims, bBatchDims) * bMat
		outBase := batchIdx * outMat
		for i := int64(0); i < m; i++ {
			for j := int64(0); j < n; j++ {
				var sum float64
				for kk := int64(0); kk < k; kk++ {
					sum += a[aBase+i*k+kk] * b[bBase+kk*n+j]
				}
				result[outBase+i*n+j] = sum
			}
		}
	}
	return result, nil
}

// broadcastBatchFlat memetakan koordinat batch output ke indeks flat batch
// input dengan broadcast right-aligned.
func broadcastBatchFlat(outCoords, outBatchDims, inBatchDims []int64) int64 {
	offset := len(outBatchDims) - len(inBatchDims)
	flat := int64(0)
	stride := int64(1)
	for d := len(inBatchDims) - 1; d >= 0; d-- {
		coord := int64(0)
		if inBatchDims[d] != 1 {
			coord = outCoords[offset+d]
		}
		flat += coord * stride
		stride *= inBatchDims[d]
	}
	return flat
}

func nodeHasSideEffect(n *Node) bool {
	if n == nil || n.Attrs == nil {
		return false
	}
	v, ok := n.Attrs[AttrSideEffect]
	if !ok {
		return false
	}
	b, _ := v.(bool)
	return b
}

// EliminateDeadCode removes nodes that do not contribute to any output node.
// A node is live if it is an OpOutput or if its output is an input to a live
// node. All other nodes and their outputs are removed from the graph.
func EliminateDeadCode(g *Graph) error {
	if g == nil {
		return fmt.Errorf("%w: nil graph", errs.ErrInvalidArgument)
	}
	if err := g.Validate(); err != nil {
		return err
	}
	backup := snapshotGraph(g)

	// Find all live nodes: start from OpOutput nodes and side-effect nodes,
	// then traverse backwards through inputs.
	live := make(map[NodeID]bool)
	var stack []*Node
	for _, n := range g.Nodes() {
		if n.Op == OpOutput || nodeHasSideEffect(n) {
			live[n.ID] = true
			stack = append(stack, n)
		}
	}
	for len(stack) > 0 {
		n := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		for _, in := range n.Inputs {
			if in.From != nil && !live[in.From.ID] {
				live[in.From.ID] = true
				stack = append(stack, in.From)
			}
		}
	}

	// Remove dead nodes and their outputs.
	for _, n := range g.Nodes() {
		if live[n.ID] {
			continue
		}
		// Remove output values from the graph.
		for _, out := range n.Outputs {
			delete(g.values, out.ID)
			// Remove from valueOrder.
			for i, id := range g.valueOrder {
				if id == out.ID {
					g.valueOrder = append(g.valueOrder[:i], g.valueOrder[i+1:]...)
					break
				}
			}
			// Remove constant value and value marks if present.
			if g.constantValues != nil {
				delete(g.constantValues, out.ID)
			}
			delete(g.parameterValues, out.ID)
			delete(g.mutableValues, out.ID)
		}
		delete(g.nodes, n.ID)
		// Remove from nodeOrder.
		for i, id := range g.nodeOrder {
			if id == n.ID {
				g.nodeOrder = append(g.nodeOrder[:i], g.nodeOrder[i+1:]...)
				break
			}
		}
	}

	// Rewire inputs of live nodes: any input whose producing node was removed
	// should have been caught above (dead nodes' outputs are not inputs to
	// live nodes by construction). Verify consistency.
	for _, n := range g.Nodes() {
		for _, in := range n.Inputs {
			if in.From != nil && !live[in.From.ID] {
				_ = restoreGraph(g, backup)
				return fmt.Errorf("%w: node %d has input from dead node %d", errs.ErrInvalidGraph, n.ID, in.From.ID)
			}
		}
	}

	if err := g.ValidateWithArity(); err != nil {
		_ = restoreGraph(g, backup)
		return fmt.Errorf("%w: dead code elimination left an invalid graph: %w", errs.ErrInvalidGraph, err)
	}
	return nil
}
