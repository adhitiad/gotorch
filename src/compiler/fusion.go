// Package compiler defines the typed graph intermediate representation (IR)
// for P7. This file implements operation fusion with explicit legality rules.
// Fusion combines adjacent nodes into a single fused node when the fusion is
// legal and beneficial, reducing execution overhead.
package compiler

import (
	"fmt"
	"sort"

	"github.com/adhitiad/gotorch/src/errs"
)

// FusedOpType is the type of a fused operation.
type FusedOpType string

// Supported fused operation types.
const (
	// FusedAddRelu fuses Add followed by Relu: relu(a + b)
	FusedAddRelu FusedOpType = "fused_add_relu"
	// FusedAddSigmoid fuses Add followed by Sigmoid: sigmoid(a + b)
	FusedAddSigmoid FusedOpType = "fused_add_sigmoid"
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
	// FusedSigmoidMul fuses Sigmoid followed by Mul: sigmoid(a) * b. This is
	// the SiLU/Swish gating pattern (a==b) and general sigmoid gating.
	FusedSigmoidMul FusedOpType = "fused_sigmoid_mul"
	// FusedLayerNormMatMul fuses layer_norm followed by matmul:
	// matmul(gamma*(x-mean)/sqrt(var+eps)+beta, w)
	FusedLayerNormMatMul FusedOpType = "fused_layer_norm_matmul"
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
	// FusionKindNormalization is a normalization op (layer_norm): it reduces
	// over the feature axis but is an explicit legal fusion producer for the
	// registered layer_norm+matmul pattern.
	FusionKindNormalization
	// FusionKindReduction is a reduction op (sum, mean) that is a fusion boundary.
	FusionKindReduction
	// FusionKindTranspose is a layout-changing op that is a fusion boundary.
	FusionKindTranspose
	// FusionKindSync is a synchronization op that is a fusion boundary.
	FusionKindSync
	// FusionKindUnknown is an op with no defined fusion kind.
	FusionKindUnknown
)

// FusionKindOf returns the fusion classification for an operator. Nama op
// reduksi/transpose dari kontrak compute diklasifikasikan eksplisit sebagai
// boundary agar tidak pernah dianggap bebas untuk difusi.
func FusionKindOf(op OpType) FusionKind {
	switch op {
	case OpAdd, OpMul:
		return FusionKindElementwise
	case OpRelu, OpSigmoid:
		return FusionKindActivation
	case OpMatMul:
		return FusionKindLinear
	case OpLayerNorm:
		return FusionKindNormalization
	case OpType("sum"), OpType("mean"), OpType("sum_axes"), OpType("mean_axes"):
		return FusionKindReduction
	case OpType("transpose"), OpType("reshape"):
		return FusionKindTranspose
	default:
		return FusionKindUnknown
	}
}

// IsFusionBoundary reports whether op is an op that must not be fused across.
// Reduction, transpose, memory alias, and synchronization ops are boundaries:
// their semantics depend on full tensor layout or cross-element communication,
// so fusing them with adjacent ops would change observable behavior. Hanya
// op elementwise/aktivasi/linear yang diketahui yang bukan boundary; semua
// op lain (termasuk marker, op tak dikenal, dan op reduksi/transpose) adalah
// boundary secara default-deny sampai implementasi terspesialisasi yang
// legal ada.
func IsFusionBoundary(op OpType) bool {
	switch FusionKindOf(op) {
	case FusionKindReduction, FusionKindTranspose, FusionKindSync:
		return true
	}
	switch op {
	case OpAdd, OpMul, OpRelu, OpSigmoid, OpMatMul, OpLayerNorm:
		return false
	default:
		return true
	}
}

// CanFuseNode reports whether node2 can be fused immediately after node1.
// Legalitas dievaluasi penuh oleh CheckFusionLegality: struktur, pola
// terdaftar, fan-out tunggal, tidak ada side-effect/mutation/alias pada
// nilai internal, kompatibilitas dtype dan shape yang diketahui, layout
// contiguous, tidak melintasi boundary sinkronisasi, dan kapabilitas
// backend referensi untuk dekomposisi pola.
func CanFuseNode(g *Graph, n1, n2 *Node) bool {
	return CheckFusionLegality(g, n1, n2).Legal
}

// FuseNodes fuses node2 into node1, creating a fused node that replaces both.
// The fused node takes the inputs of node1 and produces the output of node2.
// Both original nodes are removed from the graph. Jika fusion gagal di
// validasi batas akhir, graph pemanggil direstore ke keadaan semula.
func (g *Graph) FuseNodes(n1, n2 *Node) (*Node, error) {
	backup := snapshotGraph(g)
	node, err := g.fuseNodesInternal(n1, n2)
	if err != nil {
		_ = restoreGraph(g, backup)
		return nil, err
	}
	return node, nil
}

func (g *Graph) fuseNodesInternal(n1, n2 *Node) (*Node, error) {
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
		Attrs:   fusedNodeAttrs(OpType(fusedOp), n1, n2),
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

	// Batas validasi transform: hasil fusion tunggal harus langsung valid
	// sebelum pemanggil melanjutkan transform berikutnya.
	if err := g.ValidateWithArity(); err != nil {
		return nil, fmt.Errorf("%w: fusion of node %d (%s) and node %d (%s) produced an invalid graph: %w", errs.ErrInvalidGraph, n1.ID, n1.Op, n2.ID, n2.Op, err)
	}
	return fused, nil
}

// fusedOpType returns the fused op type for a pair of ops, or "" if not fusible.
func fusedOpType(op1, op2 OpType) string {
	pattern, ok := LookupFusionPattern(op1, op2)
	if !ok {
		return ""
	}
	return string(pattern.FusedOp)
}

// FuseGraph applies fusion repeatedly until no more fusions are possible.
// It returns the number of fusions performed. Kegagalan di tengah jalan
// mengembalikan graph pemanggil ke keadaan semula yang utuh dan jumlah 0.
func FuseGraph(g *Graph) (int, error) {
	backup := snapshotGraph(g)
	fused, err := fuseGraphWithLimit(g, defaultFixpointBound(g))
	if err != nil {
		_ = restoreGraph(g, backup)
		return 0, err
	}
	return fused, nil
}

// fuseGraphWithLimit menjalankan fusion berulang dengan batas scan fixpoint
// deterministik. Setiap scan menggabungkan paling banyak satu pasangan;
// scan yang melebihi limit mengembalikan error eksplisit.
func fuseGraphWithLimit(g *Graph, limit int) (int, error) {
	if g == nil {
		return 0, fmt.Errorf("%w: nil graph", errs.ErrInvalidArgument)
	}
	if limit < 1 {
		return 0, fmt.Errorf("%w: fusion scan limit %d must be positive", errs.ErrInvalidArgument, limit)
	}
	if err := g.ValidateWithArity(); err != nil {
		return 0, err
	}

	fusedCount := 0
	scans := 0
	changed := true
	for changed {
		scans++
		if scans > limit {
			return fusedCount, fmt.Errorf("%w: fusion exceeded deterministic scan bound %d", errs.ErrInvalidState, limit)
		}
		changed = false
		// Kandidat legal diurutkan prioritas pola (elementwise/activation
		// lebih dulu, matmul+relu belakangan), lalu urutan node graph.
		// Satu fusion per scan agar batas fixpoint tetap deterministik.
		candidates := sortedFusionCandidates(g)
		if len(candidates) > 0 {
			candidate := candidates[0]
			if _, err := g.FuseNodes(candidate.n1, candidate.n2); err != nil {
				return fusedCount, fmt.Errorf("%w: fuse %d -> %d: %w", errs.ErrInvalidArgument, candidate.n1.ID, candidate.n2.ID, err)
			}
			fusedCount++
			changed = true
		}
	}
	if err := g.ValidateWithArity(); err != nil {
		return fusedCount, err
	}
	return fusedCount, nil
}

type fusionCandidate struct {
	n1      *Node
	n2      *Node
	pattern FusionPattern
}

// sortedFusionCandidates mengumpulkan semua pasangan legal dan mengurutkannya
// deterministik: prioritas pola lebih kecil lebih dulu, lalu posisi node
// pertama dan kedua dalam urutan graph. Pasangan kandidat diturunkan dari
// relasi producer→consumer (n2 mengonsumsi output n1) alih-alih semua
// pasangan node: legalitas fusion memang mensyaratkan itu, sehingga
// enumerasi lama O(N²) pasangan × scan fan-out O(N) menjadi O(N+E).
func sortedFusionCandidates(g *Graph) []fusionCandidate {
	if g == nil {
		return nil
	}
	index := make(map[NodeID]int, len(g.nodeOrder))
	for i, id := range g.nodeOrder {
		index[id] = i
	}
	producer := make(map[ValueID]*Node)
	nodes := g.Nodes()
	for _, n := range nodes {
		if n == nil {
			continue
		}
		for _, out := range n.Outputs {
			if out != nil {
				producer[out.ID] = n
			}
		}
	}
	type pair struct{ first, second NodeID }
	seen := make(map[pair]struct{})
	var candidates []fusionCandidate
	for _, n2 := range nodes {
		if n2 == nil {
			continue
		}
		for _, in := range n2.Inputs {
			if in == nil {
				continue
			}
			n1, ok := producer[in.ID]
			if !ok || n1 == nil || n1.ID == n2.ID {
				continue
			}
			key := pair{first: n1.ID, second: n2.ID}
			if _, dup := seen[key]; dup {
				continue
			}
			seen[key] = struct{}{}
			if !CanFuseNode(g, n1, n2) {
				continue
			}
			pattern, ok := LookupFusionPattern(n1.Op, n2.Op)
			if !ok {
				continue
			}
			candidates = append(candidates, fusionCandidate{n1: n1, n2: n2, pattern: pattern})
		}
	}
	sort.SliceStable(candidates, func(i, j int) bool {
		if candidates[i].pattern.Priority != candidates[j].pattern.Priority {
			return candidates[i].pattern.Priority < candidates[j].pattern.Priority
		}
		if index[candidates[i].n1.ID] != index[candidates[j].n1.ID] {
			return index[candidates[i].n1.ID] < index[candidates[j].n1.ID]
		}
		return index[candidates[i].n2.ID] < index[candidates[j].n2.ID]
	})
	return candidates
}
