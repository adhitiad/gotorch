package compiler

import (
	"fmt"
	"sort"
	"strings"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

// RunCommonSubexpressionElimination removes duplicate computations: if two
// nodes compute the same pure operation on the same inputs with the same
// attributes, the later node is replaced by the earlier node's output.
//
// Only side-effect-free operators whose output dtype and shape are known are
// eligible. Aliasing is safe because graph values are immutable and each value
// has exactly one producer.
//
// Sebelum deduplikasi, pass ini mengkanonisasi rantai relu yang redundan:
// relu(relu(x)) ditulis ulang sebagai relu(x). ReLU bersifat idempotent
// untuk semua nilai float (termasuk NaN/Inf pada semantik kernel saat ini),
// sehingga penulisan ulang ini aman. Tidak ada reassociation aritmetika
// floating-point atau simplifikasi identitas (mis. mul(x, 0)) karena kasus
// tepi -0/NaN/Inf membuat simplifikasi itu tidak aman secara umum.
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
	backup := snapshotGraph(g)

	// Kanonisasi relu(relu(x)) -> relu(x) sebelum deduplikasi agar bentuk
	// kanonisnya ikut terdedup. Node side-effect tidak disentuh.
	canonicalized := canonicalizeReluChains(g)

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
		if !ok || schema.Validate == nil || !schema.Deterministic {
			continue
		}
		// Node daun beridentitas/nilai tidak boleh dideduplikasi: key CSE
		// tidak menangkap nilai tabel konstanta (OpConstant) maupun identitas
		// input eksternal yang berbeda (OpPlaceholder), jadi dua node daun
		// berbeda akan ter-merge secara salah ke node pertama.
		if n.Op == OpConstant || n.Op == OpPlaceholder {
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
			out:   fmt.Sprintf("%v:%v", out.DType, out.Shape),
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
	diag.Changed = removed > 0 || canonicalized > 0
	switch {
	case removed > 0 && canonicalized > 0:
		diag.Reason = fmt.Sprintf("canonicalized %d relu chain(s); eliminated %d duplicate computation(s)", canonicalized, removed)
	case removed > 0:
		diag.Reason = fmt.Sprintf("eliminated %d duplicate computation(s)", removed)
	case canonicalized > 0:
		diag.Reason = fmt.Sprintf("canonicalized %d relu chain(s)", canonicalized)
	default:
		diag.Reason = "no duplicate computations"
	}
	if err := g.ValidateWithArity(); err != nil {
		_ = restoreGraph(g, backup)
		diag.NodesAfter = len(g.Nodes())
		diag.Changed = false
		diag.Fallback = true
		diag.Reason = "cse broke graph validity"
		return diag, err
	}
	return diag, nil
}

// canonicalizeReluChains menulis ulang relu(relu(x)) menjadi relu(x) dengan
// mengarahkan input relu luar langsung ke input relu dalam. Node dengan
// side-effect (di kedua ujung rantai) tidak disentuh. Jumlah penulisan ulang
// dikembalikan sebagai metrik diagnostik.
func canonicalizeReluChains(g *Graph) int {
	if g == nil {
		return 0
	}
	count := 0
	for _, n := range g.Nodes() {
		if n == nil || n.Op != OpRelu || nodeHasSideEffect(n) || len(n.Inputs) != 1 || n.Inputs[0] == nil {
			continue
		}
		inner := n.Inputs[0].From
		if inner == nil || inner.Op != OpRelu || nodeHasSideEffect(inner) || len(inner.Inputs) != 1 || inner.Inputs[0] == nil {
			continue
		}
		n.Inputs[0] = inner.Inputs[0]
		count++
	}
	return count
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
	delete(g.parameterValues, id)
	delete(g.mutableValues, id)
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
//   - The relative order of side-effect nodes is preserved (side-effect-aware
//     scheduling chain), so observable effect ordering cannot change.
func RunLayoutPropagation(g *Graph) (PassDiagnostic, error) {
	diag := PassDiagnostic{Pass: "layout_propagation"}
	if g == nil {
		diag.Reason = "nil graph"
		return diag, fmt.Errorf("nil graph")
	}
	diag.Applied = true
	diag.NodesBefore = len(g.Nodes())
	backup := snapshotGraph(g)
	reordered, err := layoutOptimize(g)
	diag.NodesAfter = len(g.Nodes())
	diag.Changed = reordered
	if err != nil {
		_ = restoreGraph(g, backup)
		diag.NodesAfter = len(g.Nodes())
		diag.Changed = false
		diag.Fallback = true
		diag.Reason = "layout propagation failed"
		return diag, err
	}
	// Batas validasi pass: berlaku juga untuk graph kecil yang tidak
	// melewati jalur penjadwalan ulang di layoutOptimize.
	if err := g.ValidateWithArity(); err != nil {
		_ = restoreGraph(g, backup)
		diag.NodesAfter = len(g.Nodes())
		diag.Changed = false
		diag.Fallback = true
		diag.Reason = "layout propagation produced an invalid graph"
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
	// Dependensi penjadwalan mencakup dependensi data dan rantai urutan
	// side-effect: setiap node side-effect bergantung pada node side-effect
	// sebelumnya dalam urutan asli, sehingga urutan relatif antar-node
	// side-effect tidak pernah berubah oleh optimasi layout.
	prevSideEffect := -1
	for i, id := range g.nodeOrder {
		node := g.nodes[id]
		deps := make(map[int]bool, len(node.Inputs)+1)
		for _, in := range node.Inputs {
			if in.From == nil {
				continue
			}
			if producerIdx, ok := index[in.From.ID]; ok {
				deps[producerIdx] = true
			}
		}
		if nodeHasSideEffect(node) {
			if prevSideEffect >= 0 {
				deps[prevSideEffect] = true
			}
			prevSideEffect = i
		}
		for dep := range deps {
			remaining[i]++
			consumers[dep] = append(consumers[dep], i)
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
	if err := g.ValidateWithArity(); err != nil {
		return false, fmt.Errorf("%w: layout order is invalid after reordering: %w", errs.ErrInvalidGraph, err)
	}
	return true, nil
}
