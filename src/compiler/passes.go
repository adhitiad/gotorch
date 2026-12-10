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
// Preset kosong berarti preset default. Disabled passes are skipped by
// RunPipeline; this is useful for debugging and differential testing against
// the eager/reference path.
type PassConfig struct {
	// Preset memilih kelompok pass awal: default, analysis-only, no-fusion,
	// atau reference (tanpa pass). Nilai kosong berarti default.
	Preset string
	// Disabled contains pass names that must not run.
	Disabled map[string]bool
	// Registry adalah registry pass yang dipakai. Nil berarti registry bawaan.
	Registry *PassRegistry
}

// passFunc adapts a plain function to the Pass interface.
type passFunc struct {
	name string
	fn   func(*Graph) (PassDiagnostic, error)
}

func (p passFunc) Name() string { return p.name }

func (p passFunc) Run(g *Graph) (PassDiagnostic, error) { return p.fn(g) }

// DefaultPassOrder is the canonical execution order of the built-in passes.
//
// Urutan ini ditegakkan oleh batasan RunsBefore/RunsAfter pada metadata pass
// (lihat pass_defaults.go) dengan urutan pendaftaran sebagai tie-breaker:
//
//  1. shape_propagation — must run first so output dtypes/shapes are known
//     before folding and CSE make decisions based on them.
//  2. constant_fold — folds constant inputs; produces new constants that CSE
//     can then deduplicate.
//  3. common_subexpression_elimination — removes duplicate pure computations
//     after folding exposes them.
//  4. dead_code_elimination — removes nodes newly made dead by folding/CSE.
//  5. layout_propagation — schedules the final node order.
//  6. fusion — runs last so fused nodes are not broken apart by earlier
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

// RunPipeline executes the passes selected by cfg in the order resolved from
// registry ordering constraints. Preset default menjalankan semua pass bawaan
// dalam DefaultPassOrder. It returns diagnostics for every pass that ran.
// On the first pass error it stops and returns the diagnostics collected so
// far together with the error. The graph is transformed in place.
func RunPipeline(g *Graph, cfg *PassConfig) ([]PassDiagnostic, error) {
	if g == nil {
		return nil, fmt.Errorf("%w: nil graph", errs.ErrInvalidArgument)
	}
	reg := passRegistryForConfig(cfg)
	names, err := selectedPassNames(reg, cfg)
	if err != nil {
		return nil, err
	}
	passes, err := reg.Resolve(names)
	if err != nil {
		return nil, err
	}
	// Transaksional: snapshot sebelum pass pertama. Kegagalan pass mana pun
	// (error pass atau validasi pasca-pass) mengembalikan graph pemanggil ke
	// keadaan semula yang utuh, bukan keadaan setengah berubah.
	backup := snapshotGraph(g)
	var diags []PassDiagnostic
	for _, p := range passes {
		diag, err := p.Run(g)
		diags = append(diags, diag)
		if err != nil {
			_ = restoreGraph(g, backup)
			return diags, fmt.Errorf("%w: pass %q: %w", errs.ErrInvalidArgument, p.Name(), err)
		}
		// Setiap pass struktural harus meninggalkan graph yang masih valid.
		if err := g.ValidateWithArity(); err != nil {
			_ = restoreGraph(g, backup)
			return diags, fmt.Errorf("%w: pass %q left an invalid graph: %w", errs.ErrInvalidArgument, p.Name(), err)
		}
	}
	return diags, nil
}

// defaultFixpointBound adalah batas scan deterministik untuk pass fixpoint
// (constant fold dan fusion). Setiap scan hanya mengubah satu node dan
// menguranginya dari graph, ditambah satu scan konfirmasi terakhir, sehingga
// jumlah node awal + 1 selalu cukup untuk graph valid mana pun.
func defaultFixpointBound(g *Graph) int {
	if g == nil {
		return 1
	}
	return len(g.Nodes()) + 1
}

// snapshotGraph mengambil salinan graph untuk restore transaksional. Graph
// yang sudah tidak valid secara struktural tidak disnapshot (nil): pass pada
// graph seperti itu gagal sebelum mutasi apa pun sehingga tidak ada yang
// perlu direstore.
func snapshotGraph(g *Graph) *Graph {
	if g == nil {
		return nil
	}
	if err := g.Validate(); err != nil {
		return nil
	}
	clone, err := g.Clone()
	if err != nil {
		return nil
	}
	return clone
}

// restoreGraph mengembalikan isi g dari snapshot. Snapshot sendiri tidak
// disentuh (restore memakai clone dari snapshot) sehingga aman dipakai ulang.
func restoreGraph(g *Graph, backup *Graph) error {
	if g == nil || backup == nil {
		return nil
	}
	restored, err := backup.Clone()
	if err != nil {
		return err
	}
	*g = *restored
	return nil
}

// RunPipelineWithReferenceClone menjalankan pipeline sambil mempertahankan
// clone referensi pra-pipeline untuk eksekusi diferensial. Clone diambil
// sebelum pass pertama berjalan dan tidak disentuh pipeline; pemanggil harus
// memperlakukannya sebagai read-only. Jika pipeline gagal, graph asli
// direstore (lihat RunPipeline) dan clone tetap merepresentasikan keadaan
// sebelum kegagalan. Untuk graph yang sudah tidak valid secara struktural,
// reference bisa nil dan error dilaporkan lewat jalur pipeline biasa.
func RunPipelineWithReferenceClone(g *Graph, cfg *PassConfig) (*Graph, []PassDiagnostic, error) {
	if g == nil {
		return nil, nil, fmt.Errorf("%w: nil graph", errs.ErrInvalidArgument)
	}
	reference := snapshotGraph(g)
	diags, err := RunPipeline(g, cfg)
	return reference, diags, err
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
	backup := snapshotGraph(g)
	before := graphMetadataSignature(g)
	err := AssignInferredOutputs(g)
	diag.NodesAfter = len(g.Nodes())
	if err != nil {
		_ = restoreGraph(g, backup)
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
	out   string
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
