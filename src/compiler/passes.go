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
	"strings"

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
	if backup == nil {
		// Graph tidak valid secara struktural (snapshot tidak dapat diambil):
		// gagal sebelum mutasi apa pun agar janji transaksional tidak
		// bergantung pada restore no-op (bug hunt 2026-12-11).
		if err := g.Validate(); err != nil {
			return nil, fmt.Errorf("%w: pipeline graph: %w", errs.ErrInvalidArgument, err)
		}
		return nil, fmt.Errorf("%w: pipeline graph snapshot unavailable", errs.ErrInvalidArgument)
	}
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
