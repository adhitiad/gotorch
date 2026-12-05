package compiler

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
)

// failingMutatorPass mengubah graph lalu selalu gagal. Dipakai untuk
// membuktikan restore transaksional pipeline.
type failingMutatorPass struct{}

func (failingMutatorPass) Name() string { return "failing_mutator" }

func (failingMutatorPass) Run(g *Graph) (PassDiagnostic, error) {
	values := g.Values()
	if len(values) > 0 {
		_, _ = g.AddNode(OpRelu, values[0])
	}
	return PassDiagnostic{
		Pass:        "failing_mutator",
		Applied:     true,
		NodesBefore: len(g.Nodes()),
		NodesAfter:  len(g.Nodes()),
		Reason:      "injected failure",
	}, errors.New("injected failure")
}

func fingerprintOrFail(t *testing.T, g *Graph) string {
	t.Helper()
	fp, err := g.Fingerprint()
	if err != nil {
		t.Fatalf("Fingerprint: %v", err)
	}
	return fp
}

func TestRunPipelineFailureRestoresGraphAndKeepsReference(t *testing.T) {
	g := buildT53AddReluGraph(t)
	before := fingerprintOrFail(t, g)
	beforeNodes := g.Len()

	reg := NewPassRegistry()
	if err := reg.Register(t53Meta("failing_mutator", PassGroupAnalysis, nil, nil), failingMutatorPass{}); err != nil {
		t.Fatalf("Register failing pass: %v", err)
	}

	reference, diags, err := RunPipelineWithReferenceClone(g, &PassConfig{Registry: reg})
	if err == nil {
		t.Fatal("pipeline with failing pass should return an error")
	}
	if len(diags) != 1 || diags[0].Pass != "failing_mutator" {
		t.Fatalf("diags = %+v, want the failing pass diagnostic", diags)
	}
	if reference == nil {
		t.Fatal("reference clone missing after failed pipeline")
	}
	if fp := fingerprintOrFail(t, reference); fp != before {
		t.Fatalf("reference clone changed: %s -> %s", before, fp)
	}
	if fp := fingerprintOrFail(t, g); fp != before {
		t.Fatalf("failed pipeline left mutated graph: %s -> %s", before, fp)
	}
	if g.Len() != beforeNodes {
		t.Fatalf("node count after restore = %d, want %d", g.Len(), beforeNodes)
	}
}

func TestRunPipelineWithReferenceClonePreservesPrePipelineGraph(t *testing.T) {
	g := buildT53ConstantChain(t)
	before := fingerprintOrFail(t, g)
	beforeValues := g.ValueLen()
	beforeNodes := g.Len()

	reference, diags, err := RunPipelineWithReferenceClone(g, nil)
	if err != nil {
		t.Fatalf("RunPipelineWithReferenceClone: %v", err)
	}
	if len(diags) != len(DefaultPassOrder) {
		t.Fatalf("diags = %d passes, want %d", len(diags), len(DefaultPassOrder))
	}
	if reference == nil {
		t.Fatal("reference clone is nil")
	}
	if fp := fingerprintOrFail(t, reference); fp != before {
		t.Fatalf("reference fingerprint changed during pipeline: %s -> %s", before, fp)
	}
	if reference.Len() != beforeNodes {
		t.Fatalf("reference nodes = %d, want %d", reference.Len(), beforeNodes)
	}
	if g.Len() == beforeNodes {
		t.Fatal("pipeline did not change the working graph")
	}
	// Mutasi lanjutan pada graph kerja tidak boleh bocor ke referensi.
	if _, err := g.AddValue(dtype.Float32, []int64{9}); err != nil {
		t.Fatalf("AddValue after pipeline: %v", err)
	}
	if reference.ValueLen() != beforeValues {
		t.Fatalf("reference mutated via working graph: values %d -> %d", beforeValues, reference.ValueLen())
	}
}

func TestConstantFoldFailureRestoresGraph(t *testing.T) {
	g := NewGraph("fold-restore")
	in1, _ := g.AddValue(dtype.Float32, []int64{1})
	in2, _ := g.AddValue(dtype.Float32, []int64{1})
	if err := g.SetConstantValue(in1.ID, []float64{1}); err != nil {
		t.Fatalf("SetConstantValue in1: %v", err)
	}
	if err := g.SetConstantValue(in2.ID, []float64{2}); err != nil {
		t.Fatalf("SetConstantValue in2: %v", err)
	}
	n1, err := g.AddNode(OpAdd, in1, in2)
	if err != nil {
		t.Fatalf("AddNode add: %v", err)
	}
	bad, _ := g.AddValue(dtype.Float32, []int64{1})
	if err := g.SetConstantValue(bad.ID, []float64{5, 6}); err != nil {
		t.Fatalf("SetConstantValue bad: %v", err)
	}
	if _, err := g.AddNode(OpMul, n1.Outputs[0], bad); err != nil {
		t.Fatalf("AddNode mul: %v", err)
	}

	if err := ConstantFold(g); err == nil {
		t.Fatal("constant fold with mismatched constant length should fail")
	}
	restored, ok := g.Node(n1.ID)
	if !ok {
		t.Fatal("failed constant fold did not restore the folded node")
	}
	if restored.Op != OpAdd {
		t.Fatalf("restored node op = %s, want add", restored.Op)
	}
	if got := countNodesByOp(g, OpConstant); got != 0 {
		t.Fatalf("failed constant fold left %d constant nodes, want 0", got)
	}
}

func TestCSEFailureRestoresGraph(t *testing.T) {
	g := NewGraph("cse-restore")
	in, _ := g.AddValue(dtype.Float32, []int64{2})
	r1, _ := g.AddNode(OpRelu, in)
	r2, _ := g.AddNode(OpRelu, r1.Outputs[0])
	badIn, _ := g.AddValue(dtype.Float32, []int64{2})
	rb, _ := g.AddNode(OpRelu, in)
	rb.Inputs = append(rb.Inputs, badIn)
	_ = r2
	for _, n := range g.Nodes() {
		for _, out := range n.Outputs {
			out.DType = dtype.Float32
			out.Shape = []int64{2}
		}
	}
	before := g.Dump()

	if _, err := RunCommonSubexpressionElimination(g); err == nil {
		t.Fatal("CSE on arity-broken graph should fail at validation boundary")
	}
	if after := g.Dump(); after != before {
		t.Fatalf("failed CSE left mutated graph:\n--- before ---\n%s\n--- after ---\n%s", before, after)
	}
}

func TestLayoutFailureRestoresGraph(t *testing.T) {
	g := NewGraph("layout-restore")
	in1, _ := g.AddValue(dtype.Float32, []int64{2})
	in2, _ := g.AddValue(dtype.Float32, []int64{2})
	n, _ := g.AddNode(OpRelu, in1)
	n.Inputs = append(n.Inputs, in2)
	n.Outputs[0].DType = dtype.Float32
	n.Outputs[0].Shape = []int64{2}
	before := g.Dump()

	if _, err := RunLayoutPropagation(g); err == nil {
		t.Fatal("layout propagation on arity-broken graph should fail")
	}
	if after := g.Dump(); after != before {
		t.Fatalf("failed layout left mutated graph:\n--- before ---\n%s\n--- after ---\n%s", before, after)
	}
}

func TestSnapshotGraphSkipsStructurallyInvalidGraph(t *testing.T) {
	g := NewGraph("snapshot-invalid")
	g.nodes[999] = nil
	g.nodeOrder = append(g.nodeOrder, 999)
	if backup := snapshotGraph(g); backup != nil {
		t.Fatal("structurally invalid graph should not be snapshotted")
	}
	if err := restoreGraph(g, nil); err != nil {
		t.Fatalf("restore with nil backup should be a no-op, got %v", err)
	}
}
