package compiler

import (
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
)

func mustFingerprint(t *testing.T, g *Graph) string {
	t.Helper()
	fp, err := g.Fingerprint()
	if err != nil {
		t.Fatalf("Fingerprint: %v", err)
	}
	if fp == "" {
		t.Fatal("Fingerprint returned an empty digest")
	}
	return fp
}

func buildAddOutput(t *testing.T, extra bool) *Graph {
	t.Helper()
	g := NewGraph("fp")
	if extra {
		if _, err := g.AddValue(dtype.Float32, []int64{4}); err != nil {
			t.Fatalf("unused AddValue: %v", err)
		}
	}
	// Create inputs in different order per graph; usage order is identical.
	var a, b *Value
	if extra {
		b, _ = g.AddValue(dtype.Float32, []int64{2})
		a, _ = g.AddValue(dtype.Float32, []int64{2})
	} else {
		a, _ = g.AddValue(dtype.Float32, []int64{2})
		b, _ = g.AddValue(dtype.Float32, []int64{2})
	}
	n, err := g.AddNode(OpAdd, a, b)
	if err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	if _, err := g.AddNode(OpOutput, n.Outputs[0]); err != nil {
		t.Fatalf("AddNode output: %v", err)
	}
	return g
}

func TestFingerprintIsDeterministicAndIDIndependent(t *testing.T) {
	g1 := buildAddOutput(t, false)
	g2 := buildAddOutput(t, true)
	fp1 := mustFingerprint(t, g1)
	fp2 := mustFingerprint(t, g2)
	if fp1 != fp2 {
		t.Fatalf("fingerprints differ for equivalent structure:\n%s\n%s", fp1, fp2)
	}
	if again := mustFingerprint(t, g1); again != fp1 {
		t.Fatalf("fingerprint is not deterministic: %s vs %s", fp1, again)
	}
	if !strings.HasPrefix(fp1, "sha256:") {
		t.Fatalf("fingerprint = %q, want sha256 prefix", fp1)
	}
}

func TestFingerprintChangesWithStructure(t *testing.T) {
	base := buildAddOutput(t, false)
	other := NewGraph("other")
	a, _ := other.AddValue(dtype.Float32, []int64{2})
	b, _ := other.AddValue(dtype.Float32, []int64{2})
	n, _ := other.AddNode(OpMul, a, b)
	if _, err := other.AddNode(OpOutput, n.Outputs[0]); err != nil {
		t.Fatalf("AddNode output: %v", err)
	}
	if mustFingerprint(t, base) == mustFingerprint(t, other) {
		t.Fatal("different operators produced the same fingerprint")
	}
}

func TestFingerprintChangesWithAttributes(t *testing.T) {
	mk := func(sideEffect bool) string {
		g := NewGraph("attrs")
		a, _ := g.AddValue(dtype.Float32, []int64{2})
		b, _ := g.AddValue(dtype.Float32, []int64{2})
		n, _ := g.AddNode(OpAdd, a, b)
		if sideEffect {
			n.Attrs[AttrSideEffect] = true
		}
		if _, err := g.AddNode(OpOutput, n.Outputs[0]); err != nil {
			t.Fatalf("AddNode output: %v", err)
		}
		return mustFingerprint(t, g)
	}
	if mk(false) == mk(true) {
		t.Fatal("side-effect attribute did not change the fingerprint")
	}
}

func TestFingerprintChangesWithShapeAndDType(t *testing.T) {
	mk := func(dt dtype.DType, shape []int64) string {
		g := NewGraph("meta")
		a, _ := g.AddValue(dt, shape)
		b, _ := g.AddValue(dt, shape)
		n, _ := g.AddNode(OpAdd, a, b)
		if _, err := g.AddNode(OpOutput, n.Outputs[0]); err != nil {
			t.Fatalf("AddNode output: %v", err)
		}
		return mustFingerprint(t, g)
	}
	base := mk(dtype.Float32, []int64{2})
	if base == mk(dtype.Float64, []int64{2}) {
		t.Fatal("dtype change did not change the fingerprint")
	}
	if base == mk(dtype.Float32, []int64{3}) {
		t.Fatal("shape change did not change the fingerprint")
	}
}

func TestFingerprintExcludesConstantPayload(t *testing.T) {
	mk := func(data []float64) string {
		g := NewGraph("const")
		c := g.addValueUnchecked(dtype.Float32, []int64{int64(len(data))})
		n := &Node{ID: g.nextNodeID, Op: OpConstant, Outputs: []*Value{c}, Attrs: map[string]any{}}
		g.nextNodeID++
		c.From = n
		g.nodes[n.ID] = n
		g.nodeOrder = append(g.nodeOrder, n.ID)
		if err := g.SetConstantValue(c.ID, data); err != nil {
			t.Fatalf("SetConstantValue: %v", err)
		}
		if _, err := g.AddNode(OpOutput, c); err != nil {
			t.Fatalf("AddNode output: %v", err)
		}
		return mustFingerprint(t, g)
	}
	if mk([]float64{1, 2}) != mk([]float64{9, 8}) {
		t.Fatal("constant payload changed the fingerprint")
	}
}

func TestFingerprintChangesWhenConstantPresenceChanges(t *testing.T) {
	mk := func(constant bool) string {
		g := NewGraph("const-presence")
		c := g.addValueUnchecked(dtype.Float32, []int64{1})
		n := &Node{ID: g.nextNodeID, Op: OpConstant, Outputs: []*Value{c}, Attrs: map[string]any{}}
		g.nextNodeID++
		c.From = n
		g.nodes[n.ID] = n
		g.nodeOrder = append(g.nodeOrder, n.ID)
		if constant {
			if err := g.SetConstantValue(c.ID, []float64{1}); err != nil {
				t.Fatalf("SetConstantValue: %v", err)
			}
		}
		if _, err := g.AddNode(OpOutput, c); err != nil {
			t.Fatalf("AddNode output: %v", err)
		}
		return mustFingerprint(t, g)
	}
	if mk(true) == mk(false) {
		t.Fatal("constant presence did not change the fingerprint")
	}
}

func TestDumpOmitsConstantPayload(t *testing.T) {
	g := NewGraph("dump")
	c := g.addValueUnchecked(dtype.Float32, []int64{1})
	n := &Node{ID: g.nextNodeID, Op: OpConstant, Outputs: []*Value{c}, Attrs: map[string]any{constantValueKey: []float64{987654.321}}}
	g.nextNodeID++
	c.From = n
	g.nodes[n.ID] = n
	g.nodeOrder = append(g.nodeOrder, n.ID)
	if err := g.SetConstantValue(c.ID, []float64{987654.321}); err != nil {
		t.Fatalf("SetConstantValue: %v", err)
	}
	dump := g.Dump()
	if strings.Contains(dump, "987654.321") {
		t.Fatalf("dump leaked constant payload: %s", dump)
	}
	if !strings.Contains(dump, "constant=true") {
		t.Fatalf("dump should report constant presence: %s", dump)
	}
}

func TestFingerprintRejectsUnsupportedAttrType(t *testing.T) {
	g := NewGraph("bad-attr")
	a, _ := g.AddValue(dtype.Float32, []int64{2})
	b, _ := g.AddValue(dtype.Float32, []int64{2})
	n, _ := g.AddNode(OpAdd, a, b)
	n.Attrs["meta"] = map[string]int{"x": 1}
	if _, err := g.Fingerprint(); err == nil {
		t.Fatal("expected unsupported attribute type error")
	}
}

func TestFingerprintRejectsInvalidGraph(t *testing.T) {
	var nilGraph *Graph
	if _, err := nilGraph.Fingerprint(); err == nil {
		t.Fatal("expected nil graph error")
	}
	g := NewGraph("invalid")
	a, _ := g.AddValue(dtype.Float32, []int64{2})
	n, err := g.AddNode(OpAdd, a, a)
	if err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	n.Outputs[0] = nil
	if _, err := g.Fingerprint(); err == nil {
		t.Fatal("expected invalid graph error")
	}
}
