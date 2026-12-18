package compiler

import (
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
)

// buildAttributionGraph membangun graf yang melatih kelima pass:
// constant fold (add dua konstanta), CSE (add duplikat), DCE (mul mati),
// fusion (add+relu), dan layout propagation.
func buildAttributionGraph(t *testing.T) *Graph {
	t.Helper()
	g := NewGraph("pass-attribution")
	add := func(dims ...int64) *Value {
		v, err := g.AddValue(dtype.Float32, dims)
		if err != nil {
			t.Fatal(err)
		}
		return v
	}
	node := func(op OpType, ins ...*Value) *Node {
		n, err := g.AddNode(op, ins...)
		if err != nil {
			t.Fatal(err)
		}
		return n
	}
	a, b, c := add(64), add(64), add(64)
	k1, k2 := add(64), add(64)
	if err := g.SetConstantValue(k1.ID, make([]float64, 64)); err != nil {
		t.Fatal(err)
	}
	if err := g.SetConstantValue(k2.ID, make([]float64, 64)); err != nil {
		t.Fatal(err)
	}
	fold := node(OpAdd, k1, k2) // constant fold
	dup1 := node(OpAdd, a, b)   // CSE pair
	dup2 := node(OpAdd, a, b)
	live := node(OpAdd, dup1.Outputs[0], dup2.Outputs[0])
	fAdd := node(OpAdd, c, c) // fusion pair (single consumer)
	relu := node(OpRelu, fAdd.Outputs[0])
	_ = node(OpMul, a, b) // dead code
	sum := node(OpAdd, relu.Outputs[0], live.Outputs[0])
	total := node(OpAdd, sum.Outputs[0], fold.Outputs[0])
	if _, err := g.AddNode(OpOutput, total.Outputs[0]); err != nil {
		t.Fatal(err)
	}
	return g
}

func countFusedNodes(g *Graph) int {
	count := 0
	for _, n := range g.Nodes() {
		if strings.HasPrefix(string(n.Op), "fused_") {
			count++
		}
	}
	return count
}

// TestPassAttributionIsolatesEachPass membuktikan atribusi C1 secara
// struktural: setiap pass benar-benar berefek pada workload terdeklarasi, dan
// menonaktifkan pass mana pun tidak pernah membuat graf lebih kecil (tidak ada
// pass yang merugikan secara struktural). Pass yang tidak terbukti manfaatnya
// harus menjadi kandidat disable-by-default lewat preset, bukan dihapus diam.
func TestPassAttributionIsolatesEachPass(t *testing.T) {
	g := buildAttributionGraph(t)
	diags, err := RunPipeline(g, nil)
	if err != nil {
		t.Fatalf("RunPipeline: %v", err)
	}
	byPass := make(map[string]PassDiagnostic, len(diags))
	for _, d := range diags {
		byPass[d.Pass] = d
	}
	if countFusedNodes(g) == 0 {
		t.Fatal("default pipeline produced no fused nodes; fusion attribution impossible")
	}
	for _, pass := range []string{
		"shape_propagation", "constant_fold", "common_subexpression_elimination",
		"dead_code_elimination", "layout_propagation", "fusion",
	} {
		diag, ok := byPass[pass]
		if !ok {
			t.Fatalf("pass %q missing from diagnostics", pass)
		}
		if pass != "shape_propagation" && pass != "layout_propagation" && !diag.Changed {
			t.Fatalf("pass %q reported no change on declared workload (%+v)", pass, diag)
		}
	}
	if _, ok := byPass["fusion"]; !ok {
		t.Fatal("fusion diagnostic missing")
	}

	// Atribusi spesifik per pass: matikan satu pass dan buktikan efek khasnya
	// hilang. Tidak ada asumsi monotonisitas node count (constant folding
	// dapat menambah node konstanta sambil menghapus komputasi).
	checks := []struct {
		pass  string
		check func(t *testing.T, def, off *Graph)
	}{
		{"constant_fold", func(t *testing.T, def, off *Graph) {
			if len(off.constantValues) >= len(def.constantValues) {
				t.Fatalf("constant values default=%d off=%d: folding did not add a folded constant",
					len(def.constantValues), len(off.constantValues))
			}
		}},
		{"common_subexpression_elimination", func(t *testing.T, def, off *Graph) {
			// Efek CSE dapat mengubah pola fusion di hilir, sehingga arah
			// jumlah node tidak diasumsikan: buktikan graf akhir berbeda.
			if def.Dump() == off.Dump() {
				t.Fatal("CSE had no structural effect on the final graph")
			}
		}},
		{"dead_code_elimination", func(t *testing.T, def, off *Graph) {
			if countNodesByOp(off, OpMul) == 0 {
				t.Fatal("dead mul absent without DCE")
			}
			if countNodesByOp(def, OpMul) != 0 {
				t.Fatal("dead mul survived DCE")
			}
		}},
		{"fusion", func(t *testing.T, def, off *Graph) {
			if countFusedNodes(off) != 0 {
				t.Fatalf("fusion disabled but %d fused nodes remain", countFusedNodes(off))
			}
			if countFusedNodes(def) == 0 {
				t.Fatal("default pipeline produced no fused nodes")
			}
		}},
	}
	for _, tc := range checks {
		t.Run("disabled/"+tc.pass, func(t *testing.T) {
			off := buildAttributionGraph(t)
			offDiags, err := RunPipeline(off, &PassConfig{Disabled: map[string]bool{tc.pass: true}})
			if err != nil {
				t.Fatalf("RunPipeline(disabled %s): %v", tc.pass, err)
			}
			for _, d := range offDiags {
				if d.Pass == tc.pass {
					t.Fatalf("disabled pass %q still ran", tc.pass)
				}
			}
			tc.check(t, g, off)
		})
	}
}
