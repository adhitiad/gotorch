package compiler

import (
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
)

// Regression sesi bug-hunt 2026-12-12 (C6): kunci atribut berisi '=' atau
// ';' tidak boleh meniru pasangan atribut lain pada fingerprint.
func TestFingerprintAttrKeyEscaping(t *testing.T) {
	mk := func(attrs map[string]any) string {
		g := NewGraph("attrs")
		a, _ := g.AddValue(dtype.Float32, []int64{2})
		b, _ := g.AddValue(dtype.Float32, []int64{2})
		n, _ := g.AddNode(OpAdd, a, b)
		for k, v := range attrs {
			n.Attrs[k] = v
		}
		if _, err := g.AddNode(OpOutput, n.Outputs[0]); err != nil {
			t.Fatalf("AddNode output: %v", err)
		}
		return mustFingerprint(t, g)
	}
	a := mk(map[string]any{"side_effect": true, "x": false})
	b := mk(map[string]any{"side_effect=bool:true;x": false})
	if a == b {
		t.Fatal("fingerprint ambigu: kunci atribut tidak di-escape")
	}
}
