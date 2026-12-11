package compiler

import (
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
)

func TestBatchedMatMulConstantFold(t *testing.T) {
	g := NewGraph("t52-batched-fold")
	a, _ := g.AddValue(dtype.Float32, []int64{2, 2, 2})
	b, _ := g.AddValue(dtype.Float32, []int64{2, 2})
	if err := g.SetConstantValue(a.ID, []float64{1, 0, 0, 1, 1, 2, 3, 4}); err != nil {
		t.Fatalf("SetConstantValue a: %v", err)
	}
	if err := g.SetConstantValue(b.ID, []float64{1, 1, 1, 1}); err != nil {
		t.Fatalf("SetConstantValue b: %v", err)
	}
	if _, err := g.AddNode(OpMatMul, a, b); err != nil {
		t.Fatalf("AddNode matmul: %v", err)
	}
	if err := ConstantFold(g); err != nil {
		t.Fatalf("ConstantFold batched matmul: %v", err)
	}
	want := []float64{1, 1, 1, 1, 3, 3, 7, 7}
	found := false
	for _, node := range g.Nodes() {
		if node.Op != OpConstant {
			continue
		}
		data, ok := g.GetConstantValue(node.Outputs[0].ID)
		if !ok || len(data) != len(want) {
			continue
		}
		match := true
		for i := range want {
			if data[i] != want[i] {
				match = false
			}
		}
		found = found || match
	}
	if !found {
		t.Fatalf("batched fold result %v not found", want)
	}
}
