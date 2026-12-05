package autograd

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/tensor"
)

func TestShapeIndexingAutogradSmoke(t *testing.T) {
	ctx := context.Background()
	tape := NewTape()
	defer tape.Close()
	a, _ := tensor.From([]float64{1, 2, 3}, 3)
	b, _ := tensor.From([]float64{4, 5, 6}, 3)
	defer a.Close()
	defer b.Close()
	va, _ := tape.NewVariable(a, true)
	vb, _ := tape.NewVariable(b, true)

	cat, err := tape.Concat([]*Variable{va, vb}, 0)
	if err != nil {
		t.Fatal(err)
	}
	sum, err := tape.Sum(cat)
	if err != nil {
		t.Fatal(err)
	}
	if err := tape.Backward(ctx, sum); err != nil {
		t.Fatal(err)
	}
	ga, _ := va.Grad()
	defer ga.Close()
	gav, _ := tensor.Read[float64](ga)
	if gav[0] != 1 || gav[2] != 1 {
		t.Fatalf("concat grad=%v", gav)
	}

	tape2 := NewTape()
	defer tape2.Close()
	cond, _ := tensor.From([]float64{1, 0, 1}, 3)
	x, _ := tensor.From([]float64{10, 20, 30}, 3)
	y, _ := tensor.From([]float64{-1, -2, -3}, 3)
	defer cond.Close()
	defer x.Close()
	defer y.Close()
	vc, _ := tape2.NewVariable(cond, false)
	vx, _ := tape2.NewVariable(x, true)
	vy, _ := tape2.NewVariable(y, true)
	w, err := tape2.Where(vc, vx, vy)
	if err != nil {
		t.Fatal(err)
	}
	s2, err := tape2.Sum(w)
	if err != nil {
		t.Fatal(err)
	}
	if err := tape2.Backward(ctx, s2); err != nil {
		t.Fatal(err)
	}
	gx, _ := vx.Grad()
	defer gx.Close()
	gxv, _ := tensor.Read[float64](gx)
	if gxv[0] != 1 || gxv[1] != 0 || gxv[2] != 1 {
		t.Fatalf("where grad x=%v", gxv)
	}
}
