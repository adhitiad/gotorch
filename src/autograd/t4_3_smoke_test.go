package autograd

import (
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/tensor"
)

func TestNewUnaryBinaryOps(t *testing.T) {
	tape := NewTape()
	defer tape.Close()
	xv, _ := tensor.From([]float64{-1, 0, 2}, 3)
	yv, _ := tensor.From([]float64{2, 3, 4}, 3)
	defer xv.Close()
	defer yv.Close()
	x, _ := tape.NewVariable(xv, true)
	y, _ := tape.NewVariable(yv, true)

	r, err := tape.ReLU(x)
	if err != nil {
		t.Fatal(err)
	}
	rvT, _ := r.Value()
	defer rvT.Close()
	rv, _ := tensor.Read[float64](rvT)
	if rv[0] != 0 || rv[2] != 2 {
		t.Fatalf("relu=%v", rv)
	}

	s, err := tape.Sigmoid(x)
	if err != nil {
		t.Fatal(err)
	}
	svT, _ := s.Value()
	defer svT.Close()
	sv, _ := tensor.Read[float64](svT)
	if math.Abs(sv[1]-0.5) > 1e-6 {
		t.Fatalf("sigmoid=%v", sv)
	}

	mx, err := tape.Max(x, y)
	if err != nil {
		t.Fatal(err)
	}
	mvT, _ := mx.Value()
	defer mvT.Close()
	mv, _ := tensor.Read[float64](mvT)
	if mv[0] != 2 || mv[2] != 4 {
		t.Fatalf("max=%v", mv)
	}

	g, err := tape.Gt(y, x)
	if err != nil {
		t.Fatal(err)
	}
	gvT, _ := g.Value()
	defer gvT.Close()
	gv, _ := tensor.Read[float64](gvT)
	if gv[0] != 1 || gv[1] != 1 {
		t.Fatalf("gt=%v", gv)
	}
}
