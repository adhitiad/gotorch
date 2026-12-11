package autograd

import (
	"context"
	"math"
	"reflect"
	"testing"

	"github.com/adhitiad/gotorch/src/tensor"
)

func TestMeanAndAxisReductions(t *testing.T) {
	ctx := context.Background()
	tape := NewTape()
	defer tape.Close()
	xv, _ := tensor.From([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	defer xv.Close()
	x, _ := tape.NewVariable(xv, true)
	m, err := tape.Mean(x)
	if err != nil {
		t.Fatal(err)
	}
	if err := tape.Backward(ctx, m); err != nil {
		t.Fatal(err)
	}
	g, _ := x.Grad()
	defer g.Close()
	gv, _ := tensor.Read[float64](g)
	for _, v := range gv {
		if math.Abs(v-1.0/6.0) > 1e-12 {
			t.Fatalf("mean grad = %v", gv)
		}
	}

	tape2 := NewTape()
	defer tape2.Close()
	x2, _ := tape2.NewVariable(xv, true)
	s0, err := tape2.SumAxis(x2, 0, false)
	if err != nil {
		t.Fatal(err)
	}
	ls0, _ := tape2.Sum(s0)
	if err := tape2.Backward(ctx, ls0); err != nil {
		t.Fatal(err)
	}
	g2, _ := x2.Grad()
	defer g2.Close()
	g2v, _ := tensor.Read[float64](g2)
	for _, v := range g2v {
		if math.Abs(v-1.0) > 1e-12 {
			t.Fatalf("sum axis0 grad = %v", g2v)
		}
	}

	tape3 := NewTape()
	defer tape3.Close()
	x3, _ := tape3.NewVariable(xv, true)
	m1, err := tape3.MeanAxis(x3, 1, false)
	if err != nil {
		t.Fatal(err)
	}
	lm1, _ := tape3.Sum(m1)
	if err := tape3.Backward(ctx, lm1); err != nil {
		t.Fatal(err)
	}
	g3, _ := x3.Grad()
	defer g3.Close()
	g3v, _ := tensor.Read[float64](g3)
	for _, v := range g3v {
		if math.Abs(v-1.0/3.0) > 1e-12 {
			t.Fatalf("mean axis1 grad = %v", g3v)
		}
	}
}

func TestMatMulBackward(t *testing.T) {
	ctx := context.Background()
	tape := NewTape()
	defer tape.Close()
	av, _ := tensor.From([]float64{1, 2, 3, 4}, 2, 2)
	bv, _ := tensor.From([]float64{5, 6, 7, 8}, 2, 2)
	defer av.Close()
	defer bv.Close()
	a, _ := tape.NewVariable(av, true)
	b, _ := tape.NewVariable(bv, true)
	c, err := tape.MatMul(a, b)
	if err != nil {
		t.Fatal(err)
	}
	loss, _ := tape.Sum(c)
	if err := tape.Backward(ctx, loss); err != nil {
		t.Fatal(err)
	}
	ga, _ := a.Grad()
	gb, _ := b.Grad()
	defer ga.Close()
	defer gb.Close()
	gav, _ := tensor.Read[float64](ga)
	gbv, _ := tensor.Read[float64](gb)
	// gradA = ones(2,2) @ B^T = [[11,15],[11,15]]
	// gradB = A^T @ ones(2,2) = [[4,4],[6,6]]
	wantA := []float64{11, 15, 11, 15}
	wantB := []float64{4, 4, 6, 6}
	if !reflect.DeepEqual(gav, wantA) {
		t.Fatalf("gradA=%v", gav)
	}
	if !reflect.DeepEqual(gbv, wantB) {
		t.Fatalf("gradB=%v", gbv)
	}
}

func TestReshapeAndTransposeBackward(t *testing.T) {
	ctx := context.Background()
	tape := NewTape()
	defer tape.Close()
	xv, _ := tensor.From([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	defer xv.Close()
	x, _ := tape.NewVariable(xv, true)
	r, err := tape.Reshape(x, 3, 2)
	if err != nil {
		t.Fatal(err)
	}
	l, _ := tape.Sum(r)
	if err := tape.Backward(ctx, l); err != nil {
		t.Fatal(err)
	}
	g, _ := x.Grad()
	defer g.Close()
	gs, _ := g.Metadata()
	if !reflect.DeepEqual(gs.Shape().Dims(), []int64{2, 3}) {
		t.Fatalf("reshape grad shape=%v", gs.Shape().Dims())
	}

	tape2 := NewTape()
	defer tape2.Close()
	x2, _ := tape2.NewVariable(xv, true)
	tr, err := tape2.Transpose(x2, 1, 0)
	if err != nil {
		t.Fatal(err)
	}
	l2, _ := tape2.Sum(tr)
	if err := tape2.Backward(ctx, l2); err != nil {
		t.Fatal(err)
	}
	g2, _ := x2.Grad()
	defer g2.Close()
	g2v, _ := tensor.Read[float64](g2)
	for _, v := range g2v {
		if math.Abs(v-1) > 1e-12 {
			t.Fatalf("transpose grad=%v", g2v)
		}
	}
	g2s, _ := g2.Metadata()
	if !reflect.DeepEqual(g2s.Shape().Dims(), []int64{2, 3}) {
		t.Fatalf("transpose grad shape=%v", g2s.Shape().Dims())
	}
}
