package autograd

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/tensor"
)

func TestFiniteDifferenceBroadcastGrad(t *testing.T) {
	ctx := context.Background()
	// a[2,1] + b[1,3] -> sum
	aVals := []float64{1.5, -2.0}
	bVals := []float64{0.5, 1.0, -1.5}
	aShape := []int64{2, 1}
	bShape := []int64{1, 3}

	// analytical
	tape := NewTape()
	defer tape.Close()
	aT := mustTensorF64(t, aVals, aShape...)
	bT := mustTensorF64(t, bVals, bShape...)
	defer aT.Close()
	defer bT.Close()
	a, _ := tape.NewVariable(aT, true)
	b, _ := tape.NewVariable(bT, true)
	y, err := tape.Add(a, b)
	if err != nil {
		t.Fatal(err)
	}
	loss, _ := tape.Sum(y)
	if err := tape.Backward(ctx, loss); err != nil {
		t.Fatal(err)
	}
	ga, _ := a.Grad()
	gb, _ := b.Grad()
	defer ga.Close()
	defer gb.Close()

	numGa := numericalGrad(t, aVals, aShape, func(x *tensor.Tensor) float64 {
		bt := mustTensorF64(t, bVals, bShape...)
		defer bt.Close()
		out, err := addNumberTensors(x, bt)
		if err != nil {
			t.Fatal(err)
		}
		defer out.Close()
		s, err := sumNumberTensor(out)
		if err != nil {
			t.Fatal(err)
		}
		defer s.Close()
		v := readF64(t, s)
		return v[0]
	})
	numGb := numericalGrad(t, bVals, bShape, func(x *tensor.Tensor) float64 {
		at := mustTensorF64(t, aVals, aShape...)
		defer at.Close()
		out, err := addNumberTensors(at, x)
		if err != nil {
			t.Fatal(err)
		}
		defer out.Close()
		s, err := sumNumberTensor(out)
		if err != nil {
			t.Fatal(err)
		}
		defer s.Close()
		v := readF64(t, s)
		return v[0]
	})
	assertCloseSlice(t, readF64(t, ga), numGa, 1e-4)
	assertCloseSlice(t, readF64(t, gb), numGb, 1e-4)
}

func TestFiniteDifferenceReductionGrad(t *testing.T) {
	ctx := context.Background()
	xVals := []float64{1, 2, 3, 4, 5, 6}
	shape := []int64{2, 3}

	// mean axis 1
	tape := NewTape()
	defer tape.Close()
	xT := mustTensorF64(t, xVals, shape...)
	defer xT.Close()
	x, _ := tape.NewVariable(xT, true)
	y, err := tape.MeanAxes(x, []int{1}, false)
	if err != nil {
		t.Fatal(err)
	}
	loss, _ := tape.Sum(y)
	if err := tape.Backward(ctx, loss); err != nil {
		t.Fatal(err)
	}
	g, _ := x.Grad()
	defer g.Close()

	numG := numericalGrad(t, xVals, shape, func(in *tensor.Tensor) float64 {
		out, err := reduceAxesNumberTensor(in, []int{1}, false, true)
		if err != nil {
			t.Fatal(err)
		}
		defer out.Close()
		s, err := sumNumberTensor(out)
		if err != nil {
			t.Fatal(err)
		}
		defer s.Close()
		return readF64(t, s)[0]
	})
	assertCloseSlice(t, readF64(t, g), numG, 1e-4)
}
