package autograd

import (
	"context"
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func mustTensorF64(t *testing.T, vals []float64, dims ...int64) *tensor.Tensor {
	t.Helper()
	out, err := tensor.From(vals, dims...)
	if err != nil {
		t.Fatal(err)
	}
	return out
}

func readF64(t *testing.T, v *tensor.Tensor) []float64 {
	t.Helper()
	got, err := tensor.Read[float64](v)
	if err != nil {
		t.Fatal(err)
	}
	return got
}

func assertCloseSlice(t *testing.T, got, want []float64, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("len got=%d want=%d got=%v want=%v", len(got), len(want), got, want)
	}
	for i := range want {
		if math.Abs(got[i]-want[i]) > tol {
			t.Fatalf("idx %d got=%v want=%v", i, got, want)
		}
	}
}

func TestBroadcastShapeValidation(t *testing.T) {
	cases := []struct {
		name       string
		a, b, want []int64
		wantErr    bool
	}{
		{"scalar-scalar", nil, nil, nil, false},
		{"scalar-vector", nil, []int64{3}, []int64{3}, false},
		{"vector-matrix", []int64{3}, []int64{2, 3}, []int64{2, 3}, false},
		{"singleton", []int64{2, 1}, []int64{1, 3}, []int64{2, 3}, false},
		{"higher-rank", []int64{1, 3, 1}, []int64{2, 1, 4}, []int64{2, 3, 4}, false},
		{"incompatible", []int64{2, 3}, []int64{2, 4}, nil, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := broadcastShape(tc.a, tc.b)
			if tc.wantErr {
				if !errors.Is(err, errs.ErrGradientShapeMismatch) {
					t.Fatalf("err=%v want ErrGradientShapeMismatch", err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if len(got) != len(tc.want) {
				t.Fatalf("got=%v want=%v", got, tc.want)
			}
			for i := range got {
				if got[i] != tc.want[i] {
					t.Fatalf("got=%v want=%v", got, tc.want)
				}
			}
		})
	}
}

func TestBroadcastForwardBackwardCombinations(t *testing.T) {
	ctx := context.Background()
	// scalar + vector
	t.Run("scalar-vector", func(t *testing.T) {
		tape := NewTape()
		defer tape.Close()
		aT := mustTensorF64(t, []float64{2}, 1)
		bT := mustTensorF64(t, []float64{1, 2, 3}, 3)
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
		assertCloseSlice(t, readF64(t, ga), []float64{3}, 1e-12)
		assertCloseSlice(t, readF64(t, gb), []float64{1, 1, 1}, 1e-12)
	})

	// vector [3] + matrix [2,3]
	t.Run("vector-matrix", func(t *testing.T) {
		tape := NewTape()
		defer tape.Close()
		aT := mustTensorF64(t, []float64{1, 2, 3}, 3)
		bT := mustTensorF64(t, []float64{10, 20, 30, 40, 50, 60}, 2, 3)
		defer aT.Close()
		defer bT.Close()
		a, _ := tape.NewVariable(aT, true)
		b, _ := tape.NewVariable(bT, true)
		y, err := tape.Mul(a, b)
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
		// d/d a_j = sum_i b_{i,j} = [50,70,90]
		assertCloseSlice(t, readF64(t, ga), []float64{50, 70, 90}, 1e-12)
		assertCloseSlice(t, readF64(t, gb), []float64{1, 2, 3, 1, 2, 3}, 1e-12)
	})

	// singleton [2,1] + [1,3]
	t.Run("singleton-matrix", func(t *testing.T) {
		tape := NewTape()
		defer tape.Close()
		aT := mustTensorF64(t, []float64{1, 2}, 2, 1)
		bT := mustTensorF64(t, []float64{10, 20, 30}, 1, 3)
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
		assertCloseSlice(t, readF64(t, ga), []float64{3, 3}, 1e-12)
		assertCloseSlice(t, readF64(t, gb), []float64{2, 2, 2}, 1e-12)
	})

	// higher rank [2,1,3] + [1,4,3] -> [2,4,3]
	t.Run("higher-rank", func(t *testing.T) {
		tape := NewTape()
		defer tape.Close()
		aVals := make([]float64, 2*1*3)
		for i := range aVals {
			aVals[i] = float64(i + 1)
		}
		bVals := make([]float64, 1*4*3)
		for i := range bVals {
			bVals[i] = float64(i+1) * 0.1
		}
		aT := mustTensorF64(t, aVals, 2, 1, 3)
		bT := mustTensorF64(t, bVals, 1, 4, 3)
		defer aT.Close()
		defer bT.Close()
		a, _ := tape.NewVariable(aT, true)
		b, _ := tape.NewVariable(bT, true)
		y, err := tape.Add(a, b)
		if err != nil {
			t.Fatal(err)
		}
		m, _ := y.Value()
		ms, _ := m.Metadata()
		if got := ms.Shape().Dims(); len(got) != 3 || got[0] != 2 || got[1] != 4 || got[2] != 3 {
			t.Fatalf("shape=%v", got)
		}
		m.Close()
		loss, _ := tape.Sum(y)
		if err := tape.Backward(ctx, loss); err != nil {
			t.Fatal(err)
		}
		ga, _ := a.Grad()
		gb, _ := b.Grad()
		defer ga.Close()
		defer gb.Close()
		// a broadcast along dim1 (size4): each element gets grad 4
		gaV := readF64(t, ga)
		for i, v := range gaV {
			if math.Abs(v-4) > 1e-12 {
				t.Fatalf("ga[%d]=%v", i, v)
			}
		}
		// b broadcast along dim0 (size2): each element gets grad 2
		gbV := readF64(t, gb)
		for i, v := range gbV {
			if math.Abs(v-2) > 1e-12 {
				t.Fatalf("gb[%d]=%v", i, v)
			}
		}
	})
}

func TestReductionAxisKeepDimsAndAllAxes(t *testing.T) {
	ctx := context.Background()
	xv := mustTensorF64(t, []float64{1, 2, 3, 4, 5, 6}, 2, 3)
	defer xv.Close()

	// single axis, keepDims
	t.Run("sum-axis0-keepdims", func(t *testing.T) {
		tape := NewTape()
		defer tape.Close()
		x, _ := tape.NewVariable(xv, true)
		y, err := tape.SumAxes(x, []int{0}, true)
		if err != nil {
			t.Fatal(err)
		}
		v, _ := y.Value()
		defer v.Close()
		ms, _ := v.Metadata()
		if got := ms.Shape().Dims(); len(got) != 2 || got[0] != 1 || got[1] != 3 {
			t.Fatalf("shape=%v", got)
		}
		assertCloseSlice(t, readF64(t, v), []float64{5, 7, 9}, 1e-12)
		l, _ := tape.Sum(y)
		if err := tape.Backward(ctx, l); err != nil {
			t.Fatal(err)
		}
		g, _ := x.Grad()
		defer g.Close()
		assertCloseSlice(t, readF64(t, g), []float64{1, 1, 1, 1, 1, 1}, 1e-12)
	})

	// multiple axes
	t.Run("sum-multi-axis", func(t *testing.T) {
		tape := NewTape()
		defer tape.Close()
		x, _ := tape.NewVariable(xv, true)
		y, err := tape.SumAxes(x, []int{0, 1}, false)
		if err != nil {
			t.Fatal(err)
		}
		v, _ := y.Value()
		defer v.Close()
		assertCloseSlice(t, readF64(t, v), []float64{21}, 1e-12)
		if err := tape.Backward(ctx, y); err != nil {
			t.Fatal(err)
		}
		g, _ := x.Grad()
		defer g.Close()
		assertCloseSlice(t, readF64(t, g), []float64{1, 1, 1, 1, 1, 1}, 1e-12)
	})

	// all axes (empty axes slice)
	t.Run("mean-all-axes", func(t *testing.T) {
		tape := NewTape()
		defer tape.Close()
		x, _ := tape.NewVariable(xv, true)
		y, err := tape.MeanAxes(x, nil, false)
		if err != nil {
			t.Fatal(err)
		}
		v, _ := y.Value()
		defer v.Close()
		assertCloseSlice(t, readF64(t, v), []float64{3.5}, 1e-12)
		if err := tape.Backward(ctx, y); err != nil {
			t.Fatal(err)
		}
		g, _ := x.Grad()
		defer g.Close()
		want := 1.0 / 6.0
		for _, gv := range readF64(t, g) {
			if math.Abs(gv-want) > 1e-12 {
				t.Fatalf("grad=%v want=%v", gv, want)
			}
		}
	})

	// mean multi-axis keepDims
	t.Run("mean-axis1-keepdims", func(t *testing.T) {
		tape := NewTape()
		defer tape.Close()
		x, _ := tape.NewVariable(xv, true)
		y, err := tape.MeanAxes(x, []int{1}, true)
		if err != nil {
			t.Fatal(err)
		}
		v, _ := y.Value()
		defer v.Close()
		ms, _ := v.Metadata()
		if got := ms.Shape().Dims(); len(got) != 2 || got[0] != 2 || got[1] != 1 {
			t.Fatalf("shape=%v", got)
		}
		assertCloseSlice(t, readF64(t, v), []float64{2, 5}, 1e-12)
		l, _ := tape.Sum(y)
		if err := tape.Backward(ctx, l); err != nil {
			t.Fatal(err)
		}
		g, _ := x.Grad()
		defer g.Close()
		for _, gv := range readF64(t, g) {
			if math.Abs(gv-1.0/3.0) > 1e-12 {
				t.Fatalf("grad=%v", gv)
			}
		}
	})
}

func TestReductionEmptyInput(t *testing.T) {
	// empty tensor: shape [0]
	empty, err := tensor.From([]float64{}, 0)
	if err != nil {
		// Pembuatan tensor kosong didukung di semua platform CI (lihat
		// juga T27.2 untuk [0,3]); kegagalan di sini adalah regresi nyata,
		// bukan kondisi untuk di-skip diam-diam.
		t.Fatalf("empty tensor not supported: %v", err)
	}
	defer empty.Close()
	tape := NewTape()
	defer tape.Close()
	x, err := tape.NewVariable(empty, true)
	if err != nil {
		t.Fatal(err)
	}
	// sum of empty -> 0
	s, err := tape.Sum(x)
	if err != nil {
		t.Fatalf("sum empty: %v", err)
	}
	sv, _ := s.Value()
	defer sv.Close()
	assertCloseSlice(t, readF64(t, sv), []float64{0}, 1e-12)
	// mean of empty -> error
	tape2 := NewTape()
	defer tape2.Close()
	x2, _ := tape2.NewVariable(empty, true)
	if _, err := tape2.Mean(x2); err == nil {
		t.Fatal("expected mean empty error")
	}
}

func numericalGrad(t *testing.T, xVals []float64, shape []int64, f func(*tensor.Tensor) float64) []float64 {
	t.Helper()
	eps := 1e-5
	grad := make([]float64, len(xVals))
	for i := range xVals {
		xp := append([]float64(nil), xVals...)
		xm := append([]float64(nil), xVals...)
		xp[i] += eps
		xm[i] -= eps
		tp := mustTensorF64(t, xp, shape...)
		tm := mustTensorF64(t, xm, shape...)
		lp := f(tp)
		lm := f(tm)
		tp.Close()
		tm.Close()
		grad[i] = (lp - lm) / (2 * eps)
	}
	return grad
}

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
