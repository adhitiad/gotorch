package autograd

import (
	"context"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// T27.2: pola broadcast yang belum terpin gradcheck per-op (Sub/Div),
// broadcast skalar sejati (rank-0), dan reduksi pada input rank-0.
func TestT272BroadcastDivSubAndScalarGradcheck(t *testing.T) {
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		dt := dt
		t.Run(dt.String(), func(t *testing.T) {
			x := gradcheckTensor(t, dt, []int64{2, 3}, func(i int) float64 { return 0.4 + float64(i)*0.1 })
			defer x.Close()
			bias := gradcheckTensor(t, dt, []int64{1, 3}, func(i int) float64 { return -0.2 + float64(i)*0.05 })
			defer bias.Close()
			scale := gradcheckTensor(t, dt, []int64{2, 1}, func(i int) float64 { return 1.5 + float64(i)*0.3 })
			defer scale.Close()
			vec := gradcheckTensor(t, dt, []int64{3}, func(i int) float64 { return 0.1 * float64(i+1) })
			defer vec.Close()

			runGradcheckOp(t, dt, x, func(_ context.Context, tape *Tape, v *Variable) (*Variable, error) {
				bv, err := tape.NewVariable(bias, false)
				if err != nil {
					return nil, err
				}
				y, err := tape.Sub(v, bv)
				if err != nil {
					return nil, err
				}
				return tape.Sum(y)
			})
			runGradcheckOp(t, dt, x, func(_ context.Context, tape *Tape, v *Variable) (*Variable, error) {
				sv, err := tape.NewVariable(scale, false)
				if err != nil {
					return nil, err
				}
				y, err := tape.Div(v, sv)
				if err != nil {
					return nil, err
				}
				return tape.Sum(y)
			})

			// Broadcast skalar sejati (rank-0) terhadap vektor.
			scalar := gradcheckTensor(t, dt, []int64{}, func(i int) float64 { return 1.5 })
			defer scalar.Close()
			if meta, err := scalar.Metadata(); err != nil || meta.Shape().Rank() != 0 {
				t.Fatalf("scalar fixture rank check: meta=%v err=%v", meta, err)
			}
			runGradcheckOp(t, dt, scalar, func(_ context.Context, tape *Tape, v *Variable) (*Variable, error) {
				vv, err := tape.NewVariable(vec, false)
				if err != nil {
					return nil, err
				}
				y, err := tape.Add(v, vv)
				if err != nil {
					return nil, err
				}
				return tape.Sum(y)
			})
			// Reduksi atas input rank-0.
			runGradcheckOp(t, dt, scalar, func(_ context.Context, tape *Tape, v *Variable) (*Variable, error) {
				return tape.Sum(v)
			})
		})
	}
}

// T27.2: reduksi singleton dan sumbu negatif ter-gradcheck; reduksi kosong
// berperilaku analitik; axis duplikat/di luar rentang ditolak.
func TestT272ReductionSingletonEmptyNegativeAxis(t *testing.T) {
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		dt := dt
		t.Run(dt.String(), func(t *testing.T) {
			single := gradcheckTensor(t, dt, []int64{1, 1}, func(i int) float64 { return 2.0 })
			defer single.Close()
			runGradcheckOp(t, dt, single, func(_ context.Context, tape *Tape, v *Variable) (*Variable, error) {
				return tape.SumAxes(v, []int{0, 1}, false)
			})
			runGradcheckOp(t, dt, single, func(_ context.Context, tape *Tape, v *Variable) (*Variable, error) {
				y, err := tape.MeanAxes(v, []int{1}, true)
				if err != nil {
					return nil, err
				}
				return tape.Sum(y)
			})

			x := gradcheckTensor(t, dt, []int64{2, 3}, func(i int) float64 { return 0.3 + float64(i)*0.1 })
			defer x.Close()
			runGradcheckOp(t, dt, x, func(_ context.Context, tape *Tape, v *Variable) (*Variable, error) {
				y, err := tape.SumAxes(v, []int{-1}, false)
				if err != nil {
					return nil, err
				}
				return tape.Sum(y)
			})
		})
	}

	// Input kosong [0,3]: SumAxes menghasilkan 0 dengan gradien kosong;
	// MeanAxes menolak (pembagi nol); axis duplikat/keluar rentang ditolak.
	tape := NewTape()
	defer tape.Close()
	ctx := context.Background()
	empty := mustTensorF64(t, []float64{}, 0, 3)
	defer empty.Close()
	x, err := tape.NewVariable(empty, true)
	if err != nil {
		t.Fatal(err)
	}
	sumY, err := tape.SumAxes(x, []int{0}, false)
	if err != nil {
		t.Fatalf("SumAxes empty: %v", err)
	}
	sv, err := sumY.Value()
	if err != nil {
		t.Fatal(err)
	}
	// Sum over the empty axis 0 of [0,3] yields one zero per remaining column.
	assertCloseSlice(t, readF64(t, sv), []float64{0, 0, 0}, 1e-12)
	_ = sv.Close()
	if err := tape.Backward(ctx, sumY); err != nil {
		t.Fatal(err)
	}
	g, err := x.Grad()
	if err != nil {
		t.Fatal(err)
	}
	if got := readF64(t, g); len(got) != 0 {
		t.Fatalf("empty grad len=%d want 0", len(got))
	}
	_ = g.Close()
	if _, err := tape.MeanAxes(x, []int{0}, false); err == nil {
		t.Fatal("MeanAxes of empty input: expected error")
	}
	if _, err := tape.SumAxes(x, []int{0, 0}, false); err == nil {
		t.Fatal("SumAxes duplicate axis: expected error")
	}
	if _, err := tape.SumAxes(x, []int{7}, false); err == nil {
		t.Fatal("SumAxes out-of-range axis: expected error")
	}
}

// T27.2: input non-contiguous (view hasil Transpose level tensor) dan View
// snapshot bekerja berdasarkan nilai logis, bukan layout storage pemanggil.
func TestT272NonContiguousAndViewSnapshot(t *testing.T) {
	ctx := context.Background()
	base := mustTensorF64(t, []float64{1, 2, 3, 4, 5, 6}, 2, 3)
	defer base.Close()
	transposed, err := base.Transpose(1, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = transposed.Close() }()

	tape := NewTape()
	defer tape.Close()
	v, err := tape.NewVariable(transposed, true)
	if err != nil {
		t.Fatal(err)
	}
	onesT := mustTensorF64(t, []float64{1, 1, 1, 1, 1, 1}, 3, 2)
	defer onesT.Close()
	ones, err := tape.NewVariable(onesT, false)
	if err != nil {
		t.Fatal(err)
	}
	y, err := tape.Mul(v, ones)
	if err != nil {
		t.Fatal(err)
	}
	loss, err := tape.Sum(y)
	if err != nil {
		t.Fatal(err)
	}
	if err := tape.Backward(ctx, loss); err != nil {
		t.Fatal(err)
	}
	g, err := v.Grad()
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	meta, err := g.Metadata()
	if err != nil {
		t.Fatal(err)
	}
	if dims := meta.Shape().Dims(); len(dims) != 2 || dims[0] != 3 || dims[1] != 2 {
		t.Fatalf("non-contiguous grad shape=%v want [3 2]", dims)
	}
	assertCloseSlice(t, readF64(t, g), []float64{1, 1, 1, 1, 1, 1}, 1e-12)

	// View adalah alias snapshot: gradien mengalir ke shape asal.
	tape2 := NewTape()
	defer tape2.Close()
	xT := mustTensorF64(t, []float64{1, 2, 3, 4, 5, 6}, 2, 3)
	defer xT.Close()
	x, err := tape2.NewVariable(xT, true)
	if err != nil {
		t.Fatal(err)
	}
	measured, err := tape2.View(x, 3, 2)
	if err != nil {
		t.Fatal(err)
	}
	loss2, err := tape2.Sum(measured)
	if err != nil {
		t.Fatal(err)
	}
	if err := tape2.Backward(ctx, loss2); err != nil {
		t.Fatal(err)
	}
	g2, err := x.Grad()
	if err != nil {
		t.Fatal(err)
	}
	defer g2.Close()
	assertCloseSlice(t, readF64(t, g2), []float64{1, 1, 1, 1, 1, 1}, 1e-12)
}

// T27.2: operasi shape/index yang tidak valid gagal tanpa merusak graf yang
// sudah valid dan tanpa mengubah gradien yang sudah ter-commit.
func TestT272InvalidShapeOpsLeaveGraphIntact(t *testing.T) {
	ctx := context.Background()
	tape := NewTape()
	defer tape.Close()

	xT := mustTensorF64(t, []float64{0.5, 1, 1.5, 2, 2.5, 3}, 2, 3)
	defer xT.Close()
	yT := mustTensorF64(t, []float64{1, 2, 3, 4}, 2, 2)
	defer yT.Close()
	x, err := tape.NewVariable(xT, true)
	if err != nil {
		t.Fatal(err)
	}
	y, err := tape.NewVariable(yT, true)
	if err != nil {
		t.Fatal(err)
	}
	squared, err := tape.Mul(x, x)
	if err != nil {
		t.Fatal(err)
	}
	loss, err := tape.Sum(squared)
	if err != nil {
		t.Fatal(err)
	}
	if err := tape.Backward(ctx, loss); err != nil {
		t.Fatal(err)
	}
	gradNow := func() []float64 {
		t.Helper()
		g, err := x.Grad()
		if err != nil {
			t.Fatalf("x.Grad: %v", err)
		}
		defer g.Close()
		return readF64(t, g)
	}
	committed := gradNow()
	assertCloseSlice(t, committed, []float64{1, 2, 3, 4, 5, 6}, 1e-12)

	if _, err := tape.Add(x, y); !errors.Is(err, errs.ErrGradientShapeMismatch) {
		t.Fatalf("incompatible Add = %v, want ErrGradientShapeMismatch", err)
	}
	assertCloseSlice(t, gradNow(), committed, 1e-12)

	idxOOBT, err := tensor.From([]int32{0, 3, 1, 2, 0, 1}, 2, 3) // nilai 3 menyamai batas axis-1 (size 3)
	if err != nil {
		t.Fatal(err)
	}
	defer idxOOBT.Close()
	attempts := []struct {
		name string
		fn   func() error
	}{
		{"incompatible_add", func() error { _, err := tape.Add(x, y); return err }},
		{"reshape_numel_mismatch", func() error { _, err := tape.Reshape(x, 4, 2); return err }},
		{"reshape_negative_dim", func() error { _, err := tape.Reshape(x, -1, 6); return err }},
		{"sumaxes_duplicate_axis", func() error { _, err := tape.SumAxes(x, []int{1, 1}, false); return err }},
		{"sumaxes_axis_out_of_range", func() error { _, err := tape.SumAxes(x, []int{7}, false); return err }},
		{"transpose_duplicate_axes", func() error { _, err := tape.Transpose(x, 0, 0); return err }},
	}
	for _, att := range attempts {
		if err := att.fn(); err == nil {
			t.Fatalf("%s: expected error", att.name)
		}
		assertCloseSlice(t, gradNow(), committed, 1e-12)
	}
	// Gather dengan indeks di luar rentang dan axis di luar rentang.
	idxOOB, err := tape.NewVariable(idxOOBT, false)
	if err != nil {
		t.Logf("index variable setup: %v (gather attempt skipped)", err)
	} else {
		if _, err := tape.Gather(x, idxOOB, 1); err == nil {
			t.Fatal("gather out-of-bounds index: expected error")
		}
		assertCloseSlice(t, gradNow(), committed, 1e-12)
		if _, err := tape.Gather(x, idxOOB, 5); err == nil {
			t.Fatal("gather axis out of range: expected error")
		}
		assertCloseSlice(t, gradNow(), committed, 1e-12)
	}
	_ = y

	// Graf asli tetap dapat dipakai: nol-kan lalu backward ulang memberi
	// gradien yang sama persis.
	if err := tape.ZeroGrad(x); err != nil {
		t.Fatal(err)
	}
	if err := tape.Backward(ctx, loss); err != nil {
		t.Fatalf("backward after invalid attempts: %v", err)
	}
	assertCloseSlice(t, gradNow(), committed, 1e-12)
}
