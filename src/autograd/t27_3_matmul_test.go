package autograd

import (
	"context"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// T27.3: kontrak rank-2 MatMul — nilai analitik eksak untuk VJP dan JVP
// pada matriks persegi panjang, termasuk gradien terhadap kedua operand.
func TestT273MatMulRank2AnalyticGradients(t *testing.T) {
	ctx := context.Background()
	tape := NewTape()
	defer tape.Close()

	// A = [[1,2,3],[4,5,6]] (2x3), B = [[1,0],[0,1],[1,1]] (3x2)
	// C = A@B = [[4,5],[10,11]], loss = Sum(C) = 30.
	aT := mustTensorF64(t, []float64{1, 2, 3, 4, 5, 6}, 2, 3)
	defer aT.Close()
	bT := mustTensorF64(t, []float64{1, 0, 0, 1, 1, 1}, 3, 2)
	defer bT.Close()
	a, err := tape.NewVariable(aT, true)
	if err != nil {
		t.Fatal(err)
	}
	b, err := tape.NewVariable(bT, true)
	if err != nil {
		t.Fatal(err)
	}
	c, err := tape.MatMul(a, b)
	if err != nil {
		t.Fatal(err)
	}
	cv, err := c.Value()
	if err != nil {
		t.Fatal(err)
	}
	assertCloseSlice(t, readF64(t, cv), []float64{4, 5, 10, 11}, 1e-12)
	_ = cv.Close()

	// JVP analitik: tangent = dA@B + A@dB.
	seedA := mustTensorF64(t, []float64{1, 0, -1, 0, 2, 0}, 2, 3)
	defer seedA.Close()
	seedB := mustTensorF64(t, []float64{0, 1, 1, 0, 0, 0}, 3, 2)
	defer seedB.Close()
	tangent, err := tape.JVP(ctx, c, map[*Variable]*tensor.Tensor{a: seedA, b: seedB})
	if err != nil {
		t.Fatal(err)
	}
	// dA@B = [[0,-1],[0,2]], A@dB = [[2,1],[5,4]] -> [[2,0],[5,6]].
	assertCloseSlice(t, readF64(t, tangent), []float64{2, 0, 5, 6}, 1e-12)
	_ = tangent.Close()

	loss, err := tape.Sum(c)
	if err != nil {
		t.Fatal(err)
	}
	if err := tape.Backward(ctx, loss); err != nil {
		t.Fatal(err)
	}
	ga, err := a.Grad()
	if err != nil {
		t.Fatal(err)
	}
	defer ga.Close()
	gb, err := b.Grad()
	if err != nil {
		t.Fatal(err)
	}
	defer gb.Close()
	// dA = ones(2,2) @ B^T = row sums of B broadcast per row.
	assertCloseSlice(t, readF64(t, ga), []float64{1, 1, 2, 1, 1, 2}, 1e-12)
	// dB = A^T @ ones(2,2) = column sums of A broadcast per column.
	assertCloseSlice(t, readF64(t, gb), []float64{5, 5, 7, 7, 9, 9}, 1e-12)
}

// T27.3: gradcheck finite-difference terhadap operand kanan (B), melengkapi
// gradcheck terhadap operand kiri yang sudah ada di gradcheck_ops_test.
func TestT273MatMulGradcheckWrtRightOperand(t *testing.T) {
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		dt := dt
		t.Run(dt.String(), func(t *testing.T) {
			a := gradcheckTensor(t, dt, []int64{2, 3}, func(i int) float64 { return 0.3 + float64(i)*0.1 })
			defer a.Close()
			b := gradcheckTensor(t, dt, []int64{3, 2}, func(i int) float64 { return -0.2 + float64(i)*0.15 })
			defer b.Close()
			runGradcheckOp(t, dt, b, func(_ context.Context, tape *Tape, v *Variable) (*Variable, error) {
				av, err := tape.NewVariable(a, false)
				if err != nil {
					return nil, err
				}
				y, err := tape.MatMul(av, v)
				if err != nil {
					return nil, err
				}
				return tape.Sum(y)
			})
		})
	}
}

// T27.3: operand non-contiguous (view Transpose level tensor) diperlakukan
// berdasarkan nilai logisnya oleh Tape snapshot.
func TestT273MatMulNonContiguousOperand(t *testing.T) {
	ctx := context.Background()
	tape := NewTape()
	defer tape.Close()

	// Base [3,2] = [[1,4],[2,5],[3,6]]; Transpose(1,0) logical [[1,2,3],[4,5,6]].
	base := mustTensorF64(t, []float64{1, 4, 2, 5, 3, 6}, 3, 2)
	defer base.Close()
	transposed, err := base.Transpose(1, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = transposed.Close() }()
	a, err := tape.NewVariable(transposed, true)
	if err != nil {
		t.Fatal(err)
	}
	bT := mustTensorF64(t, []float64{1, 0, 0, 1, 1, 1}, 3, 2)
	defer bT.Close()
	b, err := tape.NewVariable(bT, true)
	if err != nil {
		t.Fatal(err)
	}
	c, err := tape.MatMul(a, b)
	if err != nil {
		t.Fatal(err)
	}
	cv, err := c.Value()
	if err != nil {
		t.Fatal(err)
	}
	assertCloseSlice(t, readF64(t, cv), []float64{4, 5, 10, 11}, 1e-12)
	_ = cv.Close()
	loss, err := tape.Sum(c)
	if err != nil {
		t.Fatal(err)
	}
	if err := tape.Backward(ctx, loss); err != nil {
		t.Fatal(err)
	}
	ga, err := a.Grad()
	if err != nil {
		t.Fatal(err)
	}
	defer ga.Close()
	assertCloseSlice(t, readF64(t, ga), []float64{1, 1, 2, 1, 1, 2}, 1e-12)
}

// T27.3: dimensi kosong rank-2 bekerja secara analitik (keluaran nol pada
// sumbu kosong, gradien berbentuk benar dan bernilai nol).
func TestT273MatMulEmptyDimensions(t *testing.T) {
	ctx := context.Background()

	t.Run("zero_rows", func(t *testing.T) {
		tape := NewTape()
		defer tape.Close()
		aT := mustTensorF64(t, []float64{}, 0, 3)
		defer aT.Close()
		bT := mustTensorF64(t, []float64{1, 2, 3, 4, 5, 6}, 3, 2)
		defer bT.Close()
		a, err := tape.NewVariable(aT, true)
		if err != nil {
			t.Fatal(err)
		}
		b, err := tape.NewVariable(bT, true)
		if err != nil {
			t.Fatal(err)
		}
		c, err := tape.MatMul(a, b)
		if err != nil {
			t.Fatal(err)
		}
		loss, err := tape.Sum(c)
		if err != nil {
			t.Fatal(err)
		}
		lv, err := loss.Value()
		if err != nil {
			t.Fatal(err)
		}
		assertCloseSlice(t, readF64(t, lv), []float64{0}, 1e-12)
		_ = lv.Close()
		if err := tape.Backward(ctx, loss); err != nil {
			t.Fatal(err)
		}
		ga, err := a.Grad()
		if err != nil {
			t.Fatal(err)
		}
		defer ga.Close()
		if got := readF64(t, ga); len(got) != 0 {
			t.Fatalf("gradA empty len=%d want 0", len(got))
		}
		gb, err := b.Grad()
		if err != nil {
			t.Fatal(err)
		}
		defer gb.Close()
		assertCloseSlice(t, readF64(t, gb), []float64{0, 0, 0, 0, 0, 0}, 1e-12)
	})

	t.Run("zero_inner", func(t *testing.T) {
		tape := NewTape()
		defer tape.Close()
		aT := mustTensorF64(t, []float64{}, 2, 0)
		defer aT.Close()
		bT := mustTensorF64(t, []float64{}, 0, 3)
		defer bT.Close()
		a, err := tape.NewVariable(aT, true)
		if err != nil {
			t.Fatal(err)
		}
		b, err := tape.NewVariable(bT, true)
		if err != nil {
			t.Fatal(err)
		}
		c, err := tape.MatMul(a, b)
		if err != nil {
			t.Fatal(err)
		}
		cv, err := c.Value()
		if err != nil {
			t.Fatal(err)
		}
		assertCloseSlice(t, readF64(t, cv), []float64{0, 0, 0, 0, 0, 0}, 1e-12)
		_ = cv.Close()
		loss, err := tape.Sum(c)
		if err != nil {
			t.Fatal(err)
		}
		if err := tape.Backward(ctx, loss); err != nil {
			t.Fatal(err)
		}
		gb, err := b.Grad()
		if err != nil {
			t.Fatal(err)
		}
		defer gb.Close()
		if got := readF64(t, gb); len(got) != 0 {
			t.Fatalf("gradB empty len=%d want 0", len(got))
		}
	})
}

// T27.3: batas batched/rank lain ditolak eksplisit oleh kernel autograd
// (ErrUnsupportedOperation) dan kegagalannya tidak mengubah gradien yang
// sudah ter-commit. Dukungan batched di layer compute (T25.6) tidak
// terekspos ke autograd Tape.
func TestT273MatMulRejectsNonRank2(t *testing.T) {
	ctx := context.Background()
	tape := NewTape()
	defer tape.Close()

	xT := mustTensorF64(t, []float64{1, 2, 3, 4}, 2, 2)
	defer xT.Close()
	x, err := tape.NewVariable(xT, true)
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
	committed, err := x.Grad()
	if err != nil {
		t.Fatal(err)
	}
	committedVals := readF64(t, committed)
	_ = committed.Close()
	assertCloseSlice(t, committedVals, []float64{2, 4, 6, 8}, 1e-12)

	mkVar := func(vals []float64, dims ...int64) *Variable {
		tn := mustTensorF64(t, vals, dims...)
		defer tn.Close()
		v, err := tape.NewVariable(tn, false)
		if err != nil {
			t.Fatal(err)
		}
		return v
	}
	batchedA := mkVar([]float64{1, 2, 3, 4, 5, 6, 7, 8}, 2, 2, 2)
	batchedB := mkVar([]float64{1, 0, 0, 1, 1, 1, 2, 0}, 2, 2, 2)
	if _, err := tape.MatMul(batchedA, batchedB); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("batched matmul = %v, want ErrUnsupportedOperation", err)
	}
	rank1 := mkVar([]float64{1, 2, 3}, 3)
	if _, err := tape.MatMul(rank1, x); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("rank-1 matmul = %v, want ErrUnsupportedOperation", err)
	}
	scalarT := mustTensorF64(t, []float64{2})
	defer scalarT.Close()
	scalar, err := tape.NewVariable(scalarT, false)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := tape.MatMul(scalar, x); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("rank-0 matmul = %v, want ErrUnsupportedOperation", err)
	}
	yT := mustTensorF64(t, []float64{1, 2, 3, 4}, 2, 2)
	defer yT.Close()
	y, err := tape.NewVariable(yT, true)
	if err != nil {
		t.Fatal(err)
	}
	// Inner mismatch pada rank-2 tetap ditolak sebagai shape mismatch.
	wrongInner := mkVar([]float64{1, 2, 3, 4, 5, 6}, 3, 2)
	if _, err := tape.MatMul(x, wrongInner); !errors.Is(err, errs.ErrGradientShapeMismatch) {
		t.Fatalf("inner mismatch = %v, want ErrGradientShapeMismatch", err)
	}
	_ = y

	// Gradien yang sudah ter-commit tidak berubah oleh semua kegagalan di atas.
	g, err := x.Grad()
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	assertCloseSlice(t, readF64(t, g), committedVals, 1e-12)
}
