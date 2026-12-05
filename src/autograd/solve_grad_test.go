package autograd

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/linalg"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestSolveGradcheckWrtAAndB(t *testing.T) {
	avals := []float64{3, 1, 1, 2}
	bvals := []float64{9, 8}
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		dt := dt
		t.Run(dt.String(), func(t *testing.T) {
			a := gradcheckTensor(t, dt, []int64{2, 2}, func(i int) float64 { return avals[i] })
			b := gradcheckTensor(t, dt, []int64{2}, func(i int) float64 { return bvals[i] })
			defer a.Close()
			defer b.Close()

			runGradcheckOp(t, dt, a, func(_ context.Context, tape *Tape, v *Variable) (*Variable, error) {
				bv, err := tape.NewVariable(b, false)
				if err != nil {
					return nil, err
				}
				out, err := tape.Solve(v, bv)
				if err != nil {
					return nil, err
				}
				return tape.Sum(out)
			})
			runGradcheckOp(t, dt, b, func(_ context.Context, tape *Tape, v *Variable) (*Variable, error) {
				av, err := tape.NewVariable(a, false)
				if err != nil {
					return nil, err
				}
				out, err := tape.Solve(av, v)
				if err != nil {
					return nil, err
				}
				return tape.Sum(out)
			})
		})
	}
}

func TestSolveJVPAgainstDirectSolve(t *testing.T) {
	avals := []float64{3, 1, 1, 2}
	bvals := []float64{9, 8}
	seeds := []float64{0.5, -1.5}
	a, err := tensor.From(avals, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer a.Close()
	b, err := tensor.From(bvals, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer b.Close()
	seed, err := tensor.From(seeds, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer seed.Close()

	tape := NewTape()
	defer tape.Close()
	av, err := tape.NewVariable(a, false)
	if err != nil {
		t.Fatal(err)
	}
	bv, err := tape.NewVariable(b, true)
	if err != nil {
		t.Fatal(err)
	}
	out, err := tape.Solve(av, bv)
	if err != nil {
		t.Fatal(err)
	}
	tangent, err := tape.JVP(context.Background(), out, map[*Variable]*tensor.Tensor{bv: seed})
	if err != nil {
		t.Fatal(err)
	}
	defer tangent.Close()
	expected, err := linalg.Solve(a, seed)
	if err != nil {
		t.Fatal(err)
	}
	defer expected.Close()
	gotV, _ := tensor.Read[float64](tangent)
	wantV, _ := tensor.Read[float64](expected)
	for i := range wantV {
		if diff := gotV[i] - wantV[i]; diff > 1e-9 || diff < -1e-9 {
			t.Fatalf("JVP[%d] = %g, want %g", i, gotV[i], wantV[i])
		}
	}
}
