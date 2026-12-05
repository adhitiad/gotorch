package autograd

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
)

func TestSolveGradcheckRank2RHS(t *testing.T) {
	avals := []float64{4, 1, 1, 3}
	bvals := []float64{1, 2, 3, 4, 5, 6, 7, 8}
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		dt := dt
		t.Run(dt.String(), func(t *testing.T) {
			a := gradcheckTensor(t, dt, []int64{2, 2}, func(i int) float64 { return avals[i] })
			b := gradcheckTensor(t, dt, []int64{2, 4}, func(i int) float64 { return bvals[i] })
			defer a.Close()
			defer b.Close()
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
