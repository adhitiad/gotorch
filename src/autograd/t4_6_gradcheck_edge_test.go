package autograd

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestGradcheckEdgeCasesT46(t *testing.T) {
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		dt := dt
		t.Run(dt.String(), func(t *testing.T) {
			// max/min tie: use equal values -> tie path (0.5/0.5)
			tieA := gradcheckTensor(t, dt, []int64{4}, func(i int) float64 { return 1.0 + float64(i)*0.1 })
			tieB := gradcheckTensor(t, dt, []int64{4}, func(i int) float64 { return 1.0 + float64(i)*0.1 })
			defer tieA.Close()
			defer tieB.Close()
			runGradcheckOp(t, dt, tieA, func(_ context.Context, tape *Tape, v *Variable) (*Variable, error) {
				vb, err := tape.NewVariable(tieB, false)
				if err != nil {
					return nil, err
				}
				o, err := tape.Max(v, vb)
				if err != nil {
					return nil, err
				}
				return tape.Sum(o)
			})
			runGradcheckOp(t, dt, tieA, func(_ context.Context, tape *Tape, v *Variable) (*Variable, error) {
				vb, err := tape.NewVariable(tieB, false)
				if err != nil {
					return nil, err
				}
				o, err := tape.Min(v, vb)
				if err != nil {
					return nil, err
				}
				return tape.Sum(o)
			})

			// sqrt domain edge: values near zero positive
			nearZero := gradcheckTensor(t, dt, []int64{3}, func(i int) float64 { return 0.1 + float64(i)*0.2 })
			defer nearZero.Close()
			runGradcheckOp(t, dt, nearZero, func(_ context.Context, tape *Tape, v *Variable) (*Variable, error) {
				o, err := tape.Sqrt(v)
				if err != nil {
					return nil, err
				}
				return tape.Sum(o)
			})

			// scatter wrt src
			data := gradcheckTensor(t, dt, []int64{3}, func(i int) float64 { return 1 + float64(i) })
			src := gradcheckTensor(t, dt, []int64{2}, func(i int) float64 { return 5 + float64(i) })
			defer data.Close()
			defer src.Close()
			idxT, err := tensor.From([]int32{1, 2}, 2)
			if err != nil {
				t.Fatal(err)
			}
			defer idxT.Close()
			runGradcheckOp(t, dt, src, func(_ context.Context, tape *Tape, v *Variable) (*Variable, error) {
				vd, err := tape.NewVariable(data, false)
				if err != nil {
					return nil, err
				}
				vi, err := tape.NewVariable(idxT, false)
				if err != nil {
					return nil, err
				}
				o, err := tape.Scatter(vd, vi, v, 0)
				if err != nil {
					return nil, err
				}
				return tape.Sum(o)
			})
		})
	}
}
