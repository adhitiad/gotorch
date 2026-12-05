package autograd

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
)

func TestGradcheckNewOpsFloat32Float64(t *testing.T) {
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		dt := dt
		t.Run(dt.String(), func(t *testing.T) {
			x := gradcheckTensor(t, dt, []int64{2, 3}, func(i int) float64 { return -0.7 + float64(i)*0.25 })
			y := gradcheckTensor(t, dt, []int64{2, 3}, func(i int) float64 { return 0.9 - float64(i)*0.1 })
			pos := gradcheckTensor(t, dt, []int64{2, 3}, func(i int) float64 { return 0.2 + float64(i)*0.15 })
			idx := gradcheckTensor(t, dt, []int64{2, 3}, func(i int) float64 {
				if i%2 == 0 {
					return 0.3 + float64(i)*0.1
				}
				return -0.4 - float64(i)*0.05
			})
			defer x.Close()
			defer y.Close()
			defer pos.Close()
			defer idx.Close()

			runGradcheckOp(t, dt, idx, func(_ context.Context, tape *Tape, v *Variable) (*Variable, error) {
				o, err := tape.ReLU(v)
				if err != nil {
					return nil, err
				}
				return tape.Sum(o)
			})
			runGradcheckOp(t, dt, idx, func(_ context.Context, tape *Tape, v *Variable) (*Variable, error) {
				o, err := tape.Abs(v)
				if err != nil {
					return nil, err
				}
				return tape.Sum(o)
			})
			runGradcheckOp(t, dt, pos, func(_ context.Context, tape *Tape, v *Variable) (*Variable, error) {
				o, err := tape.Sqrt(v)
				if err != nil {
					return nil, err
				}
				return tape.Sum(o)
			})
			runGradcheckOp(t, dt, x, func(_ context.Context, tape *Tape, v *Variable) (*Variable, error) {
				o, err := tape.Sigmoid(v)
				if err != nil {
					return nil, err
				}
				return tape.Sum(o)
			})
			runGradcheckOp(t, dt, x, func(_ context.Context, tape *Tape, v *Variable) (*Variable, error) {
				o, err := tape.Tanh(v)
				if err != nil {
					return nil, err
				}
				return tape.Sum(o)
			})

			runGradcheckOp(t, dt, x, func(_ context.Context, tape *Tape, v *Variable) (*Variable, error) {
				yv, err := tape.NewVariable(y, false)
				if err != nil {
					return nil, err
				}
				o, err := tape.Max(v, yv)
				if err != nil {
					return nil, err
				}
				return tape.Sum(o)
			})
			runGradcheckOp(t, dt, x, func(_ context.Context, tape *Tape, v *Variable) (*Variable, error) {
				yv, err := tape.NewVariable(y, false)
				if err != nil {
					return nil, err
				}
				o, err := tape.Min(v, yv)
				if err != nil {
					return nil, err
				}
				return tape.Sum(o)
			})

			// comparisons: gradient is zero (mask output). Use non-equal points.
			runGradcheckOp(t, dt, x, func(_ context.Context, tape *Tape, v *Variable) (*Variable, error) {
				yv, err := tape.NewVariable(y, false)
				if err != nil {
					return nil, err
				}
				o, err := tape.Gt(v, yv)
				if err != nil {
					return nil, err
				}
				return tape.Sum(o)
			})
			runGradcheckOp(t, dt, x, func(_ context.Context, tape *Tape, v *Variable) (*Variable, error) {
				yv, err := tape.NewVariable(y, false)
				if err != nil {
					return nil, err
				}
				o, err := tape.Lt(v, yv)
				if err != nil {
					return nil, err
				}
				return tape.Sum(o)
			})
			runGradcheckOp(t, dt, x, func(_ context.Context, tape *Tape, v *Variable) (*Variable, error) {
				yv, err := tape.NewVariable(y, false)
				if err != nil {
					return nil, err
				}
				o, err := tape.Eq(v, yv)
				if err != nil {
					return nil, err
				}
				return tape.Sum(o)
			})
		})
	}
}
