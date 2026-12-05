package autograd

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestGradcheckShapeIndexingOps(t *testing.T) {
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		dt := dt
		t.Run(dt.String(), func(t *testing.T) {
			x := gradcheckTensor(t, dt, []int64{2, 3}, func(i int) float64 { return 0.2 + float64(i)*0.1 })
			y := gradcheckTensor(t, dt, []int64{1, 3}, func(i int) float64 { return -0.3 + float64(i)*0.2 })
			defer x.Close()
			defer y.Close()

			runGradcheckOp(t, dt, x, func(_ context.Context, tape *Tape, v *Variable) (*Variable, error) {
				yv, err := tape.NewVariable(y, false)
				if err != nil {
					return nil, err
				}
				o, err := tape.Concat([]*Variable{v, yv}, 0)
				if err != nil {
					return nil, err
				}
				return tape.Sum(o)
			})
			runGradcheckOp(t, dt, x, func(_ context.Context, tape *Tape, v *Variable) (*Variable, error) {
				o, err := tape.Stack([]*Variable{v, v}, 0)
				if err != nil {
					return nil, err
				} // uses same value but var is input; ok for smoke
				return tape.Sum(o)
			})
			runGradcheckOp(t, dt, x, func(_ context.Context, tape *Tape, v *Variable) (*Variable, error) {
				parts, err := tape.Split(v, 0, []int64{1, 1})
				if err != nil {
					return nil, err
				}
				return tape.Sum(parts[0])
			})

			cond := gradcheckTensor(t, dt, []int64{2, 3}, func(i int) float64 {
				if i%2 == 0 {
					return 1
				}
				return 0
			})
			other := gradcheckTensor(t, dt, []int64{2, 3}, func(i int) float64 { return -1 + float64(i)*0.05 })
			defer cond.Close()
			defer other.Close()
			runGradcheckOp(t, dt, x, func(_ context.Context, tape *Tape, v *Variable) (*Variable, error) {
				c, err := tape.NewVariable(cond, false)
				if err != nil {
					return nil, err
				}
				o2, err := tape.NewVariable(other, false)
				if err != nil {
					return nil, err
				}
				o, err := tape.Where(c, v, o2)
				if err != nil {
					return nil, err
				}
				return tape.Sum(o)
			})

			// gather/scatter grad wrt data/src (index is int)
			idxT, err := tensor.From([]int32{0, 2, 1, 1, 0, 2}, 2, 3)
			if err != nil {
				t.Fatal(err)
			}
			defer idxT.Close()
			runGradcheckOp(t, dt, x, func(_ context.Context, tape *Tape, v *Variable) (*Variable, error) {
				iv, err := tape.NewVariable(idxT, false)
				if err != nil {
					return nil, err
				}
				o, err := tape.Gather(v, iv, 1)
				if err != nil {
					return nil, err
				}
				return tape.Sum(o)
			})
			src := gradcheckTensor(t, dt, []int64{2, 3}, func(i int) float64 { return 0.5 + float64(i)*0.1 })
			defer src.Close()
			runGradcheckOp(t, dt, x, func(_ context.Context, tape *Tape, v *Variable) (*Variable, error) {
				iv, err := tape.NewVariable(idxT, false)
				if err != nil {
					return nil, err
				}
				sv, err := tape.NewVariable(src, false)
				if err != nil {
					return nil, err
				}
				o, err := tape.Scatter(v, iv, sv, 1)
				if err != nil {
					return nil, err
				}
				return tape.Sum(o)
			})
		})
	}
}
