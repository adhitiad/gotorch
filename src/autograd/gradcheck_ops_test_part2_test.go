package autograd

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
)

func TestGradcheckBroadcastingComposition(t *testing.T) {
	dtypes := []dtype.DType{dtype.Float32, dtype.Float64}
	for _, dt := range dtypes {
		dt := dt
		t.Run(dt.String(), func(t *testing.T) {
			x := gradcheckTensor(t, dt, []int64{2, 3}, func(i int) float64 { return 0.3 + float64(i)*0.1 })
			defer x.Close()
			bias := gradcheckTensor(t, dt, []int64{1, 3}, func(i int) float64 { return 0.2 - float64(i)*0.05 })
			defer bias.Close()
			scale := gradcheckTensor(t, dt, []int64{2, 1}, func(i int) float64 { return 1.1 + float64(i)*0.2 })
			defer scale.Close()

			t.Run("add_broadcast", func(t *testing.T) {
				runGradcheckOp(t, dt, x, func(_ context.Context, tape *Tape, xv *Variable) (*Variable, error) {
					bv, err := tape.NewVariable(bias, false)
					if err != nil {
						return nil, err
					}
					y, err := tape.Add(xv, bv)
					if err != nil {
						return nil, err
					}
					return tape.Sum(y)
				})
			})

			t.Run("mul_broadcast", func(t *testing.T) {
				runGradcheckOp(t, dt, x, func(_ context.Context, tape *Tape, xv *Variable) (*Variable, error) {
					sv, err := tape.NewVariable(scale, false)
					if err != nil {
						return nil, err
					}
					y, err := tape.Mul(xv, sv)
					if err != nil {
						return nil, err
					}
					return tape.Sum(y)
				})
			})

			t.Run("add_mul_broadcast_composed", func(t *testing.T) {
				runGradcheckOp(t, dt, x, func(_ context.Context, tape *Tape, xv *Variable) (*Variable, error) {
					bv, err := tape.NewVariable(bias, false)
					if err != nil {
						return nil, err
					}
					sv, err := tape.NewVariable(scale, false)
					if err != nil {
						return nil, err
					}
					added, err := tape.Add(xv, bv)
					if err != nil {
						return nil, err
					}
					scaled, err := tape.Mul(added, sv)
					if err != nil {
						return nil, err
					}
					return tape.Mean(scaled)
				})
			})
		})
	}
}
