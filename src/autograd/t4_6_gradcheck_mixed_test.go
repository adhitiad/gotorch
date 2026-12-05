package autograd

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestGradcheckMixedBroadcastShapeIndexing covers chains where broadcasting,
// layout changes, and indexing meet in one graph. These are the cases where a
// backward rule can be locally correct but still fail to reduce a broadcast
// gradient after gather/split/where has already reshaped the signal.
func TestGradcheckMixedBroadcastShapeIndexing(t *testing.T) {
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		dt := dt
		t.Run(dt.String(), func(t *testing.T) {
			t.Run("broadcast_add_gather", func(t *testing.T) {
				x := gradcheckTensor(t, dt, []int64{2, 1}, func(i int) float64 { return 0.4 + float64(i)*0.3 })
				y := gradcheckTensor(t, dt, []int64{1, 3}, func(i int) float64 { return -0.2 + float64(i)*0.25 })
				index, err := tensor.From([]int32{0, 2, 1, 2, 0, 1}, 2, 3)
				if err != nil {
					t.Fatal(err)
				}
				defer x.Close()
				defer y.Close()
				defer index.Close()
				runGradcheckOp(t, dt, x, func(_ context.Context, tape *Tape, v *Variable) (*Variable, error) {
					yv, err := tape.NewVariable(y, false)
					if err != nil {
						return nil, err
					}
					iv, err := tape.NewVariable(index, false)
					if err != nil {
						return nil, err
					}
					summed, err := tape.Add(v, yv)
					if err != nil {
						return nil, err
					}
					gathered, err := tape.Gather(summed, iv, 1)
					if err != nil {
						return nil, err
					}
					return tape.Sum(gathered)
				})
			})

			t.Run("broadcast_mul_concat_split", func(t *testing.T) {
				x := gradcheckTensor(t, dt, []int64{1, 3}, func(i int) float64 { return 1.1 - float64(i)*0.15 })
				y := gradcheckTensor(t, dt, []int64{2, 1}, func(i int) float64 { return 0.5 - float64(i)*0.9 })
				w := gradcheckTensor(t, dt, []int64{2, 2}, func(i int) float64 { return 0.2 - float64(i)*0.1 })
				defer x.Close()
				defer y.Close()
				defer w.Close()
				runGradcheckOp(t, dt, x, func(_ context.Context, tape *Tape, v *Variable) (*Variable, error) {
					yv, err := tape.NewVariable(y, false)
					if err != nil {
						return nil, err
					}
					wv, err := tape.NewVariable(w, false)
					if err != nil {
						return nil, err
					}
					scaled, err := tape.Mul(v, yv)
					if err != nil {
						return nil, err
					}
					joined, err := tape.Concat([]*Variable{scaled, wv}, 1)
					if err != nil {
						return nil, err
					}
					parts, err := tape.Split(joined, 1, []int64{3, 2})
					if err != nil {
						return nil, err
					}
					first, err := tape.Sum(parts[0])
					if err != nil {
						return nil, err
					}
					second, err := tape.Sum(parts[1])
					if err != nil {
						return nil, err
					}
					return tape.Add(first, second)
				})
			})

			t.Run("mean_axis_broadcast_where", func(t *testing.T) {
				x := gradcheckTensor(t, dt, []int64{2, 3}, func(i int) float64 { return 0.2 + float64(i)*0.2 })
				y := gradcheckTensor(t, dt, []int64{1, 3}, func(i int) float64 { return 0.5 - float64(i)*0.35 })
				cond := gradcheckTensor(t, dt, []int64{2, 3}, func(i int) float64 {
					if i%2 == 0 {
						return 1
					}
					return 0
				})
				other := gradcheckTensor(t, dt, []int64{2, 3}, func(i int) float64 { return -0.4 + float64(i)*0.05 })
				defer x.Close()
				defer y.Close()
				defer cond.Close()
				defer other.Close()
				runGradcheckOp(t, dt, x, func(_ context.Context, tape *Tape, v *Variable) (*Variable, error) {
					yv, err := tape.NewVariable(y, false)
					if err != nil {
						return nil, err
					}
					cv, err := tape.NewVariable(cond, false)
					if err != nil {
						return nil, err
					}
					ov, err := tape.NewVariable(other, false)
					if err != nil {
						return nil, err
					}
					mean, err := tape.MeanAxis(v, 1, true)
					if err != nil {
						return nil, err
					}
					scaled, err := tape.Mul(mean, yv)
					if err != nil {
						return nil, err
					}
					selected, err := tape.Where(cv, scaled, ov)
					if err != nil {
						return nil, err
					}
					return tape.Sum(selected)
				})
			})

			t.Run("broadcast_add_scatter", func(t *testing.T) {
				x := gradcheckTensor(t, dt, []int64{1, 3}, func(i int) float64 { return 0.3 - float64(i)*0.25 })
				y := gradcheckTensor(t, dt, []int64{2, 1}, func(i int) float64 { return 1.0 - float64(i)*1.5 })
				index, err := tensor.From([]int32{0, 2}, 2, 1)
				if err != nil {
					t.Fatal(err)
				}
				src := gradcheckTensor(t, dt, []int64{2, 1}, func(i int) float64 { return 2.0 - float64(i)*5.0 })
				defer x.Close()
				defer y.Close()
				defer index.Close()
				defer src.Close()
				runGradcheckOp(t, dt, x, func(_ context.Context, tape *Tape, v *Variable) (*Variable, error) {
					yv, err := tape.NewVariable(y, false)
					if err != nil {
						return nil, err
					}
					iv, err := tape.NewVariable(index, false)
					if err != nil {
						return nil, err
					}
					sv, err := tape.NewVariable(src, false)
					if err != nil {
						return nil, err
					}
					summed, err := tape.Add(v, yv)
					if err != nil {
						return nil, err
					}
					scattered, err := tape.Scatter(summed, iv, sv, 1)
					if err != nil {
						return nil, err
					}
					return tape.Sum(scattered)
				})
			})

			t.Run("broadcast_sub_stack_transpose", func(t *testing.T) {
				x := gradcheckTensor(t, dt, []int64{2, 1}, func(i int) float64 { return 0.4 - float64(i)*1.0 })
				y := gradcheckTensor(t, dt, []int64{1, 3}, func(i int) float64 { return 0.1 + float64(i)*0.1 })
				w := gradcheckTensor(t, dt, []int64{2, 3}, func(i int) float64 { return 0.05 * float64(i+1) })
				defer x.Close()
				defer y.Close()
				defer w.Close()
				runGradcheckOp(t, dt, x, func(_ context.Context, tape *Tape, v *Variable) (*Variable, error) {
					yv, err := tape.NewVariable(y, false)
					if err != nil {
						return nil, err
					}
					wv, err := tape.NewVariable(w, false)
					if err != nil {
						return nil, err
					}
					diff, err := tape.Sub(v, yv)
					if err != nil {
						return nil, err
					}
					stacked, err := tape.Stack([]*Variable{diff, wv}, 0)
					if err != nil {
						return nil, err
					}
					transposed, err := tape.Transpose(stacked, 1, 2, 0)
					if err != nil {
						return nil, err
					}
					return tape.Sum(transposed)
				})
			})

			t.Run("broadcast_div_reshape_gather", func(t *testing.T) {
				x := gradcheckTensor(t, dt, []int64{2, 1}, func(i int) float64 { return 1.2 - float64(i)*0.4 })
				y := gradcheckTensor(t, dt, []int64{1, 3}, func(i int) float64 { return 1.5 + float64(i)*0.5 })
				index, err := tensor.From([]int32{0, 1, 2, 0, 1, 2}, 3, 2)
				if err != nil {
					t.Fatal(err)
				}
				defer x.Close()
				defer y.Close()
				defer index.Close()
				runGradcheckOp(t, dt, x, func(_ context.Context, tape *Tape, v *Variable) (*Variable, error) {
					yv, err := tape.NewVariable(y, false)
					if err != nil {
						return nil, err
					}
					iv, err := tape.NewVariable(index, false)
					if err != nil {
						return nil, err
					}
					divided, err := tape.Div(v, yv)
					if err != nil {
						return nil, err
					}
					reshaped, err := tape.Reshape(divided, 3, 2)
					if err != nil {
						return nil, err
					}
					gathered, err := tape.Gather(reshaped, iv, 0)
					if err != nil {
						return nil, err
					}
					return tape.Sum(gathered)
				})
			})
		})
	}
}
