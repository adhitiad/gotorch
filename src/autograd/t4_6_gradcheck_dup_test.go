package autograd

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestGradcheckScatterDuplicateIndexWrtSrc(t *testing.T) {
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		dt := dt
		t.Run(dt.String(), func(t *testing.T) {
			data := gradcheckTensor(t, dt, []int64{3}, func(i int) float64 { return 1 + float64(i) })
			src := gradcheckTensor(t, dt, []int64{3}, func(i int) float64 { return 0.5 + float64(i)*0.2 })
			defer data.Close()
			defer src.Close()
			idxT, err := tensor.From([]int32{1, 1, 2}, 3) // duplicate index 1, last write wins (i=1)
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

func TestGradcheckScatterDuplicateIndexWrtData(t *testing.T) {
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		dt := dt
		t.Run(dt.String(), func(t *testing.T) {
			data := gradcheckTensor(t, dt, []int64{3}, func(i int) float64 { return 1 + float64(i) })
			src := gradcheckTensor(t, dt, []int64{3}, func(i int) float64 { return 0.5 + float64(i)*0.2 })
			defer data.Close()
			defer src.Close()
			idxT, err := tensor.From([]int32{1, 1, 2}, 3)
			if err != nil {
				t.Fatal(err)
			}
			defer idxT.Close()
			runGradcheckOp(t, dt, data, func(_ context.Context, tape *Tape, v *Variable) (*Variable, error) {
				vs, err := tape.NewVariable(src, false)
				if err != nil {
					return nil, err
				}
				vi, err := tape.NewVariable(idxT, false)
				if err != nil {
					return nil, err
				}
				o, err := tape.Scatter(v, vi, vs, 0)
				if err != nil {
					return nil, err
				}
				return tape.Sum(o)
			})
		})
	}
}
