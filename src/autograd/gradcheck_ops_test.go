package autograd

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

func gradcheckTensor(t *testing.T, dt dtype.DType, shape []int64, fill func(i int) float64) *tensor.Tensor {
	t.Helper()
	n := int64(1)
	for _, d := range shape {
		n *= d
	}
	vals := make([]float64, n)
	for i := range vals {
		vals[i] = fill(i)
	}
	tn, err := numberTensor(dt, vals, shape...)
	if err != nil {
		t.Fatalf("numberTensor(%v,%v): %v", dt, shape, err)
	}
	return tn
}

func runGradcheckOp(t *testing.T, dt dtype.DType, input *tensor.Tensor, fn ScalarFunction) {
	t.Helper()
	res, err := CheckGradient(context.Background(), input, fn, GradientCheckOptions{MaxElements: 64})
	if err != nil {
		t.Fatalf("CheckGradient(%v): %v", dt, err)
	}
	if !res.Passed {
		for _, e := range res.Elements {
			if e.AbsoluteError > 1e-3 {
				t.Logf("idx=%d analytical=%g numerical=%g abs=%g rel=%g", e.Index, e.Analytical, e.Numerical, e.AbsoluteError, e.RelativeError)
			}
		}
		t.Fatalf("gradcheck %v failed: maxAbs=%g maxRel=%g", dt, res.MaxAbsoluteError, res.MaxRelativeError)
	}
}

func TestGradcheckAllAutogradOpsFloat32Float64(t *testing.T) {
	dtypes := []dtype.DType{dtype.Float32, dtype.Float64}
	for _, dt := range dtypes {
		dt := dt
		t.Run(dt.String(), func(t *testing.T) {
			// elementwise binary
			a := gradcheckTensor(t, dt, []int64{2, 3}, func(i int) float64 { return 0.5 + float64(i)*0.1 })
			b := gradcheckTensor(t, dt, []int64{2, 3}, func(i int) float64 { return 1.2 - float64(i)*0.07 })
			defer a.Close()
			defer b.Close()

			t.Run("add", func(t *testing.T) {
				runGradcheckOp(t, dt, a, func(_ context.Context, tape *Tape, x *Variable) (*Variable, error) {
					yb, err := tape.NewVariable(b, false)
					if err != nil {
						return nil, err
					}
					y, err := tape.Add(x, yb)
					if err != nil {
						return nil, err
					}
					return tape.Sum(y)
				})
			})
			t.Run("sub", func(t *testing.T) {
				runGradcheckOp(t, dt, a, func(_ context.Context, tape *Tape, x *Variable) (*Variable, error) {
					yb, err := tape.NewVariable(b, false)
					if err != nil {
						return nil, err
					}
					y, err := tape.Sub(x, yb)
					if err != nil {
						return nil, err
					}
					return tape.Sum(y)
				})
			})
			t.Run("mul", func(t *testing.T) {
				runGradcheckOp(t, dt, a, func(_ context.Context, tape *Tape, x *Variable) (*Variable, error) {
					yb, err := tape.NewVariable(b, false)
					if err != nil {
						return nil, err
					}
					y, err := tape.Mul(x, yb)
					if err != nil {
						return nil, err
					}
					return tape.Sum(y)
				})
			})
			t.Run("div", func(t *testing.T) {
				// denominator away from zero
				den := gradcheckTensor(t, dt, []int64{2, 3}, func(i int) float64 { return 1.5 + float64(i)*0.2 })
				defer den.Close()
				runGradcheckOp(t, dt, a, func(_ context.Context, tape *Tape, x *Variable) (*Variable, error) {
					yd, err := tape.NewVariable(den, false)
					if err != nil {
						return nil, err
					}
					y, err := tape.Div(x, yd)
					if err != nil {
						return nil, err
					}
					return tape.Sum(y)
				})
			})

			// unary
			pos := gradcheckTensor(t, dt, []int64{2, 3}, func(i int) float64 { return 0.2 + float64(i)*0.15 })
			defer pos.Close()
			t.Run("neg", func(t *testing.T) {
				runGradcheckOp(t, dt, a, func(_ context.Context, tape *Tape, x *Variable) (*Variable, error) {
					y, err := tape.Neg(x)
					if err != nil {
						return nil, err
					}
					return tape.Sum(y)
				})
			})
			t.Run("exp", func(t *testing.T) {
				small := gradcheckTensor(t, dt, []int64{2, 3}, func(i int) float64 { return -0.5 + float64(i)*0.1 })
				defer small.Close()
				runGradcheckOp(t, dt, small, func(_ context.Context, tape *Tape, x *Variable) (*Variable, error) {
					y, err := tape.Exp(x)
					if err != nil {
						return nil, err
					}
					return tape.Sum(y)
				})
			})
			t.Run("log", func(t *testing.T) {
				runGradcheckOp(t, dt, pos, func(_ context.Context, tape *Tape, x *Variable) (*Variable, error) {
					y, err := tape.Log(x)
					if err != nil {
						return nil, err
					}
					return tape.Sum(y)
				})
			})

			// reductions
			t.Run("sum", func(t *testing.T) {
				runGradcheckOp(t, dt, a, func(_ context.Context, tape *Tape, x *Variable) (*Variable, error) {
					return tape.Sum(x)
				})
			})
			t.Run("mean", func(t *testing.T) {
				runGradcheckOp(t, dt, a, func(_ context.Context, tape *Tape, x *Variable) (*Variable, error) {
					return tape.Mean(x)
				})
			})
			t.Run("sum_axis", func(t *testing.T) {
				runGradcheckOp(t, dt, a, func(_ context.Context, tape *Tape, x *Variable) (*Variable, error) {
					y, err := tape.SumAxis(x, 1, false)
					if err != nil {
						return nil, err
					}
					return tape.Sum(y)
				})
			})
			t.Run("mean_axis", func(t *testing.T) {
				runGradcheckOp(t, dt, a, func(_ context.Context, tape *Tape, x *Variable) (*Variable, error) {
					y, err := tape.MeanAxis(x, 0, false)
					if err != nil {
						return nil, err
					}
					return tape.Sum(y)
				})
			})
			t.Run("sum_axes", func(t *testing.T) {
				runGradcheckOp(t, dt, a, func(_ context.Context, tape *Tape, x *Variable) (*Variable, error) {
					y, err := tape.SumAxes(x, []int{0, 1}, false)
					if err != nil {
						return nil, err
					}
					return y, nil // scalar
				})
			})
			t.Run("mean_axes_keepdims", func(t *testing.T) {
				runGradcheckOp(t, dt, a, func(_ context.Context, tape *Tape, x *Variable) (*Variable, error) {
					y, err := tape.MeanAxes(x, []int{1}, true)
					if err != nil {
						return nil, err
					}
					return tape.Sum(y)
				})
			})

			// shape/matmul
			m1 := gradcheckTensor(t, dt, []int64{2, 3}, func(i int) float64 { return 0.3 + float64(i)*0.1 })
			m2 := gradcheckTensor(t, dt, []int64{3, 2}, func(i int) float64 { return -0.2 + float64(i)*0.15 })
			defer m1.Close()
			defer m2.Close()
			t.Run("matmul", func(t *testing.T) {
				runGradcheckOp(t, dt, m1, func(_ context.Context, tape *Tape, x *Variable) (*Variable, error) {
					y2, err := tape.NewVariable(m2, false)
					if err != nil {
						return nil, err
					}
					y, err := tape.MatMul(x, y2)
					if err != nil {
						return nil, err
					}
					return tape.Sum(y)
				})
			})
			t.Run("reshape", func(t *testing.T) {
				runGradcheckOp(t, dt, a, func(_ context.Context, tape *Tape, x *Variable) (*Variable, error) {
					y, err := tape.Reshape(x, 3, 2)
					if err != nil {
						return nil, err
					}
					return tape.Sum(y)
				})
			})
			t.Run("view", func(t *testing.T) {
				runGradcheckOp(t, dt, a, func(_ context.Context, tape *Tape, x *Variable) (*Variable, error) {
					y, err := tape.View(x, 6)
					if err != nil {
						return nil, err
					}
					return tape.Sum(y)
				})
			})
			t.Run("transpose", func(t *testing.T) {
				runGradcheckOp(t, dt, a, func(_ context.Context, tape *Tape, x *Variable) (*Variable, error) {
					y, err := tape.Transpose(x, 1, 0)
					if err != nil {
						return nil, err
					}
					return tape.Sum(y)
				})
			})
		})
	}
}

// memastikan opsi default CheckGradient tipe-aware dipakai saat MaxElements default
func TestGradcheckDefaultOptionsAreDTypeAware(t *testing.T) {
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		dt := dt
		t.Run(dt.String(), func(t *testing.T) {
			input := gradcheckTensor(t, dt, []int64{4}, func(i int) float64 { return 0.5 + float64(i)*0.1 })
			defer input.Close()
			res, err := CheckGradient(context.Background(), input, func(_ context.Context, tape *Tape, x *Variable) (*Variable, error) {
				y, err := tape.Mul(x, x)
				if err != nil {
					return nil, err
				}
				return tape.Sum(y)
			}, GradientCheckOptions{})
			if err != nil {
				t.Fatalf("CheckGradient: %v", err)
			}
			if !res.Passed {
				t.Fatalf("failed: abs=%g rel=%g", res.MaxAbsoluteError, res.MaxRelativeError)
			}
		})
	}
}

func TestGradcheckRejectsUnsupportedDType(t *testing.T) {
	in, err := tensor.From([]int32{1, 2, 3}, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer in.Close()
	_, err = CheckGradient(context.Background(), in, func(_ context.Context, tape *Tape, x *Variable) (*Variable, error) {
		return tape.Sum(x)
	}, GradientCheckOptions{})
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestGradcheckComposedOps(t *testing.T) {
	dtypes := []dtype.DType{dtype.Float32, dtype.Float64}
	for _, dt := range dtypes {
		dt := dt
		t.Run(dt.String(), func(t *testing.T) {
			x := gradcheckTensor(t, dt, []int64{2, 3}, func(i int) float64 { return 0.4 + float64(i)*0.07 })
			defer x.Close()
			w := gradcheckTensor(t, dt, []int64{3, 2}, func(i int) float64 { return -0.3 + float64(i)*0.11 })
			defer w.Close()
			bias := gradcheckTensor(t, dt, []int64{2, 2}, func(i int) float64 { return 0.1 * float64(i+1) })
			defer bias.Close()

			t.Run("matmul_add_sum", func(t *testing.T) {
				runGradcheckOp(t, dt, x, func(_ context.Context, tape *Tape, xv *Variable) (*Variable, error) {
					wv, err := tape.NewVariable(w, false)
					if err != nil {
						return nil, err
					}
					bv, err := tape.NewVariable(bias, false)
					if err != nil {
						return nil, err
					}
					mm, err := tape.MatMul(xv, wv)
					if err != nil {
						return nil, err
					}
					added, err := tape.Add(mm, bv)
					if err != nil {
						return nil, err
					}
					return tape.Sum(added)
				})
			})

			t.Run("exp_mul_mean", func(t *testing.T) {
				small := gradcheckTensor(t, dt, []int64{2, 3}, func(i int) float64 { return -0.2 + float64(i)*0.05 })
				defer small.Close()
				runGradcheckOp(t, dt, small, func(_ context.Context, tape *Tape, xv *Variable) (*Variable, error) {
					ex, err := tape.Exp(xv)
					if err != nil {
						return nil, err
					}
					sq, err := tape.Mul(ex, ex)
					if err != nil {
						return nil, err
					}
					return tape.Mean(sq)
				})
			})

			t.Run("reshape_transpose_sum", func(t *testing.T) {
				runGradcheckOp(t, dt, x, func(_ context.Context, tape *Tape, xv *Variable) (*Variable, error) {
					r, err := tape.Reshape(xv, 3, 2)
					if err != nil {
						return nil, err
					}
					tr, err := tape.Transpose(r, 1, 0)
					if err != nil {
						return nil, err
					}
					return tape.Sum(tr)
				})
			})

			t.Run("neg_log_div_sum", func(t *testing.T) {
				pos := gradcheckTensor(t, dt, []int64{2, 3}, func(i int) float64 { return 0.5 + float64(i)*0.1 })
				defer pos.Close()
				den := gradcheckTensor(t, dt, []int64{2, 3}, func(i int) float64 { return 1.2 + float64(i)*0.05 })
				defer den.Close()
				runGradcheckOp(t, dt, pos, func(_ context.Context, tape *Tape, xv *Variable) (*Variable, error) {
					dv, err := tape.NewVariable(den, false)
					if err != nil {
						return nil, err
					}
					logv, err := tape.Log(xv)
					if err != nil {
						return nil, err
					}
					divv, err := tape.Div(logv, dv)
					if err != nil {
						return nil, err
					}
					negv, err := tape.Neg(divv)
					if err != nil {
						return nil, err
					}
					return tape.Sum(negv)
				})
			})
		})
	}
}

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
