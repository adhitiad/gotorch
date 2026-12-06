package nn

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestActivationGradientsFloat32(t *testing.T) {
	input := newTestTensor(t, dtype.Float32, []int64{2, 3}, []float64{-0.8, 0.2, 1.4, 0.5, -1.1, 0.7})
	cases := []struct {
		name string
		fn   func(context.Context, *autograd.Tape, *autograd.Variable) (*autograd.Variable, error)
	}{
		{"relu", activationCase("relu", NewReLU)},
		{"sigmoid", activationCase("sigmoid", NewSigmoid)},
		{"tanh", activationCase("tanh", NewTanh)},
		{"gelu", activationCase("gelu", NewGELU)},
		{"gelu_tanh", activationCase("gelu_tanh", NewGELUTanh)},
		{"silu", activationCase("silu", NewSiLU)},
		{"softmax", functionalScalarCase(func(ctx *Context, leaf *autograd.Variable) (*autograd.Variable, error) {
			return Softmax(ctx, leaf)
		})},
		{"log_softmax", functionalScalarCase(func(ctx *Context, leaf *autograd.Variable) (*autograd.Variable, error) {
			return LogSoftmax(ctx, leaf)
		})},
	}
	for _, item := range cases {
		item := item
		t.Run(item.name, func(t *testing.T) {
			checkLayerGradient(t, input, item.fn)
		})
	}
}

func TestMathOperationGradientsFloat32(t *testing.T) {
	left := newTestTensor(t, dtype.Float32, []int64{2, 2}, []float64{1, 2, 3, 4})
	right := newTestTensor(t, dtype.Float32, []int64{2, 2}, []float64{0.5, -1, 1.5, 0.25})
	t.Run("matmul", func(t *testing.T) {
		for i := range []*tensor.Tensor{left, right} {
			checkArgumentGradient(t, i, []*tensor.Tensor{left, right}, func(ctx *Context, v []*autograd.Variable) (*autograd.Variable, error) {
				return MatMul(ctx, v[0], v[1])
			})
		}
	})
	matrix := newTestTensor(t, dtype.Float32, []int64{2, 3}, []float64{1, -2, 0.5, 3, 0.25, -1})
	bias := newTestTensor(t, dtype.Float32, []int64{3}, []float64{0.1, -0.2, 0.3})
	t.Run("bias_add", func(t *testing.T) {
		for i := range []*tensor.Tensor{matrix, bias} {
			checkArgumentGradient(t, i, []*tensor.Tensor{matrix, bias}, func(ctx *Context, v []*autograd.Variable) (*autograd.Variable, error) {
				return BiasAdd(ctx, v[0], v[1])
			})
		}
	})
	t.Run("scale_last", func(t *testing.T) {
		cols := newTestTensor(t, dtype.Float32, []int64{3}, []float64{0.5, 1.5, -0.75})
		for i := range []*tensor.Tensor{matrix, cols} {
			checkArgumentGradient(t, i, []*tensor.Tensor{matrix, cols}, func(ctx *Context, v []*autograd.Variable) (*autograd.Variable, error) {
				return ScaleLast(ctx, v[0], v[1])
			})
		}
	})
	t.Run("reshape", func(t *testing.T) {
		checkArgumentGradient(t, 0, []*tensor.Tensor{matrix}, func(ctx *Context, v []*autograd.Variable) (*autograd.Variable, error) {
			return Reshape(ctx, v[0], 3, 2)
		})
	})
	t.Run("transpose", func(t *testing.T) {
		checkArgumentGradient(t, 0, []*tensor.Tensor{matrix}, func(ctx *Context, v []*autograd.Variable) (*autograd.Variable, error) {
			return Transpose(ctx, v[0], 1, 0)
		})
	})
}

func TestNormalizationGradientsFloat32(t *testing.T) {
	input := newTestTensor(t, dtype.Float32, []int64{2, 3}, []float64{-1.2, 0.4, 2.1, 0.7, -0.3, 1.6})
	gamma := newTestTensor(t, dtype.Float32, []int64{3}, []float64{1.1, 0.8, 0.5})
	beta := newTestTensor(t, dtype.Float32, []int64{3}, []float64{0.2, -0.1, 0.3})
	for i := range []*tensor.Tensor{input, gamma, beta} {
		i := i
		t.Run([]string{"input", "gamma", "beta"}[i], func(t *testing.T) {
			checkArgumentGradient(t, i, []*tensor.Tensor{input, gamma, beta}, func(ctx *Context, v []*autograd.Variable) (*autograd.Variable, error) {
				return layerNormOperation(t, ctx, v)
			})
		})
	}
	for i := range []*tensor.Tensor{input, gamma} {
		i := i
		t.Run([]string{"rms_input", "rms_gamma"}[i], func(t *testing.T) {
			checkArgumentGradient(t, i, []*tensor.Tensor{input, gamma}, func(ctx *Context, v []*autograd.Variable) (*autograd.Variable, error) {
				return rmsNormOperation(t, ctx, v)
			})
		})
	}
}

func TestLossGradientsFloat32(t *testing.T) {
	pred := newTestTensor(t, dtype.Float32, []int64{2, 2}, []float64{1.2, -0.4, 0.3, 2.1})
	target := newTestTensor(t, dtype.Float32, []int64{2, 2}, []float64{0.5, -1, 1, 0})
	for _, reduction := range []Reduction{ReductionMean, ReductionSum} {
		reduction := reduction
		t.Run("mse_"+string(reduction), func(t *testing.T) {
			checkArgumentGradient(t, 0, []*tensor.Tensor{pred, target}, func(ctx *Context, v []*autograd.Variable) (*autograd.Variable, error) {
				loss, err := NewMSELoss("mse", reduction)
				if err != nil {
					return nil, err
				}
				defer loss.Close()
				return loss.Forward(ctx, v[0], v[1])
			})
		})
	}
	logits := newTestTensor(t, dtype.Float32, []int64{2, 3}, []float64{2, 0.5, -1, 0.2, 1.5, -0.3})
	classes := newIntTensor(t, []int64{2}, []int64{2, 1})
	t.Run("cross_entropy", func(t *testing.T) {
		checkArgumentGradient(t, 0, []*tensor.Tensor{logits, classes}, func(ctx *Context, v []*autograd.Variable) (*autograd.Variable, error) {
			loss, err := NewCrossEntropyLoss("cross_entropy")
			if err != nil {
				return nil, err
			}
			defer loss.Close()
			return loss.Forward(ctx, v[0], v[1])
		})
	})
}

func TestLinearNoBiasGradients(t *testing.T) {
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		dt := dt
		t.Run(dt.String(), func(t *testing.T) {
			input := newTestTensor(t, dt, []int64{2, 2}, []float64{1, 2, 3, 4})
			weight := newTestTensor(t, dt, []int64{2, 2}, []float64{0.5, -0.25, 1.5, 0.75})
			inputs := []*tensor.Tensor{input, weight}
			for i := range inputs {
				i := i
				checkArgumentGradient(t, i, inputs, func(ctx *Context, v []*autograd.Variable) (*autograd.Variable, error) {
					return applyOperation(ctx, OpLinearNoBias, v, func() (tensorData, error) {
						id, err := variableData(v[0])
						if err != nil {
							return tensorData{}, err
						}
						wd, err := variableData(v[1])
						if err != nil {
							return tensorData{}, err
						}
						// bias dummy not used by LinearNoBias forward data path; provide zero bias
						bd := tensorData{dtype: id.dtype, dims: []int64{wd.dims[0]}, values: make([]float64, wd.dims[0])}
						return linearData(id, wd, bd, false)
					})
				})
			}
		})
	}
}

func TestExtraOperationGradientsFloat32(t *testing.T) {
	// scale
	matrix := newTestTensor(t, dtype.Float32, []int64{2, 3}, []float64{1, -2, 0.5, 3, 0.25, -1})
	scale := newTestTensor(t, dtype.Float32, nil, []float64{2.5})
	t.Run("scale", func(t *testing.T) {
		checkArgumentGradient(t, 0, []*tensor.Tensor{matrix, scale}, func(ctx *Context, v []*autograd.Variable) (*autograd.Variable, error) {
			return Scale(ctx, v[0], mustVariableData(t, v[1]).values[0])
		})
	})
	// concat_time
	prefix := newTestTensor(t, dtype.Float32, []int64{2, 2, 2}, []float64{1, 2, 3, 4, 5, 6, 7, 8})
	prompt := newTestTensor(t, dtype.Float32, []int64{2, 2}, []float64{0.25, -0.5, 1, 1.5})
	t.Run("concat_time", func(t *testing.T) {
		for i := range []*tensor.Tensor{prefix, prompt} {
			i := i
			checkArgumentGradient(t, i, []*tensor.Tensor{prefix, prompt}, func(ctx *Context, v []*autograd.Variable) (*autograd.Variable, error) {
				return ConcatTime(ctx, v[0], v[1])
			})
		}
	})
	t.Run("concat_time_prefix", func(t *testing.T) {
		for i := range []*tensor.Tensor{prompt, prefix} {
			i := i
			checkArgumentGradient(t, i, []*tensor.Tensor{prompt, prefix}, func(ctx *Context, v []*autograd.Variable) (*autograd.Variable, error) {
				return ConcatTimePrefix(ctx, v[0], v[1])
			})
		}
	})
	// mse none
	pred := newTestTensor(t, dtype.Float32, []int64{2, 2}, []float64{1.2, -0.4, 0.3, 2.1})
	target := newTestTensor(t, dtype.Float32, []int64{2, 2}, []float64{0.5, -1, 1, 0})
	t.Run("mse_none", func(t *testing.T) {
		checkArgumentGradient(t, 0, []*tensor.Tensor{pred, target}, func(ctx *Context, v []*autograd.Variable) (*autograd.Variable, error) {
			loss, err := NewMSELoss("mse", ReductionNone)
			if err != nil {
				return nil, err
			}
			defer loss.Close()
			return loss.Forward(ctx, v[0], v[1])
		})
	})
}

func TestConvPoolEmbeddingRoPEAttentionGradientsFloat32(t *testing.T) {
	t.Run("conv2d", func(t *testing.T) {
		input := newTestTensor(t, dtype.Float32, []int64{1, 1, 2, 2}, []float64{1, 2, 3, 4})
		weight := newTestTensor(t, dtype.Float32, []int64{1, 1, 2, 2}, []float64{0.5, -1, 1.5, 0.25})
		bias := newTestTensor(t, dtype.Float32, []int64{1}, []float64{0.1})
		config := newIntTensor(t, []int64{2}, []int64{1, 0})
		inputs := []*tensor.Tensor{input, weight, bias, config}
		for i := 0; i < 3; i++ {
			i := i
			checkArgumentGradient(t, i, inputs, func(ctx *Context, v []*autograd.Variable) (*autograd.Variable, error) {
				return convOperation(t, ctx, v)
			})
		}
	})
	t.Run("max_pool2d", func(t *testing.T) {
		input := newTestTensor(t, dtype.Float32, []int64{1, 1, 2, 2}, []float64{1, 4, 3, 2})
		config := newIntTensor(t, []int64{4}, []int64{2, 2, 2, 0})
		checkArgumentGradient(t, 0, []*tensor.Tensor{input, config}, func(ctx *Context, v []*autograd.Variable) (*autograd.Variable, error) {
			return poolOperation(t, OpMaxPool2D, ctx, v)
		})
	})
	t.Run("avg_pool2d", func(t *testing.T) {
		input := newTestTensor(t, dtype.Float32, []int64{1, 1, 2, 2}, []float64{1, 4, 3, 2})
		config := newIntTensor(t, []int64{4}, []int64{2, 2, 2, 0})
		checkArgumentGradient(t, 0, []*tensor.Tensor{input, config}, func(ctx *Context, v []*autograd.Variable) (*autograd.Variable, error) {
			return poolOperation(t, OpAvgPool2D, ctx, v)
		})
	})
	t.Run("embedding", func(t *testing.T) {
		weight := newTestTensor(t, dtype.Float32, []int64{3, 2}, []float64{1, 2, 3, 4, 5, 6})
		indices := newIntTensor(t, []int64{2}, []int64{0, 2})
		checkArgumentGradient(t, 0, []*tensor.Tensor{weight, indices}, func(ctx *Context, v []*autograd.Variable) (*autograd.Variable, error) {
			return Embedding(ctx, v[0], v[1])
		})
	})
	t.Run("rope", func(t *testing.T) {
		input := newTestTensor(t, dtype.Float32, []int64{1, 1, 2, 2}, []float64{1, 2, 3, 4})
		cosine := newTestTensor(t, dtype.Float32, []int64{2, 1}, []float64{0.8, 0.5})
		sine := newTestTensor(t, dtype.Float32, []int64{2, 1}, []float64{0.6, 0.8660254})
		checkArgumentGradient(t, 0, []*tensor.Tensor{input, cosine, sine}, func(ctx *Context, v []*autograd.Variable) (*autograd.Variable, error) {
			return RoPE(ctx, v[0], v[1], v[2])
		})
	})
	t.Run("attention", func(t *testing.T) {
		q := newTestTensor(t, dtype.Float32, []int64{1, 1, 2, 2}, []float64{0.2, -0.4, 0.5, 0.1})
		k := newTestTensor(t, dtype.Float32, []int64{1, 1, 2, 2}, []float64{0.9, 0.1, -0.3, 0.8})
		v := newTestTensor(t, dtype.Float32, []int64{1, 1, 2, 2}, []float64{1.2, -0.5, 0.4, 0.7})
		for i := range []*tensor.Tensor{q, k, v} {
			i := i
			checkArgumentGradient(t, i, []*tensor.Tensor{q, k, v}, func(ctx *Context, vars []*autograd.Variable) (*autograd.Variable, error) {
				return Attention(ctx, vars[0], vars[1], vars[2], nil)
			})
		}
	})
}

func TestLinearGradientsBothDTypes(t *testing.T) {
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		dt := dt
		t.Run(dt.String(), func(t *testing.T) {
			input := newTestTensor(t, dt, []int64{2, 2}, []float64{1, 2, 3, 4})
			weight := newTestTensor(t, dt, []int64{2, 2}, []float64{0.5, -0.25, 1.5, 0.75})
			bias := newTestTensor(t, dt, []int64{2}, []float64{0.1, -0.2})
			inputs := []*tensor.Tensor{input, weight, bias}
			for i := range inputs {
				i := i
				checkArgumentGradient(t, i, inputs, func(ctx *Context, v []*autograd.Variable) (*autograd.Variable, error) {
					return applyOperation(ctx, OpLinear, v, func() (tensorData, error) {
						id, err := variableData(v[0])
						if err != nil {
							return tensorData{}, err
						}
						wd, err := variableData(v[1])
						if err != nil {
							return tensorData{}, err
						}
						bd, err := variableData(v[2])
						if err != nil {
							return tensorData{}, err
						}
						return linearData(id, wd, bd, true)
					})
				})
			}
		})
	}
}
