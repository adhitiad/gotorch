package training

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
)

// mlpForwardLayer adalah satu layer yang dapat dirangkai berurutan.
type mlpForwardLayer interface {
	Forward(ctx *nn.Context, input *autograd.Variable) (*autograd.Variable, error)
}

// mlpSequential adalah kontainer berurutan minimal Linear/aktivasi untuk
// resep MLP; parameternya terdaftar sebagai modul anak.
type mlpSequential struct {
	*nn.ModuleBase
	layers []mlpForwardLayer
}

func newMLPSequential(name string, children ...nn.Module) (*mlpSequential, error) {
	base, err := nn.NewModule(name)
	if err != nil {
		return nil, err
	}
	seq := &mlpSequential{ModuleBase: base}
	for _, child := range children {
		layer, ok := child.(mlpForwardLayer)
		if !ok {
			_ = base.Close()
			return nil, fmt.Errorf("%w: layer %q does not support sequential forward", errs.ErrInvalidArgument, child.Name())
		}
		if err := base.RegisterModule(child); err != nil {
			_ = base.Close()
			return nil, err
		}
		seq.layers = append(seq.layers, layer)
	}
	return seq, nil
}

// Forward menjalankan layer-layer secara berurutan.
func (m *mlpSequential) Forward(ctx *nn.Context, input *autograd.Variable) (*autograd.Variable, error) {
	current := input
	var err error
	for _, layer := range m.layers {
		current, err = layer.Forward(ctx, current)
		if err != nil {
			return nil, err
		}
	}
	return current, nil
}

func mlpBatchTensors(batch *data.Batch, inputDim int64) (*tensor.Tensor, *tensor.Tensor, error) {
	samples := batch.Samples()
	inputs := make([]float64, 0, len(samples)*int(inputDim))
	targets := make([]float64, 0, len(samples))
	for position, sample := range samples {
		xValue, ok := sample.Value("x")
		if !ok {
			return nil, nil, fmt.Errorf("%w: sample %d has no x field", errs.ErrInvalidArgument, position)
		}
		xValues, ok := xValue.([]float64)
		if !ok || int64(len(xValues)) != inputDim {
			return nil, nil, fmt.Errorf("%w: sample %d x must be []float64 of length %d", errs.ErrInvalidArgument, position, inputDim)
		}
		inputs = append(inputs, xValues...)

		yValue, ok := sample.Value("y")
		if !ok {
			return nil, nil, fmt.Errorf("%w: sample %d has no y field", errs.ErrInvalidArgument, position)
		}
		switch y := yValue.(type) {
		case []float64:
			if len(y) != 1 {
				return nil, nil, fmt.Errorf("%w: sample %d y must have length 1", errs.ErrInvalidArgument, position)
			}
			targets = append(targets, y[0])
		case float64:
			targets = append(targets, y)
		default:
			return nil, nil, fmt.Errorf("%w: sample %d y must be float64 or []float64", errs.ErrInvalidArgument, position)
		}
	}
	inputTensor, err := tensor.From[float64](inputs, int64(len(samples)), inputDim)
	if err != nil {
		return nil, nil, err
	}
	targetTensor, err := tensor.From[float64](targets, int64(len(samples)), 1)
	if err != nil {
		_ = inputTensor.Close()
		return nil, nil, err
	}
	return inputTensor, targetTensor, nil
}
