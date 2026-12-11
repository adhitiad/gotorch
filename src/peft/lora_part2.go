package peft

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
)

// Merge menjumlahkan delta ke base weight. Pemanggilan ulang tidak melakukan apa-apa.
func (l *LoRALinear) Merge() error {
	return l.setMerged(true)
}

// Unmerge mengurangi delta dari base weight. Pemanggilan ulang tidak melakukan apa-apa.
func (l *LoRALinear) Unmerge() error {
	return l.setMerged(false)
}

func (l *LoRALinear) setMerged(target bool) error {
	if l == nil {
		return errs.ErrInvalidArgument
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.merged == target {
		return nil
	}
	linear, ok := l.Base.(LinearLike)
	if !ok || linear.WeightParameter() == nil {
		return fmt.Errorf("%w: LoRA merge requires a linear base with weight access", errs.ErrUnsupportedOperation)
	}
	weight := linear.WeightParameter()
	metadata, err := weight.Value().Metadata()
	if err != nil {
		return err
	}
	dims := metadata.Shape().Dims()
	if len(dims) != 2 || dims[0] != l.OutputDim() || dims[1] != l.InputDim() {
		return errs.ErrGradientShapeMismatch
	}
	rank := l.A.Value()
	if rank == nil || l.B.Value() == nil {
		return errs.ErrInvalidState
	}
	aValues, err := readFloatValues(rank)
	if err != nil {
		return err
	}
	bValues, err := readFloatValues(l.B.Value())
	if err != nil {
		return err
	}
	delta, err := l.deltaWeight(aValues, bValues)
	if err != nil {
		return err
	}
	err = weight.Update(func(values []float64) ([]float64, error) {
		if target {
			for index := range values {
				values[index] += delta[index]
			}
		} else {
			for index := range values {
				values[index] -= delta[index]
			}
		}
		return values, nil
	})
	if err != nil {
		return err
	}
	l.merged = target
	return nil
}

func (l *LoRALinear) deltaWeight(aValues, bValues []float64) ([]float64, error) {
	dims, err := l.A.Value().Metadata()
	if err != nil {
		return nil, err
	}
	shape := dims.Shape().Dims()
	rank, inputDim := int(shape[0]), int(shape[1])
	outputDim := int(l.OutputDim())
	if len(aValues) != rank*inputDim || len(bValues) != outputDim*rank {
		return nil, errs.ErrGradientShapeMismatch
	}
	delta := make([]float64, outputDim*inputDim)
	for row := 0; row < outputDim; row++ {
		for column := 0; column < inputDim; column++ {
			var total float64
			for index := 0; index < rank; index++ {
				total += bValues[row*rank+index] * aValues[index*inputDim+column]
			}
			delta[row*inputDim+column] = l.Scale * total
		}
	}
	return delta, nil
}
