package distributed

import (
	"fmt"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
)

func setLinearParams(model nn.Module, weight, bias float64) error {
	for _, named := range model.Parameters() {
		value := weight
		if named.Name == "bias" || strings.HasSuffix(named.Name, ".bias") {
			value = bias
		}
		if err := named.Parameter.Update(func(values []float64) ([]float64, error) {
			out := make([]float64, len(values))
			for i := range out {
				out[i] = value
			}
			return out, nil
		}); err != nil {
			return err
		}
	}
	return nil
}

func readLinearParams(model nn.Module) (float64, float64, error) {
	var weight, bias float64
	for _, named := range model.Parameters() {
		value := named.Parameter.Value()
		if value == nil {
			return 0, 0, errs.ErrInvalidState
		}
		values, err := tensor.Read[float64](value)
		if err != nil {
			return 0, 0, fmt.Errorf("read parameter %q: %w", named.Name, err)
		}
		if len(values) == 0 {
			return 0, 0, fmt.Errorf("empty parameter %s", named.Name)
		}
		switch {
		case named.Name == "weight" || strings.HasSuffix(named.Name, ".weight"):
			weight = values[0]
		case named.Name == "bias" || strings.HasSuffix(named.Name, ".bias"):
			bias = values[0]
		}
	}
	return weight, bias, nil
}
