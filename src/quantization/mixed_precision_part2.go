package quantization

import (
	"github.com/adhitiad/gotorch/src/tensor"
)

// Stats mengembalikan statistik executor untuk diagnostik.
func (e *MixedPrecisionExecutor) Stats() map[string]interface{} {
	if e == nil {
		return nil
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	result := make(map[string]interface{}, len(e.floatParams))
	for name, values := range e.floatParams {
		var minVal, maxVal, sum float64
		for i, v := range values {
			fv := float64(v)
			if i == 0 {
				minVal = fv
				maxVal = fv
			}
			if fv < minVal {
				minVal = fv
			}
			if fv > maxVal {
				maxVal = fv
			}
			sum += fv
		}
		result[name] = map[string]interface{}{
			"count":        len(values),
			"min":          minVal,
			"max":          maxVal,
			"mean":         sum / float64(len(values)),
			"paramDtype":   e.policy.ParamDtype.String(),
			"computeDtype": e.policy.ComputeDtype.String(),
		}
	}
	return result
}

// Close melepaskan semua resource executor.
func (e *MixedPrecisionExecutor) Close() error {
	if e == nil {
		return nil
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	for _, stored := range e.paramStorage {
		_ = stored.Close()
	}
	e.paramStorage = make(map[string]*tensor.Tensor)
	e.floatParams = make(map[string][]float32)
	return nil
}
