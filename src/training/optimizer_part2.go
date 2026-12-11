package training

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Close menutup trainer optimizer secara permanen; Run setelah Close
// ditolak. Close tidak menutup optimizer, scheduler, atau tape milik
// pemanggil.
func (t *OptimizerTrainer) Close() error {
	if t == nil {
		return fmt.Errorf("%w: nil optimizer trainer", errs.ErrInvalidArgument)
	}
	return t.lc.close()
}

// RequestStop meminta run yang sedang berjalan berhenti secara anggun pada
// batas batch/epok berikutnya (status akhir completed, hasil parsial).
func (t *OptimizerTrainer) RequestStop() {
	if t == nil {
		return
	}
	t.lc.requestStop()
}

// readFloatValues membaca nilai float64 dari tensor.
func readFloatValues(value *tensor.Tensor) ([]float64, error) {
	metadata, err := value.Metadata()
	if err != nil {
		return nil, err
	}
	switch metadata.DType() {
	case dtype.Float64:
		return tensor.Read[float64](value)
	case dtype.Float32:
		items, err := tensor.Read[float32](value)
		if err != nil {
			return nil, err
		}
		result := make([]float64, len(items))
		for i, item := range items {
			result[i] = float64(item)
		}
		return result, nil
	default:
		return nil, errs.ErrUnsupportedDType
	}
}
