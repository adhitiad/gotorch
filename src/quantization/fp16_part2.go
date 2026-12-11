package quantization

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// convertTensorToFloat64FromFloat16 mengonversi tensor float16 ke float64.
func convertTensorToFloat64FromFloat16(t *tensor.Tensor, dims []int64) (*tensor.Tensor, error) {
	values, err := tensor.Read[tensor.Float16Bits](t)
	if err != nil {
		return nil, err
	}
	f64 := make([]float64, len(values))
	for i, v := range values {
		f64[i] = Float16ToFloat64(v)
	}
	out, err := tensor.NewTensor(dtype.Float64, dims...)
	if err != nil {
		return nil, err
	}
	if err := tensor.Write(out, f64); err != nil {
		out.Close()
		return nil, err
	}
	return out, nil
}

// convertTensorToFloat64FromBFloat16 mengonversi tensor bfloat16 ke float64.
func convertTensorToFloat64FromBFloat16(t *tensor.Tensor, dims []int64) (*tensor.Tensor, error) {
	values, err := tensor.Read[tensor.BFloat16Bits](t)
	if err != nil {
		return nil, err
	}
	f64 := make([]float64, len(values))
	for i, v := range values {
		f64[i] = BFloat16ToFloat64(v)
	}
	out, err := tensor.NewTensor(dtype.Float64, dims...)
	if err != nil {
		return nil, err
	}
	if err := tensor.Write(out, f64); err != nil {
		out.Close()
		return nil, err
	}
	return out, nil
}

// ConvertTensorToFloat64 mengonversi tensor float16/bfloat16 ke tensor
// dtype.Float64.
func ConvertTensorToFloat64(t *tensor.Tensor) (*tensor.Tensor, error) {
	if t == nil {
		return nil, errs.ErrInvalidArgument
	}
	meta, err := t.Metadata()
	if err != nil {
		return nil, err
	}
	dims := meta.Shape().Dims()
	switch meta.DType() {
	case dtype.Float16:
		return convertTensorToFloat64FromFloat16(t, dims)
	case dtype.BFloat16:
		return convertTensorToFloat64FromBFloat16(t, dims)
	default:
		return nil, fmt.Errorf("%w: cannot convert dtype %s to float64", errs.ErrUnsupportedDType, meta.DType())
	}
}
