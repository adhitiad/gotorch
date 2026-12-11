package autograd

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func scatterNumberTensor(data, index, src *tensor.Tensor, axis int) (*tensor.Tensor, error) {
	dv, dt, dShape, err := readNumbers(data)
	if err != nil {
		return nil, err
	}
	iv, iShape, err := readIntIndices(index)
	if err != nil {
		return nil, err
	}
	sv, _, sShape, err := readNumbers(src)
	if err != nil {
		return nil, err
	}
	rank := len(dShape)
	ax := axis
	if ax < 0 {
		ax = rank + ax
	}
	if ax < 0 || ax >= rank || len(iShape) != rank || len(sShape) != rank {
		return nil, fmt.Errorf("%w: scatter shape/axis", errs.ErrInvalidShape)
	}
	for d := 0; d < rank; d++ {
		if iShape[d] != sShape[d] || (d != ax && iShape[d] != dShape[d]) {
			return nil, errs.ErrGradientShapeMismatch
		}
	}
	out := append([]float64(nil), dv...)
	dStrides := rowMajorStrides(dShape)
	iStrides := rowMajorStrides(iShape)
	n := int64(1)
	for _, d := range iShape {
		n *= d
	}
	for i := int64(0); i < n; i++ {
		coords := coordsFromFlat(i, iShape, iStrides)
		idx := iv[i]
		if idx < 0 {
			idx += dShape[ax]
		}
		if idx < 0 || idx >= dShape[ax] {
			return nil, fmt.Errorf("%w: scatter index", errs.ErrOutOfBounds)
		}
		dCoords := append([]int64(nil), coords...)
		dCoords[ax] = idx
		out[flatFromCoords(dCoords, dStrides)] = sv[i]
	}
	return numberTensor(dt, out, dShape...)
}

func zeroLike(reference *tensor.Tensor) (*tensor.Tensor, error) {
	meta, err := reference.Metadata()
	if err != nil {
		return nil, err
	}
	shape := append([]int64(nil), meta.Shape().Dims()...)
	n, err := meta.Numel()
	if err != nil {
		return nil, err
	}
	switch meta.DType() {
	case dtype.Float32:
		return tensor.From(make([]float32, int(n)), shape...)
	case dtype.Float64:
		return tensor.From(make([]float64, int(n)), shape...)
	case dtype.Int32:
		return tensor.From(make([]int32, int(n)), shape...)
	case dtype.Int64:
		return tensor.From(make([]int64, int(n)), shape...)
	default:
		return fillLike(reference, 0)
	}
}
