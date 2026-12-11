package autograd

import (
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func concatNumberTensors(inputs []*tensor.Tensor, axis int) (*tensor.Tensor, error) {
	if len(inputs) == 0 {
		return nil, errs.ErrInvalidArgument
	}
	baseVals, dt, baseShape, err := readNumbers(inputs[0])
	if err != nil {
		return nil, err
	}
	rank := len(baseShape)
	ax := axis
	if ax < 0 {
		ax = rank + ax
	}
	if ax < 0 || ax >= rank {
		return nil, fmt.Errorf("%w: concat axis", errs.ErrInvalidArgument)
	}
	outShape := append([]int64(nil), baseShape...)
	allVals := [][]float64{baseVals}
	for i := 1; i < len(inputs); i++ {
		v, dt2, sh, err := readNumbers(inputs[i])
		if err != nil {
			return nil, err
		}
		if dt2 != dt || len(sh) != rank {
			return nil, errs.ErrGradientShapeMismatch
		}
		for d := 0; d < rank; d++ {
			if d != ax && sh[d] != baseShape[d] {
				return nil, errs.ErrGradientShapeMismatch
			}
		}
		outShape[ax] += sh[ax]
		allVals = append(allVals, v)
	}
	outNumel := int64(1)
	for _, d := range outShape {
		outNumel *= d
	}
	out := make([]float64, outNumel)
	outStrides := rowMajorStrides(outShape)
	axisOffset := int64(0)
	for idx, inp := range inputs {
		_, _, sh, _ := readNumbers(inp)
		inStrides := rowMajorStrides(sh)
		n := int64(1)
		for _, d := range sh {
			n *= d
		}
		for i := int64(0); i < n; i++ {
			coords := coordsFromFlat(i, sh, inStrides)
			coords[ax] += axisOffset
			oi := flatFromCoords(coords, outStrides)
			out[oi] = allVals[idx][i]
		}
		axisOffset += sh[ax]
	}
	return numberTensor(dt, out, outShape...)
}

func splitNumberTensor(input *tensor.Tensor, axis int, sizes []int64) ([]*tensor.Tensor, error) {
	vals, dt, shape, err := readNumbers(input)
	if err != nil {
		return nil, err
	}
	rank := len(shape)
	ax := axis
	if ax < 0 {
		ax = rank + ax
	}
	if ax < 0 || ax >= rank {
		return nil, fmt.Errorf("%w: split axis", errs.ErrInvalidArgument)
	}
	// Validasi ukuran di muka: negatif ditolak, dan jumlah yang melebihi
	// dimensi sumbu akan membaca di luar tensor masukan.
	var totalSz int64
	for _, sz := range sizes {
		if sz < 0 {
			return nil, fmt.Errorf("%w: split size %d negative", errs.ErrInvalidArgument, sz)
		}
		if totalSz > math.MaxInt64-sz {
			return nil, errs.ErrShapeOverflow
		}
		totalSz += sz
	}
	if totalSz > shape[ax] {
		return nil, fmt.Errorf("%w: split sizes sum %d exceeds axis dimension %d", errs.ErrInvalidArgument, totalSz, shape[ax])
	}
	inStrides := rowMajorStrides(shape)
	var outs []*tensor.Tensor
	axisOffset := int64(0)
	for _, sz := range sizes {
		outShape := append([]int64(nil), shape...)
		outShape[ax] = sz
		n := int64(1)
		overflow := false
		for _, d := range outShape {
			if d != 0 && n > math.MaxInt64/d {
				overflow = true
				break
			}
			n *= d
		}
		if overflow {
			for _, o := range outs {
				_ = o.Close()
			}
			return nil, errs.ErrShapeOverflow
		}
		out := make([]float64, n)
		outStrides := rowMajorStrides(outShape)
		for i := int64(0); i < n; i++ {
			coords := coordsFromFlat(i, outShape, outStrides)
			inCoords := append([]int64(nil), coords...)
			inCoords[ax] += axisOffset
			ii := flatFromCoords(inCoords, inStrides)
			out[i] = vals[ii]
		}
		t, err := numberTensor(dt, out, outShape...)
		if err != nil {
			for _, o := range outs {
				_ = o.Close()
			}
			return nil, err
		}
		outs = append(outs, t)
		axisOffset += sz
	}
	return outs, nil
}

func stackNumberTensors(inputs []*tensor.Tensor, axis int) (*tensor.Tensor, error) {
	if len(inputs) == 0 {
		return nil, errs.ErrInvalidArgument
	}
	baseVals, dt, baseShape, err := readNumbers(inputs[0])
	if err != nil {
		return nil, err
	}
	rank := len(baseShape)
	ax := axis
	if ax < 0 {
		ax = rank + 1 + ax
	}
	if ax < 0 || ax > rank {
		return nil, fmt.Errorf("%w: stack axis", errs.ErrInvalidArgument)
	}
	for i := 1; i < len(inputs); i++ {
		_, dt2, sh, err := readNumbers(inputs[i])
		if err != nil {
			return nil, err
		}
		if dt2 != dt || len(sh) != rank {
			return nil, errs.ErrGradientShapeMismatch
		}
		for d := 0; d < rank; d++ {
			if sh[d] != baseShape[d] {
				return nil, errs.ErrGradientShapeMismatch
			}
		}
	}
	outShape := make([]int64, 0, rank+1)
	outShape = append(outShape, baseShape[:ax]...)
	outShape = append(outShape, int64(len(inputs)))
	outShape = append(outShape, baseShape[ax:]...)
	outNumel := int64(1)
	for _, d := range outShape {
		outNumel *= d
	}
	out := make([]float64, outNumel)
	outStrides := rowMajorStrides(outShape)
	inStrides := rowMajorStrides(baseShape)
	n := int64(1)
	for _, d := range baseShape {
		n *= d
	}
	for k, inp := range inputs {
		v, _, _, err := readNumbers(inp)
		if err != nil {
			return nil, err
		}
		if k == 0 {
			v = baseVals
		}
		for i := int64(0); i < n; i++ {
			coords := coordsFromFlat(i, baseShape, inStrides)
			outCoords := make([]int64, 0, rank+1)
			outCoords = append(outCoords, coords[:ax]...)
			outCoords = append(outCoords, int64(k))
			outCoords = append(outCoords, coords[ax:]...)
			oi := flatFromCoords(outCoords, outStrides)
			out[oi] = v[i]
		}
	}
	return numberTensor(dt, out, outShape...)
}

func unstackNumberTensor(input *tensor.Tensor, axis int) ([]*tensor.Tensor, error) {
	vals, dt, shape, err := readNumbers(input)
	if err != nil {
		return nil, err
	}
	rank := len(shape)
	ax := axis
	if ax < 0 {
		ax = rank + ax
	}
	if ax < 0 || ax >= rank {
		return nil, fmt.Errorf("%w: unstack axis", errs.ErrInvalidArgument)
	}
	outShape := append([]int64(nil), shape[:ax]...)
	outShape = append(outShape, shape[ax+1:]...)
	n := int64(1)
	for _, d := range outShape {
		n *= d
	}
	inStrides := rowMajorStrides(shape)
	outStrides := rowMajorStrides(outShape)
	var outs []*tensor.Tensor
	for k := int64(0); k < shape[ax]; k++ {
		out := make([]float64, n)
		for i := int64(0); i < n; i++ {
			coords := coordsFromFlat(i, outShape, outStrides)
			inCoords := make([]int64, 0, rank)
			inCoords = append(inCoords, coords[:ax]...)
			inCoords = append(inCoords, k)
			inCoords = append(inCoords, coords[ax:]...)
			ii := flatFromCoords(inCoords, inStrides)
			out[i] = vals[ii]
		}
		t, err := numberTensor(dt, out, outShape...)
		if err != nil {
			for _, o := range outs {
				_ = o.Close()
			}
			return nil, err
		}
		outs = append(outs, t)
	}
	return outs, nil
}

func whereNumberTensors(cond, x, y *tensor.Tensor) (*tensor.Tensor, error) {
	cv, _, cShape, err := readNumbers(cond)
	if err != nil {
		return nil, err
	}
	xv, dt, xShape, err := readNumbers(x)
	if err != nil {
		return nil, err
	}
	yv, _, yShape, err := readNumbers(y)
	if err != nil {
		return nil, err
	}
	if !sameInt64Slice(cShape, xShape) || !sameInt64Slice(xShape, yShape) {
		return nil, errs.ErrGradientShapeMismatch
	}
	out := make([]float64, len(xv))
	for i := range out {
		if cv[i] != 0 {
			out[i] = xv[i]
		} else {
			out[i] = yv[i]
		}
	}
	return numberTensor(dt, out, xShape...)
}

func sameInt64Slice(a, b []int64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func readIntIndices(t *tensor.Tensor) ([]int64, []int64, error) {
	meta, err := t.Metadata()
	if err != nil {
		return nil, nil, err
	}
	shape := append([]int64(nil), meta.Shape().Dims()...)
	n, err := meta.Numel()
	if err != nil {
		return nil, nil, err
	}
	switch meta.DType() {
	case dtype.Int32:
		v, err := tensor.Read[int32](t)
		if err != nil {
			return nil, nil, err
		}
		out := make([]int64, len(v))
		for i, x := range v {
			out[i] = int64(x)
		}
		return out, shape, nil
	case dtype.Int64:
		v, err := tensor.Read[int64](t)
		if err != nil {
			return nil, nil, err
		}
		out := make([]int64, len(v))
		copy(out, v)
		return out, shape, nil
	default:
		_ = n
		return nil, nil, fmt.Errorf("%w: gather/scatter index must be int32/int64", errs.ErrUnsupportedDType)
	}
}

func gatherNumberTensor(data, index *tensor.Tensor, axis int) (*tensor.Tensor, error) {
	dv, dt, dShape, err := readNumbers(data)
	if err != nil {
		return nil, err
	}
	iv, iShape, err := readIntIndices(index)
	if err != nil {
		return nil, err
	}
	rank := len(dShape)
	ax := axis
	if ax < 0 {
		ax = rank + ax
	}
	if ax < 0 || ax >= rank || len(iShape) != rank {
		return nil, fmt.Errorf("%w: gather shape/axis", errs.ErrInvalidShape)
	}
	for d := 0; d < rank; d++ {
		if d != ax && iShape[d] != dShape[d] {
			return nil, errs.ErrGradientShapeMismatch
		}
	}
	outNumel := int64(1)
	for _, d := range iShape {
		outNumel *= d
	}
	out := make([]float64, outNumel)
	dStrides := rowMajorStrides(dShape)
	iStrides := rowMajorStrides(iShape)
	for i := int64(0); i < outNumel; i++ {
		coords := coordsFromFlat(i, iShape, iStrides)
		idx := iv[i]
		if idx < 0 {
			idx += dShape[ax]
		}
		if idx < 0 || idx >= dShape[ax] {
			return nil, fmt.Errorf("%w: gather index", errs.ErrOutOfBounds)
		}
		dCoords := append([]int64(nil), coords...)
		dCoords[ax] = idx
		out[i] = dv[flatFromCoords(dCoords, dStrides)]
	}
	return numberTensor(dt, out, iShape...)
}
