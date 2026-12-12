package autograd

import (
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/storage"
	"github.com/adhitiad/gotorch/src/tensor"
)

func normalizeAxes(axes []int, rank int) ([]int, error) {
	if rank < 0 {
		return nil, fmt.Errorf("%w: invalid rank %d", errs.ErrInvalidArgument, rank)
	}
	if len(axes) == 0 {
		out := make([]int, rank)
		for i := 0; i < rank; i++ {
			out[i] = i
		}
		return out, nil
	}
	seen := make(map[int]bool, len(axes))
	out := make([]int, 0, len(axes))
	for _, a := range axes {
		ax := a
		if ax < 0 {
			ax = rank + ax
		}
		if ax < 0 || ax >= rank {
			return nil, fmt.Errorf("%w: axis %d out of range for rank %d", errs.ErrInvalidArgument, a, rank)
		}
		if seen[ax] {
			return nil, fmt.Errorf("%w: duplicate reduction axis %d", errs.ErrInvalidArgument, a)
		}
		seen[ax] = true
		out = append(out, ax)
	}
	return out, nil
}

func reduceAxesShape(shape []int64, axes []int, keepDims bool) []int64 {
	reduced := make(map[int]bool, len(axes))
	for _, a := range axes {
		reduced[a] = true
	}
	out := make([]int64, 0, len(shape))
	for i, d := range shape {
		if reduced[i] {
			if keepDims {
				out = append(out, 1)
			}
			continue
		}
		out = append(out, d)
	}
	return out
}

func reductionCount(shape []int64, axes []int) int64 {
	count := int64(1)
	for _, a := range axes {
		count *= shape[a]
	}
	return count
}

func reduceAxesNumberTensor(input *tensor.Tensor, axes []int, keepDims bool, mean bool) (*tensor.Tensor, error) {
	values, elementType, shape, err := readNumbers(input)
	if err != nil {
		return nil, err
	}
	normAxes, err := normalizeAxes(axes, len(shape))
	if err != nil {
		return nil, err
	}
	outShape := reduceAxesShape(shape, normAxes, keepDims)
	outNumel, err := checkedNumel(outShape)
	if err != nil {
		return nil, err
	}
	out := make([]float64, outNumel)
	counts := make([]int64, outNumel)
	inStrides := rowMajorStrides(shape)
	outStrides := rowMajorStrides(outShape)
	reduced := make(map[int]bool, len(normAxes))
	for _, a := range normAxes {
		reduced[a] = true
	}
	total := int64(len(values))
	for li := int64(0); li < total; li++ {
		rem := li
		oi := int64(0)
		outDimIdx := 0
		for d := 0; d < len(shape); d++ {
			coord := rem / inStrides[d]
			rem = rem % inStrides[d]
			if reduced[d] {
				if keepDims {
					if outDimIdx < len(outStrides) {
						oi += 0 * outStrides[outDimIdx]
					}
					outDimIdx++
				}
				continue
			}
			if outDimIdx < len(outStrides) {
				oi += coord * outStrides[outDimIdx]
			}
			outDimIdx++
		}
		out[oi] += values[li]
		counts[oi]++
	}
	if mean {
		for i := range out {
			if counts[i] == 0 {
				return nil, fmt.Errorf("%w: mean reduction over empty tensor", errs.ErrInvalidArgument)
			}
			out[i] /= float64(counts[i])
		}
	}
	if len(outShape) == 0 {
		return numberTensor(elementType, out)
	}
	return numberTensor(elementType, out, outShape...)
}

func expandAxesGradient(gradOut, input *tensor.Tensor, axes []int, keepDims bool, mean bool) (*tensor.Tensor, error) {
	gv, gt, _, err := readNumbers(gradOut)
	if err != nil {
		return nil, err
	}
	ivMeta, err := input.Metadata()
	if err != nil {
		return nil, err
	}
	inShape := ivMeta.Shape().Dims()
	normAxes, err := normalizeAxes(axes, len(inShape))
	if err != nil {
		return nil, err
	}
	inNumelV, err := ivMeta.Numel()
	if err != nil {
		return nil, err
	}
	out := make([]float64, inNumelV)
	inStrides := rowMajorStrides(inShape)
	outShape := reduceAxesShape(inShape, normAxes, keepDims)
	outStrides := rowMajorStrides(outShape)
	reduced := make(map[int]bool, len(normAxes))
	for _, a := range normAxes {
		reduced[a] = true
	}
	scale := 1.0
	if mean {
		den := reductionCount(inShape, normAxes)
		if den == 0 {
			return nil, fmt.Errorf("%w: mean reduction over empty tensor", errs.ErrInvalidArgument)
		}
		scale = 1.0 / float64(den)
	}
	for li := int64(0); li < inNumelV; li++ {
		rem := li
		oi := int64(0)
		outDimIdx := 0
		for d := 0; d < len(inShape); d++ {
			coord := rem / inStrides[d]
			rem = rem % inStrides[d]
			if reduced[d] {
				if keepDims {
					if outDimIdx < len(outStrides) {
						oi += 0 * outStrides[outDimIdx]
					}
					outDimIdx++
				}
				continue
			}
			if outDimIdx < len(outStrides) {
				oi += coord * outStrides[outDimIdx]
			}
			outDimIdx++
		}
		gvIdx := oi
		if len(gv) == 1 && len(outShape) == 0 {
			gvIdx = 0
		}
		out[li] = gv[gvIdx] * scale
	}
	return numberTensor(gt, out, inShape...)
}

func expandAxisGradient(gradOut, input *tensor.Tensor, axis int, keepDims bool, mean bool) (*tensor.Tensor, error) {
	return expandAxesGradient(gradOut, input, []int{axis}, keepDims, mean)
}

func reduceAxisNumberTensor(input *tensor.Tensor, axis int, keepDims bool, mean bool) (*tensor.Tensor, error) {
	return reduceAxesNumberTensor(input, []int{axis}, keepDims, mean)
}

func matmulNumberTensors(left, right *tensor.Tensor) (*tensor.Tensor, error) {
	lv, lt, ls, err := readNumbers(left)
	if err != nil {
		return nil, err
	}
	rv, rt, rs, err := readNumbers(right)
	if err != nil {
		return nil, err
	}
	if lt != rt {
		return nil, errs.ErrGradientShapeMismatch
	}
	if len(ls) != 2 || len(rs) != 2 {
		return nil, fmt.Errorf("%w: matmul currently supports rank-2 tensors, got %v and %v", errs.ErrUnsupportedOperation, ls, rs)
	}
	m, k1 := ls[0], ls[1]
	k2, n := rs[0], rs[1]
	if k1 != k2 {
		return nil, fmt.Errorf("%w: matmul inner dimensions mismatch %d and %d", errs.ErrGradientShapeMismatch, k1, k2)
	}
	if m < 0 || n < 0 || k1 < 0 {
		return nil, fmt.Errorf("%w: matmul negative dimension %v x %v", errs.ErrInvalidShape, ls, rs)
	}
	if m > 0 && n > math.MaxInt64/m {
		return nil, errs.ErrShapeOverflow
	}
	if m > 0 && n > (storage.MaxAllocationBytes/8)/m {
		return nil, fmt.Errorf("%w: matmul output %d x %d exceeds allocation limit", errs.ErrResourceExhausted, m, n)
	}
	out := make([]float64, m*n)
	for i := int64(0); i < m; i++ {
		for j := int64(0); j < n; j++ {
			var sum float64
			for k := int64(0); k < k1; k++ {
				sum += lv[i*k1+k] * rv[k*n+j]
			}
			out[i*n+j] = sum
		}
	}
	return numberTensor(lt, out, m, n)
}

func transpose2DNumberTensor(input *tensor.Tensor) (*tensor.Tensor, error) {
	v, t, s, err := readNumbers(input)
	if err != nil {
		return nil, err
	}
	if len(s) != 2 {
		return nil, fmt.Errorf("%w: transpose2D requires rank-2 tensor, got %v", errs.ErrUnsupportedOperation, s)
	}
	m, n := s[0], s[1]
	if m < 0 || n < 0 {
		return nil, fmt.Errorf("%w: transpose negative dimension %v", errs.ErrInvalidShape, s)
	}
	if m > 0 && n > math.MaxInt64/m {
		return nil, errs.ErrShapeOverflow
	}
	out := make([]float64, m*n)
	for i := int64(0); i < m; i++ {
		for j := int64(0); j < n; j++ {
			out[j*m+i] = v[i*n+j]
		}
	}
	return numberTensor(t, out, n, m)
}

func reshapeNumberTensor(input *tensor.Tensor, newShape []int64) (*tensor.Tensor, error) {
	values, elementType, shape, err := readNumbers(input)
	if err != nil {
		return nil, err
	}
	oldNumel := int64(1)
	for _, d := range shape {
		oldNumel *= d
	}
	newNumel := int64(1)
	for _, d := range newShape {
		if d < 0 {
			return nil, fmt.Errorf("%w: reshape does not support negative dimensions", errs.ErrInvalidArgument)
		}
		newNumel *= d
	}
	if oldNumel != newNumel {
		return nil, fmt.Errorf("%w: reshape numel mismatch %d vs %d", errs.ErrGradientShapeMismatch, oldNumel, newNumel)
	}
	if len(newShape) == 0 {
		return numberTensor(elementType, values)
	}
	return numberTensor(elementType, values, newShape...)
}

func transposeNumberTensor(input *tensor.Tensor, axes []int) (*tensor.Tensor, error) {
	values, elementType, shape, err := readNumbers(input)
	if err != nil {
		return nil, err
	}
	rank := len(shape)
	if len(axes) != rank {
		return nil, fmt.Errorf("%w: transpose axes length %d != rank %d", errs.ErrInvalidArgument, len(axes), rank)
	}
	seen := make([]bool, rank)
	outShape := make([]int64, rank)
	for i, ax := range axes {
		if ax < 0 || ax >= rank || seen[ax] {
			return nil, fmt.Errorf("%w: invalid transpose axes %v", errs.ErrInvalidArgument, axes)
		}
		seen[ax] = true
		outShape[i] = shape[ax]
	}
	out := make([]float64, len(values))
	inStrides := make([]int64, rank)
	outStrides := make([]int64, rank)
	s := int64(1)
	for i := rank - 1; i >= 0; i-- {
		inStrides[i] = s
		s *= shape[i]
	}
	s = 1
	for i := rank - 1; i >= 0; i-- {
		outStrides[i] = s
		s *= outShape[i]
	}
	total := int64(len(values))
	for li := int64(0); li < total; li++ {
		rem := li
		coords := make([]int64, rank)
		for d := 0; d < rank; d++ {
			coords[d] = rem / inStrides[d]
			rem %= inStrides[d]
		}
		oi := int64(0)
		for i, ax := range axes {
			oi += coords[ax] * outStrides[i]
		}
		out[oi] = values[li]
	}
	if len(outShape) == 0 {
		return numberTensor(elementType, out)
	}
	return numberTensor(elementType, out, outShape...)
}

func inverseAxes(axes []int) []int {
	inv := make([]int, len(axes))
	for i, ax := range axes {
		inv[ax] = i
	}
	return inv
}
