package autograd

import (
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func readNumbers(value *tensor.Tensor) ([]float64, dtype.DType, []int64, error) {
	if value == nil {
		return nil, dtype.Invalid, nil, errs.ErrInvalidArgument
	}
	metadata, err := value.Metadata()
	if err != nil {
		return nil, dtype.Invalid, nil, err
	}
	switch metadata.DType() {
	case dtype.Float32:
		values, readErr := tensor.Read[float32](value)
		if readErr != nil {
			return nil, dtype.Invalid, nil, readErr
		}
		result := make([]float64, len(values))
		for i, item := range values {
			result[i] = float64(item)
		}
		return result, dtype.Float32, metadata.Shape().Dims(), nil
	case dtype.Float64:
		values, readErr := tensor.Read[float64](value)
		if readErr != nil {
			return nil, dtype.Invalid, nil, readErr
		}
		result := make([]float64, len(values))
		for i, item := range values {
			result[i] = item
		}
		return result, dtype.Float64, metadata.Shape().Dims(), nil
	default:
		return nil, dtype.Invalid, nil, fmt.Errorf("%w: autograd supports float32 and float64, got %s", errs.ErrUnsupportedDType, metadata.DType())
	}
}

func numberTensor(elementType dtype.DType, values []float64, dimensions ...int64) (*tensor.Tensor, error) {
	switch elementType {
	case dtype.Float32:
		converted := make([]float32, len(values))
		for i, value := range values {
			converted[i] = float32(value)
		}
		return tensor.From(converted, dimensions...)
	case dtype.Float64:
		return tensor.From(values, dimensions...)
	default:
		return nil, errs.ErrUnsupportedDType
	}
}

func addNumberTensors(left, right *tensor.Tensor) (*tensor.Tensor, error) {
	return broadcastBinary(left, right, func(a, b float64) (float64, error) { return a + b, nil })
}

func multiplyNumberTensors(left, right *tensor.Tensor) (*tensor.Tensor, error) {
	return broadcastBinary(left, right, func(a, b float64) (float64, error) { return a * b, nil })
}

func sumNumberTensor(input *tensor.Tensor) (*tensor.Tensor, error) {
	values, elementType, _, err := readNumbers(input)
	if err != nil {
		return nil, err
	}
	var total float64
	for _, value := range values {
		total += value
	}
	return numberTensor(elementType, []float64{total})
}

func fillLike(reference *tensor.Tensor, scalar float64) (*tensor.Tensor, error) {
	metadata, err := reference.Metadata()
	if err != nil {
		return nil, err
	}
	numel, err := metadata.Numel()
	if err != nil {
		return nil, err
	}
	if uint64(numel) > uint64(^uint(0)>>1) {
		return nil, errs.ErrShapeOverflow
	}
	values := make([]float64, int(numel))
	for i := range values {
		values[i] = scalar
	}
	return numberTensor(metadata.DType(), values, metadata.Shape().Dims()...)
}

func onesLike(reference *tensor.Tensor) (*tensor.Tensor, error) {
	return fillLike(reference, 1)
}

func zerosLike(reference *tensor.Tensor) (*tensor.Tensor, error) {
	return fillLike(reference, 0)
}

func sameSignature(left, right *tensor.Tensor) bool {
	if left == nil || right == nil {
		return false
	}
	leftMetadata, leftErr := left.Metadata()
	rightMetadata, rightErr := right.Metadata()
	return leftErr == nil && rightErr == nil &&
		leftMetadata.DType() == rightMetadata.DType() &&
		leftMetadata.Shape().Equal(rightMetadata.Shape())
}

func equalDimensions(left, right []int64) bool {
	if len(left) != len(right) {
		return false
	}
	for i := range left {
		if left[i] != right[i] {
			return false
		}
	}
	return true
}

func addGradientTensors(left, right *tensor.Tensor) (*tensor.Tensor, error) {
	if !sameSignature(left, right) {
		return nil, errs.ErrGradientShapeMismatch
	}
	return addNumberTensors(left, right)
}

func accumulateGradient(gradients map[int]*tensor.Tensor, id int, contribution *tensor.Tensor) error {
	if contribution == nil {
		return errs.ErrGradientShapeMismatch
	}
	existing := gradients[id]
	if existing == nil {
		gradients[id] = contribution
		return nil
	}
	combined, err := addGradientTensors(existing, contribution)
	if err != nil {
		return err
	}
	_ = existing.Close()
	_ = contribution.Close()
	gradients[id] = combined
	return nil
}

func closeTensorMap(values map[int]*tensor.Tensor) {
	for id, value := range values {
		if value != nil {
			_ = value.Close()
		}
		delete(values, id)
	}
}

func closeTensors(values []*tensor.Tensor) error {
	var result error
	for _, value := range values {
		if value != nil {
			result = errorsJoin(result, value.Close())
		}
	}
	return result
}

func errorsJoin(left, right error) error {
	if left == nil {
		return right
	}
	if right == nil {
		return left
	}
	return fmt.Errorf("%v; %w", left, right)
}

func subtractNumberTensors(left, right *tensor.Tensor) (*tensor.Tensor, error) {
	return broadcastBinary(left, right, func(a, b float64) (float64, error) { return a - b, nil })
}

func divideNumberTensors(left, right *tensor.Tensor) (*tensor.Tensor, error) {
	return broadcastBinary(left, right, func(a, b float64) (float64, error) {
		if b == 0 {
			return 0, fmt.Errorf("%w: division by zero", errs.ErrInvalidArgument)
		}
		return a / b, nil
	})
}

func negateNumberTensor(input *tensor.Tensor) (*tensor.Tensor, error) {
	values, elementType, shape, err := readNumbers(input)
	if err != nil {
		return nil, err
	}
	result := make([]float64, len(values))
	for i, v := range values {
		result[i] = -v
	}
	return numberTensor(elementType, result, shape...)
}

func expNumberTensor(input *tensor.Tensor) (*tensor.Tensor, error) {
	values, elementType, shape, err := readNumbers(input)
	if err != nil {
		return nil, err
	}
	result := make([]float64, len(values))
	for i, v := range values {
		result[i] = math.Exp(v)
	}
	return numberTensor(elementType, result, shape...)
}

func logNumberTensor(input *tensor.Tensor) (*tensor.Tensor, error) {
	values, elementType, shape, err := readNumbers(input)
	if err != nil {
		return nil, err
	}
	result := make([]float64, len(values))
	for i, v := range values {
		if v <= 0 {
			return nil, fmt.Errorf("%w: log domain requires positive input", errs.ErrInvalidArgument)
		}
		result[i] = math.Log(v)
	}
	return numberTensor(elementType, result, shape...)
}

func isScalarShape(dims []int64) bool {
	return len(dims) == 0
}

func tensorShapeDims(t *tensor.Tensor) ([]int64, error) {
	meta, err := t.Metadata()
	if err != nil {
		return nil, err
	}
	return meta.Shape().Dims(), nil
}

func meanNumberTensor(input *tensor.Tensor) (*tensor.Tensor, error) {
	values, elementType, _, err := readNumbers(input)
	if err != nil {
		return nil, err
	}
	if len(values) == 0 {
		return nil, fmt.Errorf("%w: mean of empty tensor", errs.ErrInvalidArgument)
	}
	var total float64
	for _, v := range values {
		total += v
	}
	return numberTensor(elementType, []float64{total / float64(len(values))})
}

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
	outNumel := numel(outShape)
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
