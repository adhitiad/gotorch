package compiler

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
)

// foldElementwise applies an element-wise function to one or two inputs.
// Binary inputs are expanded to the broadcast output shape first, matching
// the compute broadcast contract; the per-element operation order is
// unchanged.
func foldElementwise(inputs [][]float64, shapes [][]int64, outShape []int64, fn1 func(float64) float64, fn2 func(float64, float64) float64) ([]float64, error) {
	switch len(inputs) {
	case 1:
		if fn1 == nil {
			return nil, fmt.Errorf("%w: unary elementwise op has no unary function", errs.ErrInvalidArgument)
		}
		a := inputs[0]
		result := make([]float64, len(a))
		for i := 0; i < len(a); i++ {
			result[i] = fn1(a[i])
		}
		return result, nil
	case 2:
		if fn2 == nil {
			return nil, fmt.Errorf("%w: binary elementwise op has no binary function", errs.ErrInvalidArgument)
		}
		if len(shapes) != 2 {
			return nil, fmt.Errorf("%w: binary elementwise op needs two input shapes, got %d", errs.ErrInvalidArgument, len(shapes))
		}
		expandedA, err := expandBroadcastConstant(inputs[0], shapes[0], outShape)
		if err != nil {
			return nil, err
		}
		expandedB, err := expandBroadcastConstant(inputs[1], shapes[1], outShape)
		if err != nil {
			return nil, err
		}
		result := make([]float64, len(expandedA))
		for i := range expandedA {
			result[i] = fn2(expandedA[i], expandedB[i])
		}
		return result, nil
	default:
		return nil, fmt.Errorf("%w: elementwise op expects 1 or 2 inputs, got %d", errs.ErrInvalidArgument, len(inputs))
	}
}

// expandBroadcastConstant expands a row-major constant to the broadcast
// output shape. Dimensions of size 1 (and missing leading dimensions) are
// stretched by reusing the single slab, matching right-aligned broadcast.
func expandBroadcastConstant(data []float64, inShape, outShape []int64) ([]float64, error) {
	outNumel, err := valueNumel(outShape)
	if err != nil {
		return nil, fmt.Errorf("%w: broadcast output shape %v: %v", errs.ErrInvalidArgument, outShape, err)
	}
	inNumel, err := valueNumel(inShape)
	if err != nil {
		return nil, fmt.Errorf("%w: broadcast input shape %v: %v", errs.ErrInvalidArgument, inShape, err)
	}
	if int64(len(data)) != inNumel {
		return nil, fmt.Errorf("%w: broadcast input has %d elements for shape %v (%d elements)", errs.ErrInvalidArgument, len(data), inShape, inNumel)
	}
	if int64(len(data)) == outNumel {
		// Fast path also covers distinct shapes with equal numel only when
		// the shapes themselves are identical; otherwise expand below.
		same := len(inShape) == len(outShape)
		if same {
			for i := range inShape {
				if inShape[i] != outShape[i] {
					same = false
					break
				}
			}
		}
		if same {
			return append([]float64(nil), data...), nil
		}
	}
	rank := len(outShape)
	outStrides := make([]int64, rank)
	stride := int64(1)
	for i := rank - 1; i >= 0; i-- {
		outStrides[i] = stride
		stride *= outShape[i]
	}
	inStrides := make([]int64, rank)
	inDims := make([]int64, rank)
	stride = 1
	for i := len(inShape) - 1; i >= 0; i-- {
		pos := rank - len(inShape) + i
		inDims[pos] = inShape[i]
		inStrides[pos] = stride
		stride *= inShape[i]
	}
	result := make([]float64, outNumel)
	for flat := int64(0); flat < outNumel; flat++ {
		remaining := flat
		src := int64(0)
		for dim := 0; dim < rank; dim++ {
			coord := remaining / outStrides[dim]
			remaining %= outStrides[dim]
			if inDims[dim] != 1 && inDims[dim] != 0 {
				src += coord * inStrides[dim]
			}
		}
		result[flat] = data[src]
	}
	return result, nil
}
