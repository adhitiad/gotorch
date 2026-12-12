package autograd

import (
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/storage"
	"github.com/adhitiad/gotorch/src/tensor"
)

// broadcastShape returns the broadcast result shape for two input shapes.
// Dimensions are aligned from the trailing end; each pair must be equal, or one
// of them must be 1 (singleton). A missing dimension is treated as 1.
// Empty shapes (rank-0 scalars) broadcast against any shape.
func broadcastShape(left, right []int64) ([]int64, error) {
	lRank := len(left)
	rRank := len(right)
	resultRank := lRank
	if rRank > lRank {
		resultRank = rRank
	}
	out := make([]int64, resultRank)
	for i := 0; i < resultRank; i++ {
		ld := int64(1)
		if i < lRank {
			ld = left[lRank-1-i]
		}
		rd := int64(1)
		if i < rRank {
			rd = right[rRank-1-i]
		}
		if ld == rd {
			out[resultRank-1-i] = ld
		} else if ld == 1 {
			out[resultRank-1-i] = rd
		} else if rd == 1 {
			out[resultRank-1-i] = ld
		} else {
			return nil, fmt.Errorf("%w: incompatible broadcast shapes %v and %v",
				errs.ErrGradientShapeMismatch, left, right)
		}
	}
	return out, nil
}

// checkedNumel returns the total number of elements for a shape,
// rejecting int64 multiplication overflow instead of wrapping.
// Empty shape = 1.
func checkedNumel(shape []int64) (int64, error) {
	n := int64(1)
	for _, d := range shape {
		if d < 0 {
			return 0, fmt.Errorf("%w: negative dimension %d in shape %v", errs.ErrShapeOverflow, d, shape)
		}
		if d != 0 && n > math.MaxInt64/d {
			return 0, fmt.Errorf("%w: element count of shape %v overflows int64", errs.ErrShapeOverflow, shape)
		}
		n *= d
	}
	return n, nil
}

// rowMajorStrides returns row-major strides for a shape.
func rowMajorStrides(shape []int64) []int64 {
	rank := len(shape)
	strides := make([]int64, rank)
	stride := int64(1)
	for i := rank - 1; i >= 0; i-- {
		strides[i] = stride
		stride *= shape[i]
	}
	return strides
}

// coordsFromFlat decomposes a flat index into coordinates using strides.
func coordsFromFlat(flat int64, shape, strides []int64) []int64 {
	rank := len(shape)
	coords := make([]int64, rank)
	rem := flat
	for i := 0; i < rank; i++ {
		if strides[i] == 0 {
			coords[i] = 0
			continue
		}
		coords[i] = rem / strides[i]
		rem = rem % strides[i]
	}
	return coords
}

// flatFromCoords computes the flat index from coordinates using strides.
func flatFromCoords(coords, strides []int64) int64 {
	flat := int64(0)
	for i := 0; i < len(coords); i++ {
		flat += coords[i] * strides[i]
	}
	return flat
}

// coordInBounds reports whether a coordinate is valid for a shape.
func coordInBounds(coord int64, dim int64) bool {
	return dim > 0 && coord >= 0 && coord < dim
}

// inputIndexForCoords maps output coordinates to a flat index in the input
// shape. Broadcast dimensions (input dim 1 or missing) map to index 0.
// Returns -1 if any non-broadcast coordinate is out of bounds.
func inputIndexForCoords(coords []int64, inShape []int64, inStrides []int64) (int64, error) {
	if len(inShape) == 0 {
		// Scalar input: always index 0.
		return 0, nil
	}
	inRank := len(inShape)
	flat := int64(0)
	for i := 0; i < len(coords); i++ {
		inDim := i - (len(coords) - inRank)
		if inDim < 0 {
			// Output has more leading dims than input: input is scalar in this dim.
			continue
		}
		if inDim >= inRank {
			// Should not happen when shapes are broadcast-compatible.
			return 0, fmt.Errorf("%w: broadcast coord out of bounds", errs.ErrGradientShapeMismatch)
		}
		c := coords[i]
		d := inShape[inDim]
		if d == 1 {
			// Broadcast dimension: reuse index 0.
			continue
		}
		if !coordInBounds(c, d) {
			return 0, fmt.Errorf("%w: coordinate %d out of bounds for dim %d",
				errs.ErrGradientShapeMismatch, c, d)
		}
		flat += c * inStrides[inDim]
	}
	return flat, nil
}

// broadcastBinary applies an elementwise binary op with multidimensional
// broadcasting. Inputs must have the same dtype.
func broadcastBinary(left, right *tensor.Tensor, op func(float64, float64) (float64, error)) (*tensor.Tensor, error) {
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
	outShape, err := broadcastShape(ls, rs)
	if err != nil {
		return nil, err
	}
	total, err := checkedNumel(outShape)
	if err != nil {
		return nil, err
	}
	// Hasil broadcast adalah alokasi baru yang dapat jauh lebih besar
	// dari kedua input (amplifikasi); tolak yang melampaui batas
	// alokasi backing store kanonik alih-alih panic makeslice/OOM fatal.
	if total > storage.MaxAllocationBytes/8 {
		return nil, fmt.Errorf("%w: broadcast element count %d of shape %v exceeds allocation limit", errs.ErrResourceExhausted, total, outShape)
	}
	result := make([]float64, total)
	outStrides := rowMajorStrides(outShape)
	lStrides := rowMajorStrides(ls)
	rStrides := rowMajorStrides(rs)
	for flat := int64(0); flat < total; flat++ {
		coords := coordsFromFlat(flat, outShape, outStrides)
		li, err := inputIndexForCoords(coords, ls, lStrides)
		if err != nil {
			return nil, err
		}
		ri, err := inputIndexForCoords(coords, rs, rStrides)
		if err != nil {
			return nil, err
		}
		v, err := op(lv[li], rv[ri])
		if err != nil {
			return nil, err
		}
		result[flat] = v
	}
	if len(outShape) == 0 {
		return numberTensor(lt, result)
	}
	return numberTensor(lt, result, outShape...)
}

// reduceGradientTo reduces grad to target shape by summing over broadcast and
// reduction dimensions. target must be broadcast-compatible with grad.
func reduceGradientTo(grad, target *tensor.Tensor) (*tensor.Tensor, error) {
	if sameSignature(grad, target) {
		return grad.Copy()
	}
	gMeta, err := grad.Metadata()
	if err != nil {
		return nil, err
	}
	tMeta, err := target.Metadata()
	if err != nil {
		return nil, err
	}
	if gMeta.DType() != tMeta.DType() {
		return nil, errs.ErrGradientShapeMismatch
	}
	gShape := gMeta.Shape().Dims()
	tShape := tMeta.Shape().Dims()
	_, err = broadcastShape(gShape, tShape)
	if err != nil {
		return nil, err
	}
	if equalDimensions(gShape, tShape) {
		return grad.Copy()
	}
	gValues, _, _, err := readNumbers(grad)
	if err != nil {
		return nil, err
	}
	outNumel, err := checkedNumel(tShape)
	if err != nil {
		return nil, err
	}
	out := make([]float64, outNumel)
	tStrides := rowMajorStrides(tShape)
	gStrides := rowMajorStrides(gShape)
	gNumel, err := checkedNumel(gShape)
	if err != nil {
		return nil, err
	}
	// Iterate over grad positions and accumulate into matching output positions.
	for gFlat := int64(0); gFlat < gNumel; gFlat++ {
		gCoords := coordsFromFlat(gFlat, gShape, gStrides)
		// Map grad coords to output coords.
		outCoords := make([]int64, len(tShape))
		for i := 0; i < len(gCoords); i++ {
			outDim := i + (len(tShape) - len(gShape))
			if outDim < 0 || outDim >= len(tShape) {
				// Grad has more leading dims than target: reduced away.
				continue
			}
			gDim := gShape[i]
			tDim := tShape[outDim]
			if gDim == 1 || gDim != tDim {
				// Grad broadcast in this dim, or dim is reduced: coord 0.
				outCoords[outDim] = 0
				continue
			}
			outCoords[outDim] = gCoords[i]
		}
		flatOut := flatFromCoords(outCoords, tStrides)
		out[flatOut] += gValues[gFlat]
	}
	if len(tShape) == 0 {
		return numberTensor(tMeta.DType(), out)
	}
	return numberTensor(tMeta.DType(), out, tShape...)
}
