package generation

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func readFlatValues(t *tensor.Tensor) ([]float64, dtype.DType, []int64, error) {
	meta, err := t.Metadata()
	if err != nil {
		return nil, dtype.Invalid, nil, err
	}
	dims := append([]int64(nil), meta.Shape().Dims()...)
	switch meta.DType() {
	case dtype.Float32:
		items, err := tensor.Read[float32](t)
		if err != nil {
			return nil, dtype.Invalid, nil, err
		}
		out := make([]float64, len(items))
		for i, v := range items {
			out[i] = float64(v)
		}
		return out, dtype.Float32, dims, nil
	case dtype.Float64:
		items, err := tensor.Read[float64](t)
		if err != nil {
			return nil, dtype.Invalid, nil, err
		}
		return items, dtype.Float64, dims, nil
	default:
		return nil, dtype.Invalid, nil, fmt.Errorf("%w: cache tensor dtype %v (float32/float64 only)", errs.ErrUnsupportedDType, meta.DType())
	}
}

func writeFlatValues(elementType dtype.DType, dims []int64, values []float64) (*tensor.Tensor, error) {
	out, err := tensor.NewTensor(elementType, dims...)
	if err != nil {
		return nil, err
	}
	if elementType == dtype.Float32 {
		converted := make([]float32, len(values))
		for i, v := range values {
			converted[i] = float32(v)
		}
		err = tensor.Write(out, converted)
	} else {
		err = tensor.Write(out, values)
	}
	if err != nil {
		_ = out.Close()
		return nil, err
	}
	return out, nil
}

func checkConcatCompatible(a, b *tensor.Tensor) (dtype.DType, []int64, int64, int64, int64, error) {
	aMeta, err := a.Metadata()
	if err != nil {
		return dtype.Invalid, nil, 0, 0, 0, err
	}
	bMeta, err := b.Metadata()
	if err != nil {
		return dtype.Invalid, nil, 0, 0, 0, err
	}
	aDims, bDims := aMeta.Shape().Dims(), bMeta.Shape().Dims()
	if len(aDims) < 2 || len(bDims) < 2 {
		return dtype.Invalid, nil, 0, 0, 0, fmt.Errorf("%w: cache tensors must have rank at least 2", errs.ErrInvalidShape)
	}
	if aMeta.DType() != bMeta.DType() {
		return dtype.Invalid, nil, 0, 0, 0, fmt.Errorf("%w: cache tensor dtypes differ (%v vs %v)", errs.ErrInvalidShape, aMeta.DType(), bMeta.DType())
	}
	if len(aDims) != len(bDims) || aDims[0] != bDims[0] {
		return dtype.Invalid, nil, 0, 0, 0, fmt.Errorf("%w: cache tensor shapes %v and %v are not concat-compatible", errs.ErrInvalidShape, aDims, bDims)
	}
	for dim := 2; dim < len(aDims); dim++ {
		if aDims[dim] != bDims[dim] {
			return dtype.Invalid, nil, 0, 0, 0, fmt.Errorf("%w: cache tensor shapes %v and %v are not concat-compatible", errs.ErrInvalidShape, aDims, bDims)
		}
	}
	block := int64(1)
	for _, d := range aDims[2:] {
		block *= d
	}
	return aMeta.DType(), aDims, aDims[1], bDims[1], block, nil
}

func concatSequence(a, b *tensor.Tensor) (*tensor.Tensor, error) {
	elementType, dims, seqA, seqB, block, err := checkConcatCompatible(a, b)
	if err != nil {
		return nil, err
	}
	aValues, _, _, err := readFlatValues(a)
	if err != nil {
		return nil, err
	}
	bValues, _, _, err := readFlatValues(b)
	if err != nil {
		return nil, err
	}
	outDims := append([]int64(nil), dims...)
	outDims[1] = seqA + seqB
	out := make([]float64, 0, len(aValues)+len(bValues))
	perBatchA := seqA * block
	perBatchB := seqB * block
	batch := dims[0]
	for batchIndex := int64(0); batchIndex < batch; batchIndex++ {
		out = append(out, aValues[batchIndex*perBatchA:(batchIndex+1)*perBatchA]...)
		out = append(out, bValues[batchIndex*perBatchB:(batchIndex+1)*perBatchB]...)
	}
	return writeFlatValues(elementType, outDims, out)
}

func sliceSequence(t *tensor.Tensor, start, end int64) (*tensor.Tensor, error) {
	meta, err := t.Metadata()
	if err != nil {
		return nil, err
	}
	dims := append([]int64(nil), meta.Shape().Dims()...)
	if len(dims) < 2 {
		return nil, fmt.Errorf("%w: cache tensor rank %d, want at least 2", errs.ErrInvalidShape, len(dims))
	}
	values, elementType, _, err := readFlatValues(t)
	if err != nil {
		return nil, err
	}
	block := int64(1)
	for _, d := range dims[2:] {
		block *= d
	}
	perBatch := dims[1] * block
	out := make([]float64, 0, int(end-start)*int(block)*int(dims[0]))
	for batchIndex := int64(0); batchIndex < dims[0]; batchIndex++ {
		base := batchIndex*perBatch + start*block
		out = append(out, values[base:base+(end-start)*block]...)
	}
	outDims := append([]int64(nil), dims...)
	outDims[1] = end - start
	return writeFlatValues(elementType, outDims, out)
}
