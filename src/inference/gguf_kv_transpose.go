package inference

import (
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// transposeKVRange mentranspose rentang sequence [start, start+count) dari
// tensor state [batch, kvHeads, seq, headDim] ke bentuk cache
// [batch, count, kvHeads*headDim] lewat view Narrow.
func transposeKVRange(t *tensor.Tensor, start, count int64) (*tensor.Tensor, error) {
	view, err := t.Narrow(2, start, count)
	if err != nil {
		return nil, err
	}
	defer view.Close()
	return transposeKVForCache(view)
}

// transposeKVForCache mengubah [batch, kvHeads, seq, headDim] menjadi
// [batch, seq, kvHeads*headDim] yang kontinu. Hanya float32/float64.
func transposeKVForCache(t *tensor.Tensor) (*tensor.Tensor, error) {
	meta, err := t.Metadata()
	if err != nil {
		return nil, err
	}
	dims := meta.Shape().Dims()
	if len(dims) != 4 {
		return nil, fmt.Errorf("%w: KV tensor shape %v, want 4 dimensions", errs.ErrInvalidShape, dims)
	}
	batch, heads, seq, headDim := dims[0], dims[1], dims[2], dims[3]
	return transposeKV(t, meta.DType(), batch, seq, heads, headDim, false)
}

// transposeKVFromCache mengubah [batch, seq, kvHeads*headDim] menjadi
// [batch, kvHeads, seq, headDim] yang kontinu.
func transposeKVFromCache(t *tensor.Tensor, kvHeads, headDim int64) (*tensor.Tensor, error) {
	meta, err := t.Metadata()
	if err != nil {
		return nil, err
	}
	dims := meta.Shape().Dims()
	if len(dims) != 3 {
		return nil, fmt.Errorf("%w: cached KV tensor shape %v, want 3 dimensions", errs.ErrInvalidShape, dims)
	}
	if kvHeads <= 0 || headDim <= 0 || dims[2] != kvHeads*headDim {
		return nil, fmt.Errorf("%w: cached KV shape %v incompatible with kvHeads %d headDim %d", errs.ErrInvalidShape, dims, kvHeads, headDim)
	}
	return transposeKV(t, meta.DType(), dims[0], dims[1], kvHeads, headDim, true)
}

// transposeKV memindahkan data antar dua layout di atas. fromCache=false
// berarti sumber adalah layout state [b,h,s,d] dan tujuan layout cache
// [b,s,h*d]; fromCache=true sebaliknya. Hasilnya tensor kontinu baru.
func transposeKV(t *tensor.Tensor, dt dtype.DType, batch, seq, heads, headDim int64, fromCache bool) (*tensor.Tensor, error) {
	total := heads * headDim
	numel := int64(1)
	for _, d := range []int64{batch, seq, total} {
		if d < 0 || (d > 0 && numel > math.MaxInt64/d) {
			return nil, errs.ErrShapeOverflow
		}
		numel *= d
	}
	values, err := readAllFloats(t, dt)
	if err != nil {
		return nil, err
	}
	if int64(len(values)) != numel {
		return nil, fmt.Errorf("%w: KV tensor has %d values, want %d", errs.ErrInvalidShape, len(values), numel)
	}
	out := make([]float64, numel)
	for b := int64(0); b < batch; b++ {
		for s := int64(0); s < seq; s++ {
			for h := int64(0); h < heads; h++ {
				stateBase := ((b*heads+h)*seq+s)*headDim + 0
				cacheBase := (b*seq+s)*total + h*headDim
				if fromCache {
					copy(out[stateBase:stateBase+headDim], values[cacheBase:cacheBase+headDim])
				} else {
					copy(out[cacheBase:cacheBase+headDim], values[stateBase:stateBase+headDim])
				}
			}
		}
	}
	var dstDims []int64
	if fromCache {
		dstDims = []int64{batch, heads, seq, headDim}
	} else {
		dstDims = []int64{batch, seq, total}
	}
	return writeAllFloats(dt, dstDims, out)
}

func readAllFloats(t *tensor.Tensor, dt dtype.DType) ([]float64, error) {
	switch dt {
	case dtype.Float32:
		items, err := tensor.Read[float32](t)
		if err != nil {
			return nil, err
		}
		values := make([]float64, len(items))
		for i, item := range items {
			values[i] = float64(item)
		}
		return values, nil
	case dtype.Float64:
		return tensor.Read[float64](t)
	default:
		return nil, fmt.Errorf("%w: KV tensor dtype %s is not supported (want float32/float64)", errs.ErrUnsupportedDType, dt)
	}
}

func writeAllFloats(dt dtype.DType, dims []int64, values []float64) (*tensor.Tensor, error) {
	t, err := tensor.NewTensor(dt, dims...)
	if err != nil {
		return nil, err
	}
	switch dt {
	case dtype.Float32:
		converted := make([]float32, len(values))
		for i, item := range values {
			converted[i] = float32(item)
		}
		if err := tensor.Write(t, converted); err != nil {
			_ = t.Close()
			return nil, err
		}
	case dtype.Float64:
		if err := tensor.Write(t, values); err != nil {
			_ = t.Close()
			return nil, err
		}
	default:
		_ = t.Close()
		return nil, fmt.Errorf("%w: KV tensor dtype %s is not supported (want float32/float64)", errs.ErrUnsupportedDType, dt)
	}
	return t, nil
}
