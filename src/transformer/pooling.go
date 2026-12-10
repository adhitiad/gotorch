package transformer

import (
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
)

// MeanPoolTime meratakan dimensi waktu: input [batch, time, dim] menjadi
// [batch, dim] dengan rata-rata atas waktu. Implementasi memakai matmul
// rank-2 (transpose + blok-ones) karena op nn yang tersedia rank-2;
// gradien mengalir ke input. Dimensi waktu harus positif.
func MeanPoolTime(ctx *nn.Context, input *autograd.Variable) (*autograd.Variable, error) {
	if ctx == nil || ctx.Tape == nil || input == nil {
		return nil, errs.ErrInvalidArgument
	}
	value, err := input.Value()
	if err != nil {
		return nil, err
	}
	dims, elementType, err := tensorDims(value)
	_ = value.Close()
	if err != nil {
		return nil, err
	}
	if len(dims) != 3 || dims[1] <= 0 {
		return nil, fmt.Errorf("%w: mean pool input %v, want [batch, time>0, dim]", errs.ErrInvalidShape, dims)
	}
	batch, length, dim := dims[0], dims[1], dims[2]
	flat, err := nn.Reshape(ctx, input, batch*length, dim)
	if err != nil {
		return nil, err
	}
	flatT, err := nn.Transpose(ctx, flat, 1, 0)
	if err != nil {
		return nil, err
	}
	poolTensor, err := makeMeanPoolMatrix(elementType, batch, length)
	if err != nil {
		return nil, err
	}
	poolVar, err := ctx.Tape.NewVariable(poolTensor, false)
	_ = poolTensor.Close()
	if err != nil {
		return nil, err
	}
	pooledT, err := nn.MatMul(ctx, flatT, poolVar)
	if err != nil {
		return nil, err
	}
	return nn.Transpose(ctx, pooledT, 1, 0)
}

func makeMeanPoolMatrix(elementType dtype.DType, batch, length int64) (*tensor.Tensor, error) {
	if batch < 0 || length <= 0 {
		return nil, fmt.Errorf("%w: mean pool matrix batch=%d length=%d invalid", errs.ErrInvalidShape, batch, length)
	}
	if batch > 0 && length > math.MaxInt64/batch {
		return nil, errs.ErrShapeOverflow
	}
	rows := batch * length
	if batch > 0 && rows > math.MaxInt64/batch {
		return nil, errs.ErrShapeOverflow
	}
	values := make([]float64, int(rows*batch))
	scale := 1.0 / float64(length)
	for b := int64(0); b < batch; b++ {
		for t := int64(0); t < length; t++ {
			values[(b*length+t)*batch+b] = scale
		}
	}
	switch elementType {
	case dtype.Float32:
		converted := make([]float32, len(values))
		for i, v := range values {
			converted[i] = float32(v)
		}
		return tensor.From(converted, batch*length, batch)
	case dtype.Float64:
		return tensor.From(values, batch*length, batch)
	default:
		return nil, fmt.Errorf("%w: mean pool dtype %v (float32/float64 only)", errs.ErrUnsupportedDType, elementType)
	}
}
