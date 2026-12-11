package nncompile

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/compiler"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/transformer"
)

// LearnedPosition menurunkan *transformer.LearnedPositionEmbedding
// sebagai penambahan irisan tabel posisi [1, length, dim] ke input,
// persis semantik gather-per-posisi eager untuk bentuk statis yang
// diberikan. Embedding token (gather oleh indeks token) tidak memiliki
// lowering karena tidak ada operasi gather di compiler IR.
func (b *Builder) LearnedPosition(e *transformer.LearnedPositionEmbedding, input *compiler.Value) *compiler.Value {
	if !b.ready() {
		return nil
	}
	if e == nil || e.Weight == nil {
		return b.fail(fmt.Errorf("%w: nil transformer LearnedPositionEmbedding or weight", errs.ErrInvalidArgument))
	}
	if !b.checkValue(input, "learned position input") {
		return nil
	}
	if len(input.Shape) != 3 || input.Shape[2] != e.Dim {
		return b.fail(fmt.Errorf("%w: learned position input %v, want [batch, time, %d]", errs.ErrInvalidShape, input.Shape, e.Dim))
	}
	length := input.Shape[1]
	if length <= 0 || length > e.MaxLength {
		return b.fail(fmt.Errorf("%w: sequence length %d outside (0, %d]", errs.ErrInvalidShape, length, e.MaxLength))
	}
	if input.DType != dtype.Float32 && input.DType != dtype.Float64 {
		return b.fail(fmt.Errorf("%w: learned position input dtype %s, supported float32/float64 only", errs.ErrUnsupportedDType, input.DType))
	}
	dt, shape, values, err := snapshotParameterValues(e.Weight)
	if err != nil {
		return b.fail(err)
	}
	if len(shape) != 2 || shape[0] != e.MaxLength || shape[1] != e.Dim {
		return b.fail(fmt.Errorf("%w: learned position table shape %v, want [%d, %d]", errs.ErrInvalidShape, shape, e.MaxLength, e.Dim))
	}
	if dt != input.DType {
		return b.fail(fmt.Errorf("%w: learned position table dtype %s != input %s (no implicit promotion)", errs.ErrUnsupportedDType, dt, input.DType))
	}
	count := length * e.Dim
	if count < 0 || count > int64(len(values)) {
		return b.fail(fmt.Errorf("%w: learned position table too small for length %d", errs.ErrInvalidShape, length))
	}
	table := b.addConstantValues(dt, []int64{1, length, e.Dim}, values[:int(count)])
	if table == nil {
		return nil
	}
	return b.Add(input, table)
}

// EncoderBlock menurunkan satu *transformer.EncoderBlock utuh dengan
// urutan eager yang sama: self-attention, residual, Norm1, feed-forward,
// residual, Norm2. Feed-forward GELU exact dan attention RoPE/GQA
// ditolak oleh lowering komponennya masing-masing.
func (b *Builder) EncoderBlock(block *transformer.EncoderBlock, input *compiler.Value, hostPaddingMask []int64) *compiler.Value {
	if !b.ready() {
		return nil
	}
	if block == nil || block.Attention == nil || block.Norm1 == nil || block.Norm2 == nil {
		return b.fail(fmt.Errorf("%w: nil transformer EncoderBlock or components", errs.ErrInvalidArgument))
	}
	attended := b.MultiHeadAttention(block.Attention, input, input, input, hostPaddingMask)
	if attended == nil {
		return nil
	}
	residual := b.Add(input, attended)
	if residual == nil {
		return nil
	}
	normalized := b.Norm(block.Norm1, residual)
	if normalized == nil {
		return nil
	}
	var projected *compiler.Value
	switch ff := block.FeedForwardModule().(type) {
	case *transformer.FeedForward:
		projected = b.FeedForward(ff, normalized)
	case *transformer.SwiGLU:
		projected = b.SwiGLU(ff, normalized)
	default:
		return b.fail(fmt.Errorf("%w: encoder feed-forward module type %T has no nncompile lowering", errs.ErrUnsupportedOperation, ff))
	}
	if projected == nil {
		return nil
	}
	residual = b.Add(residual, projected)
	if residual == nil {
		return nil
	}
	return b.Norm(block.Norm2, residual)
}
