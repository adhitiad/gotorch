package tensor

import (
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/storage"
)

// Copy returns an independent, row-major tensor containing the same logical
// values. It never aliases the source, including when the source is contiguous.
func (t *Tensor) Copy() (*Tensor, error) {
	return t.CopyWithAllocator(nil)
}

// CopyWithAllocator sama seperti Copy tetapi hasil dialokasikan lewat
// allocator yang diberikan (nil berarti heap default). Dipakai tape
// autograd agar snapshot yang dipertahankan ikut terbudget bila tape
// memiliki allocator.
func (t *Tensor) CopyWithAllocator(allocator storage.Allocator) (*Tensor, error) {
	if t == nil {
		return nil, errs.ErrInvalidArgument
	}
	metadata, err := t.Metadata()
	if err != nil {
		return nil, err
	}
	values, err := t.readAll()
	if err != nil {
		return nil, err
	}
	var result *Tensor
	if allocator != nil {
		result, err = NewTensorWithAllocator(allocator, metadata.DType(), metadata.Shape().Dims()...)
	} else {
		result, err = NewTensor(metadata.DType(), metadata.Shape().Dims()...)
	}
	if err != nil {
		return nil, err
	}
	if err := result.writeAll(values); err != nil {
		_ = result.Close()
		return nil, err
	}
	return result, nil
}

// Contiguous returns an independent row-major copy. It intentionally copies
// even if the source is already contiguous so ownership and aliasing are explicit.
func (t *Tensor) Contiguous() (*Tensor, error) { return t.Copy() }
