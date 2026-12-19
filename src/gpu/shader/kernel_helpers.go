package shader

import (
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/errs"
)

// File ini memisahkan helper shape/binding murni dari kernel.go agar setiap
// file tetap ringkas. Helper ini dipakai bersama oleh kernel.go dan lower.go.

func readBindings(k Kernel) []int {
	out := make([]int, 0, len(k.Bindings))
	for i := range k.Bindings {
		if i != k.Output {
			out = append(out, i)
		}
	}
	return out
}

func validateShape(shape []int64) error {
	if len(shape) > MaxRank {
		return fmt.Errorf("%w: rank %d exceeds shader limit %d", errs.ErrUnsupportedOperation, len(shape), MaxRank)
	}
	for _, d := range shape {
		if d < 0 {
			return fmt.Errorf("%w: negative dimension %d", errs.ErrInvalidShape, d)
		}
		if d == 0 {
			return fmt.Errorf("%w: zero-sized tensor is not supported by shader subset", errs.ErrUnsupportedOperation)
		}
	}
	n, err := numel(shape)
	if err != nil {
		return err
	}
	if n > MaxKernelElements {
		return fmt.Errorf("%w: element count %d exceeds shader limit %d", errs.ErrUnsupportedOperation, n, MaxKernelElements)
	}
	return nil
}

func numel(shape []int64) (int64, error) {
	if shape == nil {
		return 0, fmt.Errorf("%w: unknown shape", errs.ErrInvalidShape)
	}
	n := int64(1)
	for _, d := range shape {
		if d < 0 {
			return 0, fmt.Errorf("%w: negative dimension %d", errs.ErrInvalidShape, d)
		}
		if d == 0 {
			return 0, nil
		}
		if n > math.MaxInt64/d {
			return 0, errs.ErrShapeOverflow
		}
		n *= d
	}
	return n, nil
}

func broadcastShape(a, b []int64) ([]int64, error) {
	rank := len(a)
	if len(b) > rank {
		rank = len(b)
	}
	if rank > MaxRank {
		return nil, fmt.Errorf("%w: rank %d exceeds shader limit %d", errs.ErrUnsupportedOperation, rank, MaxRank)
	}
	out := make([]int64, rank)
	for i := 0; i < rank; i++ {
		da, db := int64(1), int64(1)
		if pos := len(a) - rank + i; pos >= 0 {
			da = a[pos]
		}
		if pos := len(b) - rank + i; pos >= 0 {
			db = b[pos]
		}
		switch {
		case da == db:
			out[i] = da
		case da == 1:
			out[i] = db
		case db == 1:
			out[i] = da
		default:
			return nil, fmt.Errorf("%w: shapes %v and %v cannot broadcast", errs.ErrInvalidShape, a, b)
		}
	}
	return out, nil
}

func shapesEqual(a, b []int64) bool {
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

func cloneShape(shape []int64) []int64 {
	if shape == nil {
		return nil
	}
	out := make([]int64, len(shape))
	copy(out, shape)
	return out
}

// strides mengembalikan stride baris-mayor untuk shape.
func strides(shape []int64) []uint32 {
	out := make([]uint32, len(shape))
	stride := uint64(1)
	for i := len(shape) - 1; i >= 0; i-- {
		out[i] = uint32(stride)
		stride *= uint64(shape[i])
	}
	return out
}
