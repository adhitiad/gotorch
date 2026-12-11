package tensor

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

// TestNewTensorRejectsHugeAllocation mempin bug-hunt B1 pada jalur
// tensor: bentuk yang numel/byte-size-nya muat int64 tetapi tidak
// dapat dialokasikan harus error, bukan panic runtimeslice.
func TestNewTensorRejectsHugeAllocation(t *testing.T) {
	if _, err := NewTensor(dtype.Float64, int64(1)<<45); !errors.Is(err, errs.ErrShapeOverflow) {
		t.Fatalf("NewTensor(1<<45 float64): err=%v, want ErrShapeOverflow", err)
	}
	if _, err := NewTensor(dtype.Float32, int64(1)<<50); !errors.Is(err, errs.ErrShapeOverflow) {
		t.Fatalf("NewTensor(1<<50 float32): err=%v, want ErrShapeOverflow", err)
	}
}
