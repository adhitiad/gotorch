package ragged

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

func TestBughuntMaskRejectsAmplifiedAllocation(t *testing.T) {
	offsets := make([]int64, 1_000_002)
	offsets[1] = 10_000_000
	for i := 2; i < len(offsets); i++ {
		offsets[i] = 10_000_000
	}
	r := Ragged{
		DType:   dtype.Float64,
		Offsets: offsets,
		Values:  make([]float64, 10_000_000),
	}
	if _, _, _, err := r.Mask(); !errors.Is(err, errs.ErrResourceExhausted) {
		t.Fatalf("Mask amplification error = %v, want ErrResourceExhausted", err)
	}
	if _, _, _, err := r.Padded(0); !errors.Is(err, errs.ErrResourceExhausted) {
		t.Fatalf("Padded amplification error = %v, want ErrResourceExhausted", err)
	}
}
