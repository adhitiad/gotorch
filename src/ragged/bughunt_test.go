package ragged

import (
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
)

// Bug hunt: InnerDims nol dengan offsets raksasa harus ditolak
// Validate/Mask, bukan alokasi sebanding panjang sequence yang
// dideklarasikan penyerang.
func TestBughuntZeroInnerHugeOffsetsRejected(t *testing.T) {
	r := Ragged{
		DType:     dtype.Float64,
		InnerDims: []int64{0},
		Offsets:   []int64{0, 1 << 40},
		Values:    []float64{},
	}
	if err := r.Validate(); err == nil {
		t.Fatal("zero-inner ragged with huge offsets accepted by Validate")
	}
	if _, _, _, err := r.Mask(); err == nil {
		t.Fatal("zero-inner ragged with huge offsets accepted by Mask")
	}
}
