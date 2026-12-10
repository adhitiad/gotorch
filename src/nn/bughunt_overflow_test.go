package nn

import (
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Bug hunt: fanInOut membagi dengan dims[0] untuk rank>=3; tensor
// [0,3,3] harus error, bukan panic integer divide by zero.
func TestBughuntKaimingUniformZeroFanOut(t *testing.T) {
	tn, err := tensor.NewTensor(dtype.Float64, 0, 3, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer tn.Close()
	if err := KaimingUniform(NewRNG(1), tn); err == nil {
		t.Fatal("zero fan-out accepted, want error")
	}
}

// Bug hunt: matMulData rows*columns overflow dengan inner nol harus
// error, bukan panic makeslice.
func TestBughuntMatMulDataCrossProductOverflow(t *testing.T) {
	left := tensorData{values: []float64{}, dtype: dtype.Float64, dims: []int64{3037000500, 0}}
	right := tensorData{values: []float64{}, dtype: dtype.Float64, dims: []int64{0, 3037000500}}
	if _, err := matMulData(left, right); err == nil {
		t.Fatal("overflowing matmul output shape accepted, want error")
	}
}
